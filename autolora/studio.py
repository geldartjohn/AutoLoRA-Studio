"""Application services: import, object matching, framing and dataset bookkeeping."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import framing, models
from .captions.prompts import subject_name
from .captions.service import CaptionService
from .db import DEFAULT_PROJECT_CONFIG, Database, new_id, safe_id, validate_object_type
from .events import bus
from .imaging import file_sha256, ingest, is_supported, parse_signature
from .subjects import centroid, cluster_embeddings
from .tasks import TaskManager

PROJECT_FOLDERS = ("originals", "previews", "thumbs", "exports")
MAX_FOLDER_FILES = 5000


class Studio:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.db = Database(self.data_dir / "studio.sqlite3")
        self.tasks = TaskManager(self.db)
        self.captions = CaptionService(self)
        self.pool = ThreadPoolExecutor(max_workers=max(2, min(8, (os.cpu_count() or 4) - 2)),
                                       thread_name_prefix="ingest")
        self._timer_lock = threading.Lock()
        self._finalize_timers: dict[str, threading.Timer] = {}
        self._subject_timers: dict[str, threading.Timer] = {}
        # Failed or cancelled photos are skipped for that embedding configuration only.
        self._subject_skip: dict[str, dict[str, set[str]]] = defaultdict(dict)
        self._hardware: tuple[float, dict] = (0.0, {})

    def close(self):
        for timer in [*self._finalize_timers.values(), *self._subject_timers.values()]:
            timer.cancel()
        self.tasks.shutdown()
        self.captions.worker.shutdown()
        self.pool.shutdown(wait=False, cancel_futures=True)

    # --- paths & hardware -------------------------------------------------------
    def project_dir(self, project_id: str) -> Path:
        path = self.data_dir / "projects" / safe_id(project_id)
        for folder in PROJECT_FOLDERS:
            (path / folder).mkdir(parents=True, exist_ok=True)
        return path

    def hardware(self) -> dict:
        stamp, cached = self._hardware
        if time.monotonic() - stamp < 20:
            return cached
        info = {"gpus": [], "cpu_count": os.cpu_count()}
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=False)
            for line in out.stdout.strip().splitlines():
                name, total, used = [p.strip() for p in line.split(",")]
                info["gpus"].append({"name": name, "memory_mb": int(total), "used_mb": int(used)})
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        self._hardware = (time.monotonic(), info)
        return info

    def gpu_vram_mb(self) -> int | None:
        gpus = self.hardware()["gpus"]
        return max((g["memory_mb"] for g in gpus), default=None)

    # --- serialization ----------------------------------------------------------------
    def image_payload(self, images: list[dict]) -> list[dict]:
        payload = []
        for image in images:
            warnings = framing.crop_warnings(image, image["crop"]) if image["crop"] else []
            quality = image["quality"] or {}
            payload.append({
                "id": image["id"], "filename": image["filename"], "width": image["width"], "height": image["height"],
                "included": image["included"], "include_mode": image["include_mode"],
                "duplicate_of": image["duplicate_of"], "identity_score": image["identity_score"],
                "crop": image["crop"], "crop_mode": image["crop_mode"], "caption": image["caption"],
                "caption_status": image["caption_status"], "reviewed": image["reviewed"],
                "sharpness": quality.get("sharpness"), "megapixels": quality.get("megapixels"),
                "flags": quality.get("flags", []), "warnings": warnings, "position": image["position"],
                "v": image["sha256"][:8]})
        return payload

    def image_detail(self, project_id: str, image_id: str) -> dict:
        image = self.db.image(project_id, image_id)
        payload = self.image_payload([image])[0]
        payload["quality"] = image["quality"]
        return payload

    def publish_images(self, project_id: str, ids: list[str]):
        if not ids:
            return
        rows = self.image_payload(self.db.images(project_id, ids))
        bus.publish("images", project_id=project_id, images=rows)

    def publish_refresh(self, project_id: str, reason: str = ""):
        bus.publish("refresh", project_id=project_id, reason=reason)

    # --- import ---------------------------------------------------------------------
    def _prepare_image(self, project_id: str, staging: Path, path: Path, filename: str, move: bool) -> dict:
        """Workers prepare unique files. Only the caller publishes them, in input order."""
        try:
            sha = file_sha256(path)
            if self.db.one("SELECT 1 FROM images WHERE project_id=? AND sha256=?", (project_id, sha)):
                return {"duplicate": True}
            image_id = new_id()
            meta = ingest(path, staging, image_id, move=move, sha256=sha)
            return {"id": image_id, "filename": filename[:200], "project_id": project_id, **meta}
        except Exception as exc:
            return {"filename": filename, "error": str(exc) or exc.__class__.__name__}

    def _commit_import(self, project_id: str, staging: Path, images: list[dict], summary: dict):
        """Commit one bounded batch. Remove promoted files if the transaction fails."""
        directory = staging.parent
        promoted = []
        try:
            with self.db.tx() as conn:
                resolution = self.db.project(project_id)["config"]["resolution"]
                position = conn.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM images WHERE project_id=?",
                                        (project_id,)).fetchone()[0]
                for image in images:
                    if "error" in image:
                        summary["skipped"].append(image)
                        continue
                    # Another upload or an earlier item in this batch may have won.
                    if image.get("duplicate") or conn.execute(
                            "SELECT 1 FROM images WHERE project_id=? AND sha256=?",
                            (project_id, image["sha256"])).fetchone():
                        summary["duplicates"] += 1
                        continue
                    image_id = image["id"]
                    crop = framing.center_crop(image["width"], image["height"], resolution)
                    self.db.insert_image({**image, "position": position, "crop": crop}, conn)
                    for name in (image["file"], f"previews/{image_id}.jpg", f"thumbs/{image_id}.jpg"):
                        promoted.append((staging / name).replace(directory / name))
                    position += 1
                    summary["ids"].append(image_id)
                    summary["imported"] += 1
                if promoted:
                    self.db.touch_project(project_id, conn)
        except BaseException:
            for path in promoted:
                path.unlink(missing_ok=True)
            raise

    def import_files(self, project_id: str, files: list[tuple[Path, str]], *, move=False, ctx=None,
                     defer_finalize=True) -> dict:
        """Ingest ordered (path, display name) pairs in parallel with bounded pending work."""
        self.db.project(project_id)
        directory = self.project_dir(project_id)
        summary = {"imported": 0, "duplicates": 0, "skipped": [], "ids": []}
        batch_size = 16
        for start in range(0, len(files), batch_size):
            if ctx is not None and ctx.cancelled:
                break
            batch = files[start:start + batch_size]
            before = summary["imported"]
            with tempfile.TemporaryDirectory(prefix=".import-", dir=directory) as temp:
                staging = Path(temp)
                futures = [self.pool.submit(self._prepare_image, project_id, staging, path, name, move)
                           for path, name in batch]
                images = [future.result() for future in futures]
                if ctx is not None and ctx.cancelled:
                    break
                self._commit_import(project_id, staging, images, summary)
            self.publish_images(project_id, summary["ids"][before:])
            if ctx is not None:
                ctx.update(progress=start + len(batch), total=len(files),
                           message=f"Imported {summary['imported']} · {summary['duplicates']} duplicates")
        if summary["imported"] and ctx is None and defer_finalize:
            self.schedule_finalize(project_id)
        return summary

    def example_project(self, folder: Path) -> dict:
        """Create an editable car project from the three bundled practice images."""
        captions = {
            "front.webp": "seen from the front at an angle, parked by a concrete wall in bright sunlight.",
            "side.webp": "in profile beside a wooden railing, overlooking the ocean at sunset.",
            "rear.webp": "seen from behind at an angle in a wet parking lot surrounded by trees.",
        }
        project = self.db.create_project("Fastback · Example", "ohwx_fastback", "car")
        pid = project["id"]
        try:
            result = self.import_files(pid, [(folder / name, name) for name in captions], defer_finalize=False)
            if result["imported"] != len(captions):
                raise ValueError("Cannot load the car example. Check that all three example images are installed.")
            for image_id, description in zip(result["ids"], captions.values()):
                self.update_image(pid, image_id, {"caption": f"A photo of {subject_name(project)} {description}"})
            self.finalize_import(pid)
        except Exception:
            self.delete_project(pid)
            raise
        return project

    def import_folder(self, ctx, project_id: str, folder: str, recursive: bool = True) -> dict:
        if not str(folder).strip():  # Path("") is the server's working directory
            raise ValueError("Choose a folder to import.")
        root = Path(folder).expanduser()
        if not root.is_dir():
            raise ValueError(f"Folder not found: {root}")
        files = []
        for directory, subdirs, names in os.walk(root):
            ctx.check()
            base = Path(directory)
            subdirs[:] = [name for name in subdirs if recursive and not name.startswith(".")]
            for name in names:
                path = base / name
                if is_supported(path) and not path.is_symlink() and path.is_file():
                    files.append((path, str(path.relative_to(root))))
                    if len(files) > MAX_FOLDER_FILES:
                        raise ValueError(f"More than {MAX_FOLDER_FILES:,} photos. Import smaller folders separately.")
        if not files:
            raise ValueError("No supported images (jpg, png, webp, avif, heic, …) in that folder.")
        files.sort(key=lambda item: (item[1].casefold(), item[1]))
        ctx.update(progress=0, total=len(files), message=f"Found {len(files)} images", force=True)
        summary = self.import_files(project_id, files, ctx=ctx)
        self.finalize_import(project_id)
        ctx.check()
        summary.pop("ids", None)
        return summary

    def schedule_finalize(self, project_id: str, delay: float = 0.8):
        """Debounce dataset-wide work while uploads are still streaming in."""
        with self._timer_lock:
            previous = self._finalize_timers.get(project_id)
            if previous:
                previous.cancel()
            timer = threading.Timer(delay, self.finalize_import, args=(project_id,))
            timer.daemon = True
            self._finalize_timers[project_id] = timer
            timer.start()

    def finalize_import(self, project_id: str):
        with self._timer_lock:
            timer = self._finalize_timers.get(project_id)
            current = threading.current_thread()
            if isinstance(current, threading.Timer) and current is not timer:
                return  # a newer upload superseded this timer
            if timer:
                timer.cancel()
                del self._finalize_timers[project_id]
        try:
            self.mark_near_duplicates(project_id)
            self.refresh_identity(project_id)
            self.queue_subject_scan(project_id)
        except KeyError:
            return  # project deleted meanwhile
        self.publish_refresh(project_id, "import")

    # --- subject grouping -----------------------------------------------------------
    def subject_key(self, project_id: str) -> str:
        """Only embeddings for the current detector query and models can be reused."""
        return models.subject_embedding(self.db.project(project_id)["class_word"])

    def subject_vectors(self, project_id: str, model: str | None = None) -> dict[str, np.ndarray]:
        """Subject embeddings by image id (current subject models and class word only)."""
        rows = self.db.query("SELECT image_id, embedding FROM subjects WHERE project_id=? AND model=? ORDER BY rowid",
                             (project_id, model if model is not None else self.subject_key(project_id)))
        return {r["image_id"]: np.frombuffer(r["embedding"], dtype=np.float32) for r in rows}

    def recluster_subjects(self, project_id: str):
        model = self.subject_key(project_id)
        vectors = self.subject_vectors(project_id, model)
        if not vectors:
            return
        ids = list(vectors)
        threshold = float(self.db.settings()["subject_cluster_threshold"])
        labels = cluster_embeddings(np.stack(list(vectors.values())), threshold)
        with self.db.tx() as conn:
            conn.executemany("UPDATE subjects SET cluster=? WHERE image_id=? AND model=?",
                             [(int(label), image_id, model) for label, image_id in zip(labels, ids)])

    def _unscanned_subjects(self, project_id: str, model: str):
        # Avoid loading the full embedding matrix just to find missing IDs.
        return self.db.query(
            "SELECT i.id FROM images i LEFT JOIN subjects s ON s.image_id=i.id AND s.model=? "
            "WHERE i.project_id=? AND s.image_id IS NULL ORDER BY i.position", (model, project_id))

    def _subject_boxes(self, project: dict) -> dict:
        model = models.subject_embedding(project["class_word"])
        rows = self.db.query("SELECT image_id, box FROM subjects WHERE project_id=? AND model=? AND box IS NOT NULL",
                             (project["id"], model))
        return {row["image_id"]: json.loads(row["box"]) for row in rows}

    def queue_subject_scan(self, project_id: str):
        """Embed new photos in the background once the models and worker are available."""
        timer = self._subject_timers.pop(project_id, None)
        if timer:
            timer.cancel()
        project = self.db.project(project_id)
        try:
            validate_object_type(project["class_word"])
        except ValueError:
            return None  # An older project needs its object type corrected.
        model = models.subject_embedding(project["class_word"])
        skip = self._subject_skip[project_id].setdefault(model, set())
        if all(i["id"] in skip for i in self._unscanned_subjects(project_id, model)):
            return None
        if not models.subject_models_installed(self.data_dir) or \
                not Path(self.db.settings().get("caption_python") or "").is_file():
            return None  # the Select step offers the download / a manual scan instead
        try:
            return self.tasks.submit("subjects", lambda ctx: self.scan_subjects(ctx, project_id, automatic=True),
                                     project_id=project_id, label="Match objects")
        except ValueError:
            # A scan is running. It picks up new photos between batches, but may already be
            # past its last check: look again once it has finished.
            timer = threading.Timer(1.5, self._retry_subject_scan, args=(project_id,))
            timer.daemon = True
            self._subject_timers[project_id] = timer
            timer.start()
            return None

    def _retry_subject_scan(self, project_id: str):
        try:
            self.queue_subject_scan(project_id)
        except KeyError:
            pass  # project deleted meanwhile

    def scan_subjects(self, ctx, project_id: str, rescan: bool = False, automatic: bool = False) -> dict:
        """Embed photos that have no subject embedding yet (all photos when
        ``rescan``), then regroup and re-score. An ``automatic`` scan skips photos
        that failed before (or whose scan was cancelled); an explicit one retries them."""
        directory = self.project_dir(project_id)
        class_word = validate_object_type(self.db.project(project_id)["class_word"])
        model = models.subject_embedding(class_word)
        skip = self._subject_skip[project_id].setdefault(model, set())
        todo = self.db.images(project_id) if rescan else \
            [i for i in self._unscanned_subjects(project_id, model) if not (automatic and i["id"] in skip)]
        attempted, failed = set(), 0
        while todo and self.subject_key(project_id) == model:
            ctx.update(progress=len(attempted), total=len(attempted) + len(todo), message="Matching objects",
                       force=True)
            items = [{"id": i["id"], "image": str(directory / "previews" / f"{i['id']}.jpg")} for i in todo]
            rows = []
            try:
                for image_id, vector, error, *detection in self.captions.embed(ctx, items, class_word):
                    attempted.add(image_id)
                    if error:
                        failed += 1
                        skip.add(image_id)
                        print(f"subject embedding failed for {image_id}: {error}")
                    else:
                        skip.discard(image_id)
                        box = detection[0] if detection else None
                        rows.append((image_id, project_id, model, vector.tobytes(), json.dumps(box) if box else None))
                    ctx.update(progress=len(attempted), message=f"Scanned {len(attempted)} photos")
            except BaseException:
                # Worker failure or cancel: don't restart automatically on every import or slider move.
                skip.update(i["id"] for i in todo if i["id"] not in attempted)
                raise
            finally:
                with self.db.tx() as conn:
                    conn.executemany("INSERT OR REPLACE INTO subjects (image_id, project_id, model, embedding, box) "
                                     "SELECT ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM images WHERE id=?)",
                                     [(*row, row[0]) for row in rows])
            if ctx.cancelled:
                skip.update(i["id"] for i in todo if i["id"] not in attempted)
            ctx.check()
            # Photos imported while this scan ran; failed ones are not retried here.
            todo = [i for i in self._unscanned_subjects(project_id, model)
                    if i["id"] not in attempted and i["id"] not in skip]
        self.recluster_subjects(project_id)
        self.refresh_identity(project_id)
        self.publish_refresh(project_id, "subjects")
        return {"images": len(attempted) - failed, "failed": failed}

    def mark_near_duplicates(self, project_id: str):
        """Flag re-saved copies and burst shots. In each group of look-alikes
        the largest (then sharpest) photo is kept as the original."""
        rows = self.db.query("SELECT id, dhash, duplicate_of, width, height, quality FROM images "
                             "WHERE project_id=? ORDER BY position", (project_id,))
        if not rows:
            return
        parsed = [parse_signature(r["dhash"]) for r in rows]
        horizontal = np.array([p[0] for p in parsed], dtype=np.uint64)
        vertical = np.array([p[1] for p in parsed], dtype=np.uint64)
        colors = np.array([p[2] or (0, 0, 0) for p in parsed], dtype=np.int16)
        has_color = np.array([p[2] is not None for p in parsed])
        ones = np.bitwise_count(horizontal) + np.bitwise_count(vertical)
        structured = (ones >= 16) & (ones <= 112)  # near-constant hashes carry little evidence
        parent = list(range(len(rows)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(1, len(rows)):
            if not rows[i]["dhash"]:
                continue
            # Horizontal distance alone rules out most pairs. Only gather
            # vertical hashes and color triples for surviving candidates.
            dh = np.bitwise_count(horizontal[:i] ^ horizontal[i])
            candidates = np.flatnonzero(dh <= (4 if structured[i] else 0))
            if not candidates.size:
                continue
            dv = np.bitwise_count(vertical[candidates] ^ vertical[i])
            close_color = np.abs(colors[candidates] - colors[i]).max(axis=1) <= 10
            close_color |= ~(has_color[candidates] & has_color[i])
            limit = np.where(structured[candidates] & structured[i], 4, 0)
            for j in candidates[(dh[candidates] <= limit) & (dv <= limit) & close_color]:
                if rows[j]["dhash"]:
                    parent[find(i)] = find(int(j))
        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(rows)):
            groups[find(i)].append(i)

        def rank(i):
            quality = json.loads(rows[i]["quality"] or "{}")
            return (rows[i]["width"] * rows[i]["height"], quality.get("sharpness", 0), -i)

        updates = []
        for members in groups.values():
            keeper = members[0] if len(members) == 1 else max(members, key=rank)
            for i in members:
                duplicate_of = None if i == keeper else rows[keeper]["id"]
                if duplicate_of != rows[i]["duplicate_of"]:
                    updates.append((duplicate_of, rows[i]["id"]))
        if updates:
            with self.db.tx() as conn:
                conn.executemany("UPDATE images SET duplicate_of=? WHERE id=?", updates)

    def subject_groups(self, project_id: str) -> dict:
        project = self.db.project(project_id)
        identity = project["config"]["identity"]
        model = models.subject_embedding(project["class_word"])
        references = set(identity.get("reference_images") or [])
        rows = self.db.query("SELECT s.image_id, s.cluster, i.quality FROM subjects s JOIN images i ON i.id = s.image_id "
                             "WHERE s.project_id=? AND s.model=? AND s.cluster IS NOT NULL",
                             (project_id, model))
        groups: dict[int, dict] = {}
        for row in rows:
            entry = groups.setdefault(row["cluster"], {"cluster": row["cluster"], "images": 0, "cover": None,
                                                       "cover_quality": -1.0, "selected": False})
            entry["images"] += 1
            sharpness = json.loads(row["quality"] or "{}").get("sharpness") or 0
            if sharpness > entry["cover_quality"]:
                entry["cover"], entry["cover_quality"] = row["image_id"], sharpness
            entry["selected"] |= row["image_id"] in references
        ordered = sorted(groups.values(), key=lambda group: -group["images"])
        for group in ordered:
            del group["cover_quality"]
        unscanned = self.db.one(
            "SELECT COUNT(*) FROM images i LEFT JOIN subjects s ON s.image_id=i.id AND s.model=? "
            "WHERE i.project_id=? AND s.image_id IS NULL", (model, project_id))[0]
        return {"groups": ordered, "references": sorted(references), "unscanned": unscanned,
                "threshold": identity["threshold"],
                "default_threshold": DEFAULT_PROJECT_CONFIG["identity"]["threshold"],
                "subjects_ready": models.subject_models_installed(self.data_dir)}

    def set_identity(self, project_id: str, *, cluster=None, covers=None, threshold=None) -> dict:
        """Select one or more views using their cover photos, not transient cluster numbers."""
        project = self.db.project(project_id)
        identity = {}
        if cluster is not None and covers is not None:
            raise ValueError("Choose either a cluster or group covers.")
        if covers is not None or cluster is not None:
            model = models.subject_embedding(project["class_word"])
            rows = self.db.query("SELECT image_id, cluster, embedding FROM subjects WHERE project_id=? AND model=? "
                                 "AND cluster IS NOT NULL ORDER BY rowid", (project_id, model))
            groups = defaultdict(dict)
            labels = {}
            for row in rows:
                iid, label = row["image_id"], row["cluster"]
                labels[iid] = label
                groups[label][iid] = np.frombuffer(row["embedding"], dtype=np.float32)
            if cluster is not None:
                chosen = [cluster]
            else:
                chosen = list(dict.fromkeys(labels.get(iid) for iid in covers))
            references = []
            for label in chosen:
                if label not in groups:
                    raise ValueError("That photo group was not found. Rescan photos and try again.")
                members = groups[label]
                anchor = centroid(list(members.values()))
                if anchor is None:
                    raise ValueError("Could not compare this group. Select another group or rescan the photos.")
                references.extend(sorted(members, key=lambda iid: -float(members[iid] @ anchor))[:64])
            identity["reference_images"] = references
        if threshold is not None:
            value = float(threshold)
            if not 0.1 <= value <= 0.9:
                raise ValueError("Match threshold must be between 0.1 and 0.9.")
            identity["threshold"] = value
        self.db.update_project(project_id, config={"identity": identity})
        self.refresh_identity(project_id)
        self.queue_subject_scan(project_id)
        self.publish_refresh(project_id, "identity")
        return self.subject_groups(project_id)

    def refresh_identity(self, project_id: str):
        """Match the closest selected view. Preserve manual inclusion choices."""
        with self.db.tx() as conn:
            project = self.db.project(project_id)
            identity = project["config"]["identity"]
            threshold = float(identity["threshold"])
            references = set(identity["reference_images"])
            scores = {}
            if references:
                # Keep a front and a rear view distinct instead of diluting both
                # by averaging them into a single, less representative vector.
                groups = defaultdict(list)
                vectors = {}
                model = models.subject_embedding(project["class_word"])
                for row in conn.execute("SELECT image_id, cluster, embedding FROM subjects "
                                        "WHERE project_id=? AND model=?", (project_id, model)):
                    iid = row["image_id"]
                    vectors[iid] = np.frombuffer(row["embedding"], dtype=np.float32)
                    if iid in references:
                        groups[row["cluster"]].append(vectors[iid])
                anchors = [c for members in groups.values() if (c := centroid(members)) is not None]
                if anchors:
                    matrix = np.stack(anchors)
                    scores = {iid: round(float((matrix @ v).max()), 4) for iid, v in vectors.items()}
            boxes = self._subject_boxes(project)
            resolution = project["config"]["resolution"]
            for image in conn.execute("SELECT id, included, include_mode, duplicate_of, identity_score, "
                                      "width, height, crop, crop_mode FROM images WHERE project_id=?", (project_id,)):
                score = scores.get(image["id"])
                fields = {}
                if score != image["identity_score"]:
                    fields["identity_score"] = score
                if image["crop_mode"] == "auto":
                    crop = framing.automatic_crop(image["width"], image["height"], resolution, boxes.get(image["id"]))
                    if not image["crop"] or crop != json.loads(image["crop"]):
                        fields["crop"] = crop
                if image["include_mode"] == "auto":
                    matches = not scores or (score is not None and score >= threshold)
                    included = not image["duplicate_of"] and matches
                    if included != image["included"]:
                        fields["included"] = included
                self.db.update_image(image["id"], conn, **fields)

    # --- framing ------------------------------------------------------------------
    def apply_framing(self, project_id: str, *, ids=None, reset=False, only_missing=False, publish=True) -> dict:
        updated = []
        with self.db.tx() as conn:
            project = self.db.project(project_id)
            resolution = int(project["config"]["resolution"])
            boxes = self._subject_boxes(project)
            for image in self.db.images(project_id, ids):
                if only_missing and image["crop"] is not None:
                    continue
                if image["crop_mode"] == "manual" and not reset:
                    continue
                crop = framing.automatic_crop(image["width"], image["height"], resolution, boxes.get(image["id"]))
                self.db.update_image(image["id"], conn, crop=crop, crop_mode="auto")
                updated.append(image["id"])
        if publish and updated:
            if len(updated) > 40:
                self.publish_refresh(project_id, "framing")
            else:
                self.publish_images(project_id, updated)
        return {"updated": len(updated)}

    def set_resolution(self, project_id: str, resolution: int):
        if resolution not in framing.RESOLUTIONS:
            raise ValueError(f"Resolution must be one of {framing.RESOLUTIONS}.")
        # Exporters must never see the new resolution with half-retargeted crops.
        with self.db.tx() as conn:
            project = self.db.project(project_id)
            project["config"]["resolution"] = resolution
            conn.execute("UPDATE projects SET config=?, updated_at=? WHERE id=?",
                         (json.dumps(project["config"]), time.time(), project_id))
            boxes = self._subject_boxes(project)
            for image in self.db.images(project_id):
                if image["crop_mode"] == "manual" and image["crop"]:
                    crop = framing.retarget(image["crop"], image["height"], resolution, width=image["width"])
                else:
                    crop = framing.automatic_crop(image["width"], image["height"], resolution, boxes.get(image["id"]))
                self.db.update_image(image["id"], conn, crop=crop)
        self.publish_refresh(project_id, "resolution")

    def update_image(self, project_id: str, image_id: str, changes: dict) -> dict:
        fields = {}
        with self.db.tx() as conn:
            image = self.db.image(project_id, image_id)
            if "crop" in changes:
                if not isinstance(changes["crop"], dict):
                    raise ValueError("Crop must be an object.")
                resolution = self.db.project(project_id)["config"]["resolution"]
                fields["crop"] = framing.normalize_crop(changes["crop"], image["width"], image["height"], resolution)
                fields["crop_mode"] = "manual"
            if "included" in changes:
                fields["included"] = bool(changes["included"])
                fields["include_mode"] = "manual"
            if "caption" in changes:
                caption = " ".join(str(changes["caption"]).split())[:4000]
                if caption != image["caption"]:
                    fields.update(caption=caption, caption_status="edited" if caption else "none", reviewed=False)
            if "reviewed" in changes:
                fields["reviewed"] = bool(changes["reviewed"])
            if fields:
                self.db.update_image(image_id, conn, **fields)
                self.db.touch_project(project_id, conn)
        if fields:
            self.publish_images(project_id, [image_id])
        return self.image_detail(project_id, image_id)

    def bulk(self, project_id: str, ids: list[str], action: str) -> dict:
        ids = [image["id"] for image in self.db.images(project_id, ids)]
        if not ids:
            return {"updated": 0}
        if action == "delete":
            return self.delete_images(project_id, ids)
        mapping = {
            "include": {"included": 1, "include_mode": "manual"},
            "exclude": {"included": 0, "include_mode": "manual"},
            "auto_include": {"include_mode": "auto"},
            "review": {"reviewed": 1},
        }
        if action not in mapping:
            raise ValueError("Unknown bulk action.")
        with self.db.tx() as conn:
            for image_id in ids:
                self.db.update_image(image_id, conn, **mapping[action])
            self.db.touch_project(project_id, conn)
        if action == "auto_include":
            self.refresh_identity(project_id)
        self.publish_images(project_id, ids)
        return {"updated": len(ids)}

    def delete_images(self, project_id: str, ids: list[str]) -> dict:
        directory = self.project_dir(project_id)
        images = self.db.images(project_id, ids)
        with self.db.tx() as conn:
            for image_id in ids:
                conn.execute("DELETE FROM images WHERE id=? AND project_id=?", (image_id, project_id))
            config = self.db.project(project_id)["config"]
            identity = config["identity"]
            references = identity.get("reference_images") or []
            remaining = [image_id for image_id in references if image_id not in ids]
            if remaining != references:
                identity["reference_images"] = remaining
                conn.execute("UPDATE projects SET config=? WHERE id=?", (json.dumps(config), project_id))
            self.db.touch_project(project_id, conn)
        for image in images:
            for folder in ("previews", "thumbs"):
                (directory / folder / f"{image['id']}.jpg").unlink(missing_ok=True)
            (directory / image["file"]).unlink(missing_ok=True)
        self.recluster_subjects(project_id)
        self.mark_near_duplicates(project_id)
        self.refresh_identity(project_id)
        self.publish_refresh(project_id, "delete")
        return {"deleted": len(images)}

    def delete_project(self, project_id: str):
        directory = self.data_dir / "projects" / safe_id(project_id)
        for timers in (self._finalize_timers, self._subject_timers):
            timer = timers.pop(project_id, None)
            if timer:
                timer.cancel()
        self._subject_skip.pop(project_id, None)
        try:
            shutil.rmtree(directory)
        except FileNotFoundError:
            if directory.exists():
                raise
        self.db.delete_project(project_id)

    # --- captions -----------------------------------------------------------------
    def starter_captions(self, project_id: str, sidecars: dict[str, str] | None = None, *, ids=None) -> dict:
        """Seed only blank, included captions. Preserve manual work and review flags."""
        with self.db.tx() as conn:
            starter = "A photo of " + subject_name(self.db.project(project_id))
            changed = []
            for image in self.db.images(project_id, ids if sidecars is None else sidecars):
                if not image["included"] or image["caption"].strip():
                    continue
                image_id = image["id"]
                caption = starter if sidecars is None else " ".join(sidecars[image_id].split())
                if caption:
                    self.db.update_image(image_id, conn, caption=caption, caption_status="edited", reviewed=False)
                    changed.append(image_id)
            if changed:
                self.db.touch_project(project_id, conn)
        self.publish_images(project_id, changed)
        return {"changed": len(changed)}

    def caption_bulk(self, project_id: str, find: str, replace: str) -> dict:
        if not find:
            return {"changed": 0}
        changed = []
        with self.db.tx() as conn:
            for image in self.db.images(project_id):
                if not image["included"] or find not in image["caption"]:
                    continue
                caption = " ".join(image["caption"].replace(find, replace).split())
                if len(caption) > 4000:
                    raise ValueError("A replacement would exceed 4,000 characters. No captions were changed.")
                if caption != image["caption"]:
                    self.db.update_image(image["id"], conn, caption=caption,
                                         caption_status="edited" if caption else "none", reviewed=False)
                    changed.append(image["id"])
            if changed:
                self.db.touch_project(project_id, conn)
        if len(changed) > 40:
            self.publish_refresh(project_id, "captions")
        else:
            self.publish_images(project_id, changed)
        return {"changed": len(changed)}
