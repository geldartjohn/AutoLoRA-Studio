"""Benchmark editing a large temporary project. No photos, GPU or network required."""
import argparse
import os
import random
import tempfile
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from autolora import app, framing


def populate(studio, count):
    """Synthetic metadata, unique signatures and 384-element embeddings for three views."""
    db = studio.db
    pid = db.create_project("Kettle", "ohwx_tea", "kettle")["id"]
    model = studio.subject_key(pid)
    rng = random.Random(101)
    vectors = np.zeros((3, 384), dtype=np.float32)
    vectors[0, 0], vectors[1, :2], vectors[2, 2] = 1, (.6, .8), 1
    crop = framing.center_crop(4032, 3024, 1024)
    with db.tx() as conn:
        for index in range(count):
            iid = f"{index:032x}"
            db.insert_image({
                "id": iid, "project_id": pid, "position": index,
                "file": f"originals/{iid}.jpg", "filename": f"kettle-{index}.jpg",
                "width": 4032, "height": 3024, "sha256": f"{index:064x}",
                "dhash": rng.randbytes(19).hex(), "crop": crop,
                "quality": {"sharpness": index % 100, "megapixels": 12.2, "flags": []},
                "caption": f"Photo of ohwx_tea kettle on a kitchen counter, view {index}.",
                "caption_status": "edited",
            }, conn)
            group = index % len(vectors)
            conn.execute("INSERT INTO subjects(image_id, project_id, model, cluster, embedding) "
                         "VALUES (?, ?, ?, ?, ?)", (iid, pid, model, group, vectors[group].tobytes()))
    return pid


def run(client, count, repeats):
    studio = app.S()
    studio.gpu_vram_mb = lambda: None
    studio.queue_subject_scan = lambda pid: None
    pid = populate(studio, count)
    url = f"/api/projects/{pid}"

    def measure(label, operation, check):
        times = []
        for i in range(repeats + 1):
            start = perf_counter()
            response = operation(i)
            times.append((perf_counter() - start) * 1000)
            response.raise_for_status()
            if not check(response.json(), i):
                raise RuntimeError(f"Unexpected response for {label}")
        print(f"{label:<24} {median(times[1:]):8.2f} ms")

    print(f"{count} photos · median of {repeats} requests after one warmup")
    measure("Open project", lambda _: client.get(url), lambda r, _: len(r["images"]) == count)
    measure("Review training recipe", lambda _: client.get(url + "/recipe"), lambda r, _: r["included"] == count)
    measure("Change resolution", lambda i: client.patch(url, json={"config": {"resolution": 1024 if i % 2 else 768}}),
            lambda r, i: r["config"]["resolution"] == (1024 if i % 2 else 768))
    studio.set_identity(pid, cluster=0)
    thresholds = [.5, .7]

    def matched(result, i):
        expected = (count + 2) // 3 if i % 2 else count - count // 3
        return (result["threshold"] == thresholds[i % 2] and
                studio.db.one("SELECT SUM(included) FROM images WHERE project_id=?", (pid,))[0] == expected)

    measure("Change match threshold",
            lambda i: client.post(url + "/matches", json={"threshold": thresholds[i % 2]}), matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=2000)
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    if args.images < 3 or args.runs < 1:
        parser.error("Use at least 3 photos and 1 run.")
    with tempfile.TemporaryDirectory(prefix="autolora-project-") as root, \
            patch.dict(os.environ, AUTOLORA_DATA_DIR=root, HF_HUB_CACHE=root + "/cache"), \
            TestClient(app.app, base_url="http://127.0.0.1") as client:
        run(client, args.images, args.runs)


if __name__ == "__main__":
    main()
