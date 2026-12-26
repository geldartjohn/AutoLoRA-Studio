"""SQLite persistence. Rows are normalized so a caption edit touches one row,
not a whole project document, and large image sets stay fast."""
from __future__ import annotations

import copy
import json
import re
import sqlite3
import threading
import time
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from .config import SECRET_SETTINGS, coerce_setting, merged_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS projects(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, trigger TEXT NOT NULL,
  class_word TEXT NOT NULL DEFAULT 'car', config TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS images(
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  filename TEXT NOT NULL, file TEXT NOT NULL, sha256 TEXT NOT NULL, dhash TEXT,
  width INTEGER NOT NULL, height INTEGER NOT NULL, bytes INTEGER NOT NULL DEFAULT 0,
  format TEXT, quality TEXT NOT NULL DEFAULT '{}',
  included INTEGER NOT NULL DEFAULT 1, include_mode TEXT NOT NULL DEFAULT 'auto',
  duplicate_of TEXT,
  identity_score REAL,
  crop TEXT, crop_mode TEXT NOT NULL DEFAULT 'auto',
  caption TEXT NOT NULL DEFAULT '', caption_status TEXT NOT NULL DEFAULT 'none',
  reviewed INTEGER NOT NULL DEFAULT 0, position INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS images_project ON images(project_id, position);
CREATE INDEX IF NOT EXISTS images_sha ON images(project_id, sha256);
CREATE TABLE IF NOT EXISTS subjects(
  image_id TEXT PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
  project_id TEXT NOT NULL, model TEXT NOT NULL, embedding BLOB NOT NULL, cluster INTEGER, box TEXT);
CREATE INDEX IF NOT EXISTS subjects_project ON subjects(project_id);
CREATE TABLE IF NOT EXISTS tasks(
  id TEXT PRIMARY KEY, project_id TEXT, kind TEXT NOT NULL, status TEXT NOT NULL,
  progress INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL DEFAULT 0,
  message TEXT NOT NULL DEFAULT '', error TEXT, result TEXT,
  created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS exports(
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  name TEXT NOT NULL, created_at REAL NOT NULL, fingerprint TEXT NOT NULL,
  directory TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '{}',
  toolkit TEXT);
"""

DEFAULT_PROJECT_CONFIG = {
    "resolution": 1024,
    "identity": {"reference_images": [], "threshold": 0.40},
    "caption": {"guidance": ""},
    "recipe": {
        "preset": "zimage:turbo", "steps": 0, "rank": 16, "lr": 0, "batch_size": 1,
        "multires": True, "save_every": 0, "sample_every": 0, "sample_prompts": [],
        "optimizer": "adamw8bit", "caption_dropout": 0.05, "low_vram": "auto",
        "model_path": "", "name": "",
    },
}

IMAGE_COLUMNS = ("id", "project_id", "filename", "file", "sha256", "dhash", "width", "height",
                 "bytes", "format", "quality", "included", "include_mode", "duplicate_of",
                 "identity_score", "crop", "crop_mode", "caption", "caption_status",
                 "reviewed", "position", "created_at", "updated_at")
JSON_IMAGE_COLUMNS = {"quality", "crop"}
# Crop and quality are small, frequently read JSON documents. Parse each
# directly from SQLite text without re-creating a decoder or column map.
decode_image_json = TypeAdapter(dict[str, Any] | None).validate_json
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def new_id() -> str:
    return uuid.uuid4().hex


def safe_id(value: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError("Invalid identifier.")
    return value


def deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        # A legacy editor stored masks separately from original image bytes.
        # Rendering those photos without applying the masks would expose hidden
        # regions. Check before schema creation, migrations or enabling WAL.
        if self.path.is_file():
            with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as existing:
                if any(row[1] == "masks" for row in existing.execute("PRAGMA table_info(images)")):
                    raise ValueError("This library uses an older image format with unsupported masks. "
                                     "Use --data-dir with a separate folder for object projects.")
        self._local = threading.local()
        self._write_lock = threading.RLock()
        with self._write_lock:
            self.conn().executescript(SCHEMA)  # manages its own transaction
        # Existing embeddings remain usable. Rescanning populates their boxes.
        with self.tx() as db:
            if "box" not in {row["name"] for row in db.execute("PRAGMA table_info(subjects)")}:
                db.execute("ALTER TABLE subjects ADD COLUMN box TEXT")

    # --- connection handling -------------------------------------------------
    def conn(self) -> sqlite3.Connection:
        connection = getattr(self._local, "conn", None)
        if connection is None:
            connection = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=30)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=30000")
            self._local.conn = connection
        return connection

    @contextmanager
    def tx(self):
        """Serialized write transaction. Readers are never blocked (WAL)."""
        with self._write_lock:
            connection = self.conn()
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise

    def query(self, sql: str, params=()) -> list[sqlite3.Row]:
        return self.conn().execute(sql, params).fetchall()

    def one(self, sql: str, params=()):
        return self.conn().execute(sql, params).fetchone()

    # --- settings -------------------------------------------------------------
    def settings(self) -> dict:
        saved = {row["key"]: json.loads(row["value"]) for row in self.query("SELECT key, value FROM settings")}
        return merged_settings(saved)

    def public_settings(self) -> dict:
        settings = self.settings()
        for key in SECRET_SETTINGS:
            settings[key] = "********" if settings.get(key) else ""
        return settings

    def save_settings(self, values: dict) -> dict:
        clean = {}
        for key, value in values.items():
            if key in SECRET_SETTINGS and value == "********":
                continue  # unchanged masked secret
            clean[key] = coerce_setting(key, value)
        with self.tx() as db:
            # A stored key belongs to the endpoint for which it was entered.
            if "openai_url" in clean and clean["openai_url"] != self.settings()["openai_url"]:
                clean.setdefault("openai_api_key", "")
            for key, value in clean.items():
                db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, json.dumps(value)))
        return self.public_settings()

    # --- projects -------------------------------------------------------------
    def create_project(self, name: str, trigger: str, class_word: str = "car") -> dict:
        name, trigger = str(name).strip(), str(trigger).strip()
        if not name:
            raise ValueError("Give the project a name.")
        validate_trigger(trigger)
        class_word = validate_object_type(class_word)
        project_id = new_id()
        stamp = time.time()
        config = copy.deepcopy(DEFAULT_PROJECT_CONFIG)
        with self.tx() as db:
            db.execute("INSERT INTO projects VALUES (?,?,?,?,?,?,?)",
                       (project_id, name[:120], trigger, class_word,
                        json.dumps(config), stamp, stamp))
        return self.project(project_id)

    def project(self, project_id: str) -> dict:
        row = self.one("SELECT * FROM projects WHERE id=?", (safe_id(project_id),))
        if row is None:
            raise KeyError("Project not found.")
        project = dict(row)
        project["config"] = deep_merge(DEFAULT_PROJECT_CONFIG, json.loads(project["config"]))
        return project

    def projects(self) -> list[dict]:
        rows = self.query("""
            SELECT p.id, p.name, p.trigger, p.class_word, p.created_at, p.updated_at,
                   COUNT(i.id) AS image_count,
                   COALESCE(SUM(i.included), 0) AS included_count,
                   COALESCE(SUM(CASE WHEN i.included=1 AND i.caption<>'' THEN 1 ELSE 0 END), 0) AS captioned_count,
                   (SELECT id FROM images WHERE project_id=p.id AND included=1 ORDER BY identity_score DESC, position LIMIT 1) AS cover_id
            FROM projects p LEFT JOIN images i ON i.project_id = p.id
            GROUP BY p.id ORDER BY p.updated_at DESC""")
        return [dict(row) for row in rows]

    def update_project(self, project_id: str, *, name=None, trigger=None, class_word=None, config=None) -> dict:
        with self.tx() as db:
            project = self.project(project_id)
            if name is not None:
                name = str(name).strip()
                if not name:
                    raise ValueError("Project name cannot be empty.")
                project["name"] = name[:120]
            if trigger is not None:
                validate_trigger(str(trigger).strip())
                project["trigger"] = str(trigger).strip()
            if class_word is not None:
                project["class_word"] = validate_object_type(class_word)
            if config is not None:
                project["config"] = deep_merge(project["config"], config)
            db.execute("UPDATE projects SET name=?, trigger=?, class_word=?, config=?, updated_at=? WHERE id=?",
                       (project["name"], project["trigger"], project["class_word"],
                        json.dumps(project["config"]), time.time(), project_id))
        return self.project(project_id)

    def touch_project(self, project_id: str, db=None):
        (db or self.conn()).execute("UPDATE projects SET updated_at=? WHERE id=?", (time.time(), project_id))

    def delete_project(self, project_id: str):
        project_id = safe_id(project_id)
        with self.tx() as db:
            db.execute("DELETE FROM tasks WHERE project_id=?", (project_id,))
            db.execute("DELETE FROM projects WHERE id=?", (project_id,))

    # --- images -----------------------------------------------------------------
    def iter_images(self, project_id: str, ids=None, *, columns=IMAGE_COLUMNS,
                    included_only=False) -> Iterator[dict]:
        """Read only requested fields, in dataset order. Callers choose columns, never HTTP clients."""
        if not columns or not set(columns).issubset(IMAGE_COLUMNS):
            raise ValueError("Unknown image columns.")
        params = [project_id]
        where = "project_id=?" + (" AND included=1" if included_only else "")
        conn = self.conn()
        remaining = None
        if ids is not None:
            selected = dict.fromkeys(safe_id(i) for i in ids)
            if not selected:
                return
            if len(selected) < conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER):
                where += f" AND id IN ({','.join('?' * len(selected))})"
                params.extend(selected)
            else:
                # Older SQLite builds cap a query at 999 parameters. Preserve
                # project order and skip unrequested rows before decoding JSON.
                remaining = selected
        fields = ("id," if remaining else "") + ",".join(columns)
        cursor = conn.execute(f"SELECT {fields} FROM images WHERE {where} ORDER BY position, created_at", params)
        cursor.row_factory = None
        documents = JSON_IMAGE_COLUMNS.intersection(columns)
        booleans = {"included", "reviewed"}.intersection(columns)
        for row in cursor:
            if remaining:
                if row[0] not in remaining:
                    continue
                row = row[1:]
            image = dict(zip(columns, row))
            for key in documents:
                if image[key]:
                    image[key] = decode_image_json(image[key])
            for key in booleans:
                image[key] = bool(image[key])
            yield image

    def images(self, project_id: str, ids=None, *, columns=IMAGE_COLUMNS, included_only=False) -> list[dict]:
        return list(self.iter_images(project_id, ids, columns=columns, included_only=included_only))

    def image(self, project_id: str, image_id: str) -> dict:
        row = next(self.iter_images(project_id, [image_id]), None)
        if row is None:
            raise KeyError("Image not found.")
        return row

    def insert_image(self, record: dict, db=None) -> None:
        values = dict(record)
        for key in JSON_IMAGE_COLUMNS:
            if values.get(key) is not None and not isinstance(values[key], str):
                values[key] = json.dumps(values[key])
        values.setdefault("created_at", time.time())
        values.setdefault("updated_at", values["created_at"])
        columns = [c for c in IMAGE_COLUMNS if c in values]
        sql = f"INSERT INTO images ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})"
        (db or self.conn()).execute(sql, [values[c] for c in columns])

    def update_image(self, image_id: str, db=None, **fields) -> None:
        if not fields:
            return
        for key in fields:
            if key not in IMAGE_COLUMNS or key in ("id", "project_id"):
                raise ValueError(f"Cannot update image field {key}.")
        values = {k: (json.dumps(v) if k in JSON_IMAGE_COLUMNS and v is not None else
                      int(v) if isinstance(v, bool) else v) for k, v in fields.items()}
        values["updated_at"] = time.time()
        assignments = ", ".join(f"{k}=?" for k in values)
        (db or self.conn()).execute(f"UPDATE images SET {assignments} WHERE id=?", (*values.values(), image_id))

    # --- tasks ------------------------------------------------------------------
    def save_task(self, task: dict):
        with self.tx() as db:
            db.execute("INSERT OR REPLACE INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (task["id"], task.get("project_id"), task["kind"], task["status"], task["progress"],
                        task["total"], task["message"], task.get("error"),
                        json.dumps(task.get("result")) if task.get("result") is not None else None,
                        task["created_at"], task["updated_at"]))

    # --- exports ----------------------------------------------------------------
    @staticmethod
    def export_from_row(row) -> dict:
        item = dict(row)
        item["summary"] = json.loads(item["summary"] or "{}")
        item["toolkit"] = json.loads(item["toolkit"]) if item["toolkit"] else None
        return item

    def exports(self, project_id: str) -> list[dict]:
        rows = self.query("SELECT * FROM exports WHERE project_id=? ORDER BY created_at DESC", (project_id,))
        return [self.export_from_row(row) for row in rows]

    def export(self, project_id: str, export_id: str) -> dict:
        row = self.one("SELECT * FROM exports WHERE project_id=? AND id=?", (project_id, export_id))
        if row is None:
            raise KeyError("Export not found.")
        return self.export_from_row(row)


def validate_object_type(value: str | None) -> str:
    """Catch obvious category mistakes. A modifier may be part of a product name."""
    category = " ".join(str(value or "").split())
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", category).casefold())
    # Check the final word so a modifier in a product name remains valid.
    if not words or len(category) > 40 or words[-1] in {
        "person", "people", "human", "humans", "man", "men", "woman", "women",
        "boy", "boys", "girl", "girls", "child", "children", "celebrity", "celebrities",
        "character", "characters", "avatar", "avatars", "portrait", "portraits", "selfie", "selfies",
    }:
        raise ValueError("Choose a physical object type, such as a mug, backpack or car.")
    return category


def validate_trigger(trigger: str) -> None:
    if not trigger:
        raise ValueError("Choose a trigger word, e.g. 'ohwx_roadster'.")
    if len(trigger) > 60 or not re.fullmatch(r"[\w][\w\- .']*", trigger, flags=re.UNICODE):
        raise ValueError("Trigger words may use letters, numbers, spaces, '-', '_', '.' and apostrophes (max 60).")
