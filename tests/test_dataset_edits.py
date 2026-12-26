"""Dataset edits must preserve manual decisions, gallery order and the browser payload."""
import asyncio
import json
import sqlite3

import numpy as np
import pytest

from autolora import framing
from autolora.events import EventBus


@pytest.fixture()
def dataset(studio):
    db = studio.db
    pid = db.create_project("Kettle", "ohwx_tea", "kettle")["id"]
    for i in range(6):
        db.insert_image({
            "id": str(i), "project_id": pid, "position": i, "filename": f"thé-{i}.jpg",
            "file": f"originals/{i}.jpg", "sha256": f"{i:064x}", "width": 1600, "height": 640,
            "quality": {"sharpness": i * 10, "flags": []}, "crop": framing.center_crop(1600, 640, 1024),
        })
    return pid


def test_match_threshold_reuses_scores_and_preserves_manual_choices(studio, dataset, monkeypatch):
    pid = dataset
    model = studio.subject_key(pid)
    with studio.db.tx() as conn:
        for i, coords in enumerate(((1, 0), (.6, .8), (0, 1), (1, 0), (1, 0))):
            conn.execute("INSERT INTO subjects(image_id, project_id, model, embedding, cluster) VALUES(?,?,?,?,?)",
                         (str(i), pid, model, np.asarray(coords, dtype=np.float32).tobytes(), i if i < 4 else None))
        studio.db.update_image("3", conn, duplicate_of="0")
    studio.update_image(pid, "0", {"included": False})
    studio.update_image(pid, "2", {"included": True})
    result = studio.set_identity(pid, cluster=0, threshold=.5)
    assert result["unscanned"] == 1 and len(result["groups"]) == 4
    assert [i["included"] for i in studio.db.images(pid)] == [False, True, True, False, True, False]

    def unexpected(*args, **kwargs):
        pytest.fail("Threshold-only edits should not recalculate crops or score vectors.")

    monkeypatch.setattr(framing, "automatic_crop", unexpected)
    monkeypatch.setattr(studio, "refresh_identity", unexpected)
    studio.set_identity(pid, threshold=.7)
    assert [i["included"] for i in studio.db.images(pid)] == [False, False, True, False, True, False]
    studio.bulk(pid, ["0", "2"], "auto_include")
    studio.set_identity(pid, threshold=.6)
    assert [i["included"] for i in studio.db.images(pid)] == [True, True, False, False, True, False]


def test_same_size_photos_keep_independent_crop_geometry(studio, dataset):
    pid = dataset
    manual = studio.update_image(pid, "0", {"crop": {"aspect": "1:1", "x": .1, "y": .1, "w": .3, "h": .5}})["crop"]
    box = [.8, .2, 1, .6]
    with studio.db.tx() as conn:
        conn.execute("INSERT INTO subjects(image_id, project_id, model, embedding, box) VALUES(?,?,?,?,?)",
                     ("1", pid, studio.subject_key(pid), b"unused", json.dumps(box)))
    studio.set_resolution(pid, 768)
    crops = [i["crop"] for i in studio.db.images(pid)]
    assert crops[0] == framing.retarget(manual, 640, 768, width=1600)
    assert crops[1] == framing.automatic_crop(1600, 640, 768, box)
    assert crops[1]["subject"] and crops[1]["x"] > crops[2]["x"]
    assert all(c == framing.center_crop(1600, 640, 768) and "subject" not in c for c in crops[2:])
    before = studio.db.conn().total_changes
    assert studio.apply_framing(pid) == {"updated": 0}
    studio.set_resolution(pid, 768)
    assert studio.db.conn().total_changes == before


def test_grouping_repeated_signatures_keeps_sharpest_and_handles_missing(studio, dataset):
    # Colors at opposite ends only match each other through the middle shade.
    for i, red in enumerate((10, 20, 30, 20)):
        studio.db.update_image(str(i), dhash="aa" * 16 + f"{red:02x}0000")
    studio.db.update_image("5", duplicate_of="0")
    studio.mark_near_duplicates(dataset)
    assert [i["duplicate_of"] for i in studio.db.images(dataset)] == ["3", "3", "3", None, None, None]


def test_large_selection_preserves_order_and_project_boundary(studio, dataset):
    db = studio.db
    other = db.create_project("Bowl", "ohwx_wood", "bowl")["id"]
    db.insert_image({"id": "extra", "project_id": other, "filename": "extra.jpg", "file": "extra.jpg",
                     "width": 500, "height": 500, "sha256": "a" * 64})
    selected = ["4", "extra", "0", "4", "2", "unknown"]
    conn = db.conn()
    limit = conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 4)
    try:
        assert db.images(dataset, selected, columns=("filename",)) == [
            {"filename": f"thé-{i}.jpg"} for i in (0, 2, 4)]
        assert studio.bulk(dataset, selected, "review") == {"updated": 3}
    finally:
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, limit)
    assert not db.image(other, "extra")["reviewed"]
    assert [i["reviewed"] for i in db.images(dataset)] == [True, False, True, False, True, False]


def test_events_use_snapshot_shape_and_skip_reads_without_a_listener(studio, dataset, monkeypatch):
    bus = EventBus()
    monkeypatch.setattr("autolora.studio.bus", bus)
    with monkeypatch.context() as patch:
        patch.setattr(studio, "browser_images", lambda *args: pytest.fail("No listeners"))
        studio.publish_images(dataset, ["0"])

    async def receive():
        queue = bus.subscribe()
        try:
            studio.bulk(dataset, ["2", "0"], "exclude")
            data = json.loads(await asyncio.wait_for(queue.get(), timeout=2))
            assert data == {"type": "images", "project_id": dataset,
                            "images": studio.image_payload(studio.db.images(dataset, ["0", "2"]))}
            assert data["images"][0]["included"] is False
        finally:
            bus.unsubscribe(queue)

    asyncio.run(receive())


@pytest.mark.parametrize("cancelled", [True, False])
def test_interrupted_scan_groups_completed_work(studio, dataset, monkeypatch, ctx, cancelled):
    from autolora.tasks import TaskCancelled

    studio.db.update_project(dataset, config={"identity": {"reference_images": ["0"]}})

    def interrupted(ctx, items, class_word):
        for item in items[:2]:
            yield item["id"], np.array([1, 0], dtype=np.float32), None
        if cancelled:
            ctx.cancelled = True
        else:
            raise RuntimeError("worker stopped")

    monkeypatch.setattr(studio.captions, "embed", interrupted)
    with pytest.raises(TaskCancelled if cancelled else RuntimeError):
        studio.scan_subjects(ctx, dataset)
    info = studio.subject_groups(dataset)
    assert info["unscanned"] == 4
    assert info["groups"] == [{"cluster": 0, "cover": "1", "images": 2, "selected": True}]
    assert [i["identity_score"] for i in studio.db.images(dataset)] == [1, 1, None, None, None, None]
    assert [i["included"] for i in studio.db.images(dataset)] == [True, True, False, False, False, False]
