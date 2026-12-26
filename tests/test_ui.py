"""Optional real-browser tests. See CONTRIBUTING.md for the one-line command."""
import os
import socket
import threading
import time
import zipfile

import pytest
import uvicorn

from autolora.app import app
from autolora.config import static_dir

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture()
def page(data_dir, monkeypatch):
    # Ephemeral loopback server and a fresh browser profile. No existing
    # projects, installed ML runtimes or connected Toolkit are required.
    monkeypatch.setattr("autolora.config.ml_python_default", lambda: "")
    errors = []
    browser = None
    with socket.socket() as sock, pw.sync_playwright() as playwright:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                assert thread.is_alive() and time.monotonic() < deadline
                time.sleep(.01)
            browser = playwright.chromium.launch(channel=os.getenv("AUTOLORA_TEST_BROWSER", "chrome"))
            tab = browser.new_page(color_scheme="light")
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.set_default_timeout(8000)
            tab.goto(f"http://127.0.0.1:{sock.getsockname()[1]}")
            yield tab
            assert not errors
        finally:
            if browser:
                browser.close()
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def test_practice_project_to_zip(page):
    page.get_by_role("button", name="Rear three-quarter view").click()
    pw.expect(page.locator(".hero-photo")).to_have_attribute("alt", "Rear three-quarter view")
    assert page.evaluate("getComputedStyle(document.documentElement).colorScheme") == "dark"
    page.get_by_text("Try car example").click()
    pw.expect(page.locator(".tile")).to_have_count(3)
    page.locator(".tile").nth(0).click()
    page.locator(".tile").nth(1).click()
    page.get_by_role("button", name="Compare", exact=True).click()
    pw.expect(page.locator("dialog .compare-photo")).to_have_count(2)
    page.keyboard.press("Escape")
    page.get_by_text("Next · Select").click()
    page.locator(".tile").first.click()
    page.locator(".tile.excluded").click()
    pw.expect(page.locator(".tile:not(.excluded)")).to_have_count(3)
    page.get_by_text("Next · Frame").click()
    page.get_by_text("16:9", exact=True).click()
    pw.expect(page.locator(".chip.on")).to_have_text("16:9")
    page.keyboard.press("ArrowRight")
    pw.expect(page.locator(".stage-label")).to_contain_text("side.webp")
    page.get_by_text("Next · Caption").click()
    text = page.locator(".caption-card textarea").first
    text.fill("A car in the sun")
    page.get_by_text("Next · Train").click()
    page.locator('.check-item', has_text="exact trigger").get_by_role("link").click()
    pw.expect(page.locator(".caption-card")).to_have_count(1)
    text.fill("ohwx_fastback car in the sun")
    text.press("Control+Enter")
    pw.expect(page.locator(".caption-card.reviewed")).to_have_count(1)
    page.get_by_text("Next · Train").click()
    page.get_by_text("Training parameters").click()
    steps = page.locator(".params input").first
    with page.expect_response(lambda r: r.request.method == "PATCH"):
        steps.fill("1500")
    pw.expect(page.get_by_text("1,500", exact=True)).to_be_visible()
    pw.expect(steps).to_be_focused()
    page.get_by_role("button", name="Export dataset").click()
    with page.expect_download() as download:
        page.get_by_role("link", name="ZIP", exact=True).click()
    with zipfile.ZipFile(download.value.path()) as archive:
        captions = [archive.read(n).decode().strip() for n in archive.namelist() if n.endswith(".txt")]
        assert len(captions) == 3 and "ohwx_fastback car in the sun" in captions
        assert b"steps: 1500" in archive.read(next(n for n in archive.namelist() if n.endswith("/recipe.yaml")))


def test_mobile_manual_project(page, tmp_path):
    page.set_viewport_size({"width": 375, "height": 812})
    page.get_by_text("New project").click()
    pw.expect(page.get_by_placeholder("e.g. Trail pack")).to_be_focused()
    page.get_by_placeholder("e.g. Trail pack").fill("Satchel")
    page.get_by_placeholder("e.g. backpack").fill("bag")
    with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/projects")) as created:
        page.get_by_placeholder("e.g. backpack").press("Enter")
    assert created.value.ok
    pw.expect(page.locator("#view")).to_have_attribute("data-view", "import")
    page.locator('input[type=file]').first.set_input_files(str(static_dir() / "example/front.webp"))
    pw.expect(page.locator(".tile")).to_have_count(1)
    for step in ("Select", "Frame", "Caption", "Train", "Caption"):
        page.get_by_role("link", name=step, exact=True).click()
        pw.expect(page.locator("#view")).to_have_attribute("data-view", step.lower())
        assert page.locator("#view").evaluate("el => el.scrollWidth <= el.clientWidth")
    caption = tmp_path / "front.txt"
    caption.write_text("ohwx_satchel bag on a table")
    page.locator('input[accept=".txt"]').set_input_files(str(caption))
    page.get_by_role("button", name="Import", exact=True).click()
    pw.expect(page.locator(".caption-card textarea")).to_have_value(caption.read_text())
    page.get_by_role("link", name="All projects").click()
    page.locator(".project-card").click()
    pw.expect(page.locator("#view")).to_have_attribute("data-view", "caption")
    page.locator(".project-name").click()
    page.get_by_text("Delete project…").click()
    page.get_by_role("button", name="Delete project", exact=True).click()
    pw.expect(page.locator(".hero")).to_be_visible()


def test_settings_save_and_return(page):
    page.get_by_role("link", name="Auto-captioning Manual captions").click()
    page.get_by_text("Other caption models").click()
    pw.expect(page.locator(".other-models .model-row").first).to_be_visible()
    # Queue an endpoint change while the previous save is still in flight.
    held = []
    page.route("**/api/settings", lambda route: held.append(route), times=1)
    with page.expect_request("**/api/settings"):
        page.get_by_role("radio", name="Vision server").click()
    page.get_by_role("button", name="LM Studio", exact=True).click()
    pw.expect(page.get_by_label("Server URL")).to_have_value("http://127.0.0.1:1234/v1")
    held[0].continue_()
    page.get_by_label("API key (optional)").fill("test-only-key")
    page.get_by_role("link", name="All projects").click()
    page.get_by_role("link", name="Settings & models").click()
    pw.expect(page.get_by_label("Server URL")).to_have_value("http://127.0.0.1:1234/v1")
    pw.expect(page.get_by_label("API key (optional)")).to_have_value("********")
    page.get_by_role("button", name="Ollama", exact=True).click()
    pw.expect(page.get_by_label("API key (optional)")).to_have_value("")
    page.get_by_role("link", name="All projects").click()
    page.get_by_role("link", name="Settings & models").click()
    pw.expect(page.get_by_label("API key (optional)")).to_have_value("")


def test_combine_subject_groups(page):
    import numpy as np

    from autolora.app import S

    page.get_by_text("Try car example").click()
    pw.expect(page.locator(".tile")).to_have_count(3)
    # Store two orthogonal groups in lieu of downloading a model in CI.
    studio = S()
    pid = studio.db.projects()[0]["id"]
    key = studio.subject_key(pid)
    images = studio.db.images(pid)
    with studio.db.tx() as conn:
        for image, group in zip(images, (0, 0, 1), strict=True):
            embedding = np.eye(2, dtype=np.float32)[group].tobytes()
            conn.execute("INSERT INTO subjects(image_id,project_id,model,embedding,cluster) VALUES(?,?,?,?,?)",
                         (image["id"], pid, key, embedding, group))
    page.get_by_text("Next · Select").click()
    selected = page.locator('.subject-group[aria-pressed="true"]')
    kept = page.locator(".tile:not(.excluded)")
    page.locator(".subject-group", has_text="2 photos").click()
    pw.expect(kept).to_have_count(2)
    page.locator(".subject-group", has_text="1 photo").click()
    pw.expect(selected).to_have_count(2)
    pw.expect(kept).to_have_count(3)
    page.reload()
    pw.expect(selected).to_have_count(2)
    selected.first.click()
    pw.expect(selected).to_have_count(1)
    selected.click()
    pw.expect(selected).to_have_count(0)
    pw.expect(kept).to_have_count(3)


def test_large_project_applies_deltas_without_replacing_editors(page):
    """Exercise real bulk SSE updates without generating hundreds of large files."""
    import io

    from PIL import Image

    from autolora.app import S

    # Synthetic rows use a tiny thumbnail and no extra image files.
    photo = io.BytesIO()
    Image.new("RGB", (16, 12), "orange").save(photo, format="JPEG")
    page.route("**/images/*/*", lambda route: route.fulfill(body=photo.getvalue(), content_type="image/jpeg"))
    page.get_by_text("Try car example").click()
    tiles = page.locator(".tile")
    pw.expect(tiles).to_have_count(3)
    studio = S()
    pid = studio.db.projects()[0]["id"]
    first = studio.db.images(pid)[0]
    photos = [dict(first, id=f"test{i}", filename=f"photo{i}.jpg", position=i) for i in range(3, 240)]
    with studio.db.tx() as conn:
        for row in photos:
            studio.db.insert_image(row, conn)
    # Later upload batches can finish first. The visible range and Shift-click
    # selection must agree with the project's order even before finalization.
    studio.publish_images(pid, [row["id"] for row in photos[100:]])
    studio.publish_images(pid, [row["id"] for row in photos[:100]])
    pw.expect(tiles).to_have_count(240)
    assert tiles.nth(3).get_attribute("title") == "photo3.jpg"
    assert page.locator(".tile img").count() < 120
    tiles.first.click()
    tiles.last.click(modifiers=["Shift"])
    pw.expect(page.get_by_text("240 selected")).to_be_visible()
    page.get_by_role("button", name="Exclude", exact=True).click()
    pw.expect(page.get_by_text("0 included", exact=True)).to_be_visible()
    pw.expect(page.locator(".selection-bar")).to_be_hidden()
    page.keyboard.press("Control+a")
    page.get_by_role("button", name="Include", exact=True).click()
    pw.expect(page.get_by_text("240 included")).to_be_visible()

    page.get_by_text("Next · Select").click()
    pw.expect(page.locator("#view")).to_have_attribute("data-view", "select")
    pw.expect(tiles).to_have_count(240)
    untouched = tiles.first.locator("img").element_handle()
    tiles.nth(1).click()
    pw.expect(page.locator(".tile.excluded")).to_have_count(1)
    assert untouched.evaluate("image => image.isConnected")
    page.locator(".tile.excluded").click()
    pw.expect(page.get_by_text("240 included")).to_be_visible()

    page.get_by_text("Next · Frame").click()
    strip = page.locator(".crop-cell")
    pw.expect(strip).to_have_count(240)
    assert page.locator(".crop-cell img").count() < 120
    strip.last.click()
    pw.expect(page.locator(".stage-label")).to_contain_text("240 / 240")
    page.keyboard.press("ArrowLeft")
    pw.expect(page.locator(".stage-label")).to_contain_text("239 / 240")
    pw.expect(page.locator(".crop-cell.active img")).to_have_count(1)
    pw.expect(strip.nth(238)).to_be_focused()
    pw.expect(page.locator('.crop-cell[tabindex="0"]')).to_have_count(1)

    page.get_by_text("Next · Caption").click()
    cards = page.locator(".caption-card")
    pw.expect(cards).to_have_count(240)
    assert cards.locator("textarea").count() < 120
    draft = cards.first.locator("textarea")
    handle = draft.element_handle()
    draft.focus()
    studio.update_image(pid, first["id"], {"caption": "ohwx_fastback car on a bridge"})
    pw.expect(draft).to_have_value("ohwx_fastback car on a bridge")
    pw.expect(draft).to_be_focused()
    with page.expect_response(lambda r: r.request.method == "PATCH"):
        draft.fill("ohwx_fastback car in a showroom")
        studio.publish_refresh(pid, "import")
    pw.expect(draft).to_be_focused()
    page.get_by_role("button", name="Mark all reviewed").click()
    pw.expect(page.get_by_text("240/240 reviewed")).to_be_visible()
    assert handle.evaluate("editor => editor.isConnected")
    cards.last.scroll_into_view_if_needed()
    pw.expect(cards.last.locator('input[type="checkbox"]')).to_be_checked()
    pw.expect(draft).to_have_value("ohwx_fastback car in a showroom")


def test_import_refresh_clears_selection_outside_filter(page):
    from autolora.app import S

    page.get_by_text("Try car example").click()
    tiles = page.locator(".tile")
    pw.expect(tiles).to_have_count(3)
    studio = S()
    pid = studio.db.projects()[0]["id"]
    first, _, last = studio.db.images(pid)
    studio.update_image(pid, last["id"], {"included": False})
    page.locator(".chip", has_text="In dataset").click()
    pw.expect(tiles).to_have_count(2)
    tiles.first.click()
    pw.expect(page.get_by_text("1 selected")).to_be_visible()
    studio.db.update_image(first["id"], included=False)
    studio.publish_refresh(pid, "import")
    pw.expect(tiles).to_have_count(1)
    pw.expect(page.locator(".selection-bar")).to_be_hidden()
    page.keyboard.press("Delete")
    pw.expect(page.locator("dialog")).to_have_count(0)
