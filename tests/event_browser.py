"""Drive the event editor in Chrome against a disposable copy of the event acceptance fixture."""

import os
import json
import sqlite3
import subprocess
import sys
import socket
import time
import shutil
import tempfile
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen
from playwright.sync_api import sync_playwright, expect


def exercise(root):
    with closing(sqlite3.connect(root / "fabric.sqlite")) as con:
        items = [
            json.loads(d[0])
            for d in con.execute(
                "select data from event_results where json_extract(data,'$.mode')='connected' order by rowid"
            )
        ]
        first = next(r for r in items if r["rule"]["name"] == "Stop-arm crossing")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    print("Starting isolated server", port, flush=True)
    server = subprocess.Popen(
        [
            str(Path(".venv/Scripts/python.exe").resolve()),
            "-m",
            "uvicorn",
            "fabric.api:app",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env={**os.environ, "MODELFABRIC_DATA": str(root)},
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        for _ in range(60):
            try:
                urlopen(base, timeout=1).close()
                break
            except OSError:
                time.sleep(0.25)
        print("Starting browser", flush=True)
        with sync_playwright() as pw:
            chrome = pw.chromium.launch(channel="chrome", headless=True, timeout=20000)
            page = chrome.new_page(viewport={"width": 1280, "height": 920})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(base + "/#" + first["project"] + "/5/" + first["id"] + "~4")
            print("Opened saved result", flush=True)
            expect(page.get_by_text("Frame 5 of 9", exact=False)).to_be_visible()
            expect(page.get_by_text("Earlier saved rule", exact=False)).to_be_visible()

            def btn(name):
                return page.get_by_role("button", name=name, exact=True)

            btn("Compare this clip").click()
            expect(
                page.get_by_text("1 matched · 1 missed · 0 false alarms", exact=True)
            ).to_be_visible()
            btn("Missed track 3 · 2.000 s").click()
            btn("Play event with context").click()
            expect(page.get_by_text("Frame 7 of 9", exact=False)).to_be_visible(
                timeout=20000
            )
            page.get_by_label("Reviewed plate").fill("XY1234")
            btn("Reject candidate").click()
            expect(page.get_by_text("Reviewed: rejected", exact=False)).to_be_visible()
            with page.expect_download() as download:
                page.get_by_role("link", name="Download event record").click()
            assert download.value.suggested_filename.startswith("event-")
            page.goto(base + "/#" + first["project"] + "/5/" + first["id"] + "~1")
            expect(page.get_by_text("Frame 2 of 9", exact=False)).to_be_visible()
            btn("New scenario").click()
            btn("Parcel template").click()
            page.get_by_label("Scenario name").fill("Browser parcel")
            # Set the detector class before saving.
            page.get_by_label("Detector class", exact=True).select_option("Car")
            btn("Save scenario").click()
            page.get_by_label("Participant track").fill("Parcel A")
            btn("Draw participant box").click()
            page.locator(".event-frame svg").scroll_into_view_if_needed()
            area = page.locator(".event-frame svg").bounding_box()
            page.mouse.move(area["x"] + 30, area["y"] + 30)
            page.mouse.down()
            page.mouse.move(area["x"] + 130, area["y"] + 95)
            page.mouse.up()
            expect(btn("Remove box")).to_be_visible()
            btn("Mark action here").click()
            btn("Next frame").click()
            page.get_by_label("Observation to mark").select_option(label="Exits")
            btn("Mark action here").click()
            btn("Try timeline marks").click()
            expect(
                page.get_by_role("heading", name="1 candidate", exact=True)
            ).to_be_visible()
            btn("Edit scenario").click()
            btn("Move up").last.click()
            btn("Save scenario").click()
            btn("Try timeline marks").click()
            expect(
                page.get_by_role("heading", name="0 candidates", exact=True)
            ).to_be_visible()
            page.get_by_text("Incomplete sequences", exact=False).first.click()
            expect(page.get_by_text("No later Enters", exact=False)).to_be_visible()
            btn("New scenario").click()
            btn("School bus template").click()
            page.get_by_label("Scenario name").fill("Browser bus")
            btn("Save scenario").click()
            page.get_by_label("Participant track").fill("1")
            for label in ("Stopped", "Arm extended"):
                page.get_by_label("Observation to mark").select_option(label=label)
                page.get_by_label("Start (seconds)", exact=True).first.fill("0")
                page.get_by_label("End (seconds)", exact=True).first.fill("3")
                btn("Mark state interval").click()
            page.get_by_label("Observation to mark").select_option(label="Passes")
            page.get_by_label("Participant track").fill("2")
            btn("Next frame").click()
            btn("Mark action here").click()
            btn("Try timeline marks").click()
            expect(
                page.get_by_role("heading", name="1 candidate", exact=True)
            ).to_be_visible()
            page.get_by_text("Observation timeline ·", exact=False).click()
            expect(page.locator(".event-span.active").first).to_be_visible()
            assert not errors, errors
            print(
                "Chrome passed: templates, drawing, annotations, reordering, revision, exact-frame deep links, comparison, playback, review and ZIP."
            )
            chrome.close()
    finally:
        if server.poll() is None:
            subprocess.run(
                ["taskkill", "/pid", str(server.pid), "/t", "/f"],
                capture_output=True,
                check=True,
            )
            server.wait(timeout=15)


if __name__ == "__main__":
    source = Path(sys.argv[1]).resolve()
    if not (source / "fabric.sqlite").is_file():
        raise SystemExit(
            "Pass the fixture directory printed by tests/event_scenarios.py."
        )
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / "event-check"
        shutil.copytree(source, root)
        exercise(root)
