"""Exercise the WSP workspace in Chrome using disposable local storage."""

import os
import json
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def exercise(root):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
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
        env={**os.environ, "MODELFABRIC_DATA": root},
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        for _ in range(100):
            try:
                urlopen(base, timeout=1).close()
                break
            except OSError:
                time.sleep(0.15)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))

            def button(name):
                return page.get_by_role("button", name=name, exact=True)

            def example(kind):
                page.goto(base)
                page.get_by_text("Weight programming examples", exact=True).click()
                page.get_by_label("Example", exact=True).select_option(kind)
                button("Open example").click()
                expect(button("Save programmed model")).to_be_enabled()

            example("affine")
            expect(page.get_by_label("Weight", exact=True)).to_have_value("2")
            page.get_by_label("Bias", exact=True).fill("4")
            button("Save programmed model").click()
            expect(
                page.get_by_role("heading", name="Validation results")
            ).to_be_visible(timeout=30000)
            page.get_by_label("x", exact=True).fill("3")
            button("Predict row").click()
            expect(page.locator("output")).to_contain_text("10")
            page.get_by_text("Compare all methods on this split", exact=True).click()
            expect(page.get_by_role("cell", name="MAE 1", exact=True)).to_be_visible()
            with page.expect_download() as download:
                page.get_by_role("link", name="Export pipeline ZIP").click()
            assert download.value.suggested_filename.endswith(".zip")
            example("xor")
            editor = page.get_by_label("Weight program (JSON)")
            original = editor.input_value()
            damaged = json.loads(original)
            damaged["layers"][0]["weights"] = [None]
            page.get_by_label("Weight program file").set_input_files(
                {
                    "name": "bad-shape.json",
                    "mimeType": "application/json",
                    "buffer": json.dumps(damaged).encode(),
                }
            )
            button("Save programmed model").click()
            expect(page.get_by_text("Layer 1: expected", exact=False)).to_be_visible()
            page.get_by_label("Weight program file").set_input_files(
                {
                    "name": "xor.json",
                    "mimeType": "application/json",
                    "buffer": original.encode(),
                }
            )
            button("Save programmed model").click()
            expect(page.get_by_role("heading", name="8 of 8 correct")).to_be_visible(
                timeout=30000
            )
            example("stripes")
            button("Save programmed model").click()
            expect(
                page.get_by_role("heading", name="Validation results")
            ).to_be_visible(timeout=30000)
            row = (
                page.get_by_role("row")
                .filter(has_text="Vertical")
                .filter(has=page.get_by_role("button", name="Inspect row", exact=False))
                .first
            )
            row.get_by_role("button").click()
            expect(page.get_by_alt_text("Vertical stripe fixture")).to_be_visible()
            page.get_by_label("Disable a feature for this prediction").select_option(
                "Vertical edge response"
            )
            expect(
                page.get_by_text(
                    "With Vertical edge response disabled · Horizontal", exact=False
                )
            ).to_be_visible()
            page.reload()
            expect(
                page.get_by_role("heading", name="Validation results")
            ).to_be_visible()
            button("Evaluate held-out test").click()
            expect(page.get_by_role("heading", name="4 of 7 correct")).to_be_visible()
            for record in (
                page.get_by_role("row")
                .filter(has=page.get_by_role("button", name="Inspect row", exact=False))
                .all()
            ):
                cells = record.get_by_role("cell").all_text_contents()
                if cells and cells[-1] != cells[-2]:
                    record.get_by_role("button").click()
                    expect(
                        page.get_by_alt_text(cells[-2] + " stripe fixture")
                    ).to_be_visible()
                    expect(
                        page.get_by_text(
                            "Original · " + cells[-1] + " · scores", exact=False
                        )
                    ).to_be_visible()
                    break
            else:
                raise AssertionError(
                    "Expected a rotated stripe classified in the other direction."
                )
            assert not errors, errors
            print(
                "Chrome passed: example projects, manual editing, save, prediction, comparison, ZIP, filter ablation and held-out test.",
                flush=True,
            )
            browser.close()
    finally:
        if server.poll() is None:
            subprocess.run(
                ["taskkill", "/pid", str(server.pid), "/t", "/f"],
                capture_output=True,
                check=True,
            )
            server.wait(timeout=15)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        exercise(root)
