"""Playwright check of the upload UI (LOCAL viewer) and its absence on the PUBLIC viewer.

    python scripts/browser/check_upload_ui.py LOCAL_URL PUBLIC_URL VIDEO [-] [SCREENSHOT_DIR]

Uploads VIDEO through the file picker with "first 5 seconds", then CANCELs that job from the UI (so it does not take CPU time).
The click-calibration flow is checked by check_calibration_flow.py. Headless: this is not a human clicking through the page.
"""
import json
import sys
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright

B = "/home/gary/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell"
local, public, video = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/", sys.argv[3]
shots = sys.argv[5] if len(sys.argv) > 5 else "/tmp/"


def status(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=B, args=["--no-sandbox"])
    # ---------------- local
    pg = b.new_page(viewport={"width": 1300, "height": 1600}); errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(local); pg.wait_for_timeout(2500)
    print("LOCAL upload key visible:", pg.is_visible("#k-upload"))
    pg.click("#k-upload"); pg.wait_for_timeout(1500)
    print("LOCAL upload dialog open:", pg.evaluate("document.querySelector('#upui').open"), "| limit:", pg.inner_text("#up-limit"), "| jobs listed:", pg.locator("#joblist .job").count())
    pg.set_input_files("#up-file", video); pg.fill("#up-secs", "5"); pg.wait_for_timeout(2500)
    print("LOCAL estimate:", pg.inner_text("#up-est")[:300])
    before = {j["id"] for j in json.load(urllib.request.urlopen(local + "api/jobs"))["jobs"]}
    pg.click("#up-go")
    pg.wait_for_function("document.querySelector('#up-msg').textContent.length>0", timeout=120000)
    print("LOCAL upload result:", pg.inner_text("#up-msg")[:200], "| meter:", pg.inner_text("#up-xfer"))
    new = [j for j in json.load(urllib.request.urlopen(local + "api/jobs"))["jobs"] if j["id"] not in before]
    print("LOCAL new job:", [(j["id"], j["status"], j["options"]) for j in new])
    pg.wait_for_timeout(2500)
    if new:
        btn = pg.locator(f'#joblist button[data-cancel="{new[0]["id"]}"]')
        print("LOCAL cancel button for new job:", btn.count())
        if btn.count():
            btn.click(); pg.wait_for_timeout(3000)
        print("LOCAL job after UI cancel:", json.load(urllib.request.urlopen(local + f"api/jobs/{new[0]['id']}"))["status"])
    pg.screenshot(path=shots + "upload_ui_local.png", full_page=True)
    print("LOCAL page errors:", errs)
    # ---------------- public
    pq = b.new_page(viewport={"width": 1300, "height": 1200}); perrs = []; pq.on("pageerror", lambda e: perrs.append(str(e)))
    pq.goto(public); pq.wait_for_timeout(4000)
    print("PUBLIC upload key visible:", pq.is_visible("#k-upload"), "| upload dialog open:", pq.evaluate("document.querySelector('#upui').open"),
          "| CALIBRATE key visible:", pq.is_visible("#k-cal"))
    print("PUBLIC /api/jobs:", status(public + "api/jobs"), "| /mode.json:", json.load(urllib.request.urlopen(public + "mode.json")))
    print("PUBLIC clips:", [o.inner_text() for o in pq.locator("#clip option").all()])
    pq.screenshot(path=shots + "upload_ui_public.png", full_page=False)
    print("PUBLIC page errors:", perrs)
    b.close()
