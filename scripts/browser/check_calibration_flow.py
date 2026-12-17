"""End-to-end headless check of the guided click calibration on a REAL clip (local viewer).

    python scripts/browser/check_calibration_flow.py [LOCAL_URL] [SOURCE_RUN] [SCREENSHOT_DIR]

Builds a scratch copy of SOURCE_RUN (default: the uploaded Kaggle clip 122, first 30 s) reset to its AUTOMATIC calibration only
(output/_flowtest_122), then in the browser: opens CALIBRATE on the handshake close-up and marks it NOT CALIBRATABLE, jumps to the next
uncalibrated stretch (STRETCH >), clicks 10 frame/pitch-diagram pairs (known correspondences: read by eye on frame 501 and verified,
see PLAN.md), checks that the fitted lines are drawn after the 4th pair and the quality reads GOOD, drags a point off and back,
UNDO, the magnifier, APPLY, and that the clip/stretch coverage went up. The scratch run is deleted at the end.
Simulated clicks are not a human using the page.
"""
import json
import shutil
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from footballvision.reproject import project_run
from footballvision.viewer import build_viewer

B = "/home/gary/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell"
base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8766/").rstrip("/") + "/"
src = Path("output") / (sys.argv[2] if len(sys.argv) > 2 else "upload_20261217_152218_250556")
shots = (sys.argv[3] if len(sys.argv) > 3 else "output/screenshots").rstrip("/") + "/"
RUN = "_flowtest_122"
# frame 501 of clip 122 (first 30 s): image pixel -> landmark, read on a zoomed grid and checked by the reprojected lines
PAIRS = [("corner_tr", 167, 164), ("pa_r_bl", 789, 604), ("ga_r_br", 1123, 387), ("arc_r_b", 389, 467), ("ga_r_bl", 912, 415),
         ("post_r_t", 765, 300), ("ga_r_tr", 631, 268), ("pen_spot_r", 443, 374), ("ga_r_tl", 450, 292), ("post_r_b", 960, 347)]
CLUSTERED = [("post_r_t", 765, 300), ("post_r_b", 960, 347), ("ga_r_br", 1123, 387), ("ga_r_tr", 631, 268)]  # all on the goal line
FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAIL.append(name)


def get(p):
    return json.load(urllib.request.urlopen(base + p))


# ---- scratch run = the source run with only its automatic calibration
out = Path("output") / RUN
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(src, out)
for f in ("viewer/calibration_manual.json", "viewer/calibration_skips.json", "calibration_final.json", "calibration_manual_applied.json"):
    (out / f).unlink(missing_ok=True)
meta = json.loads((out / "tracks.json").read_text())["meta"]
project_run(out, out / "calibration.json", meta["pitch_length_m"], meta["pitch_width_m"])
w = json.loads((src / "viewer" / "wall.json").read_text())
build_viewer(out, title="FLOW TEST (copy of " + w["title"] + ")", notes="scratch copy for scripts/browser/check_calibration_flow.py", reencode_overlay=False)
st0 = get(f"api/runs/{RUN}/shots")
print("scratch run:", RUN, "calibrated", st0["calibrated_fraction"], "open stretches", [(s["from_s"], s["to_s"]) for s in st0["stretches"] if s["open"]])

try:
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=B, args=["--no-sandbox"])
        pg = br.new_page(viewport={"width": 1500, "height": 1050}); errs = []
        pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
        pg.goto(base + f"#run={RUN}&t=6"); pg.wait_for_timeout(3500)
        n0 = int(pg.inner_text("#cal-badge") or 0)
        check("CALIBRATE key shows the number of open stretches", pg.is_visible("#k-cal") and n0 == st0["open_stretches"], f"badge {n0}")
        pg.click("#k-cal"); pg.wait_for_timeout(2500)
        check("calibrate opens on the current frame and names its stretch", "UNCALIBRATED stretch 3.1-9.0" in pg.inner_text("#cal-stretch"), pg.inner_text("#cal-stretch")[:140])
        pg.screenshot(path=shots + "calflow_1_closeup.png")
        pg.click("#cal-skip"); pg.wait_for_timeout(1500)
        check("NOT CALIBRATABLE removes the stretch from the queue", int(pg.inner_text("#cal-badge") or 0) == n0 - 1 and "no longer offered" in pg.inner_text("#cal-msg"),
              pg.inner_text("#cal-msg")[:100])
        pg.click("#cal-next"); pg.wait_for_timeout(3000)
        frame = pg.evaluate("document.querySelector('#cal-stretch').textContent.match(/Frame (\\d+)/)[1]")
        check("STRETCH > jumps to the next uncalibrated stretch, frame 501", frame == "501", pg.inner_text("#cal-stretch")[:120])
        D = pg.evaluate("({w:WALL.data.w,h:WALL.data.h})")

        def frame_xy(x, y):
            r = pg.locator("#calcanvas").bounding_box()
            return r["x"] + x * r["width"] / D["w"], r["y"] + y * r["height"] / D["h"]

        def pitch_xy(name):
            lm = pg.evaluate(f"(async()=>(await (await fetch('landmarks.json')).json())['{name}'])()")
            r = pg.locator("#calpitch").bounding_box()
            cw, ch = pg.evaluate("[document.querySelector('#calpitch').width,document.querySelector('#calpitch').height]")
            s = min(cw / 113, ch / 76)
            return r["x"] + (lm[0] + 4) * s * r["width"] / cw, r["y"] + (lm[1] + 4) * s * r["height"] / ch

        def amber():  # pixels of the drawn pitch lines on the frame canvas
            return pg.evaluate("""(()=>{const c=document.querySelector('#calcanvas'),d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let n=0;
              for(let i=0;i<d.length;i+=4)if(d[i]>240&&d[i+1]>160&&d[i+1]<200&&d[i+2]<70)n++;return n})()""")

        hints = pg.evaluate("(()=>{const c=document.querySelector('#calpitch'),d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let n=0;for(let i=0;i<d.length;i+=4)if(d[i]>240&&d[i+1]>160&&d[i+1]<200&&d[i+2]<70)n++;return n})()")
        check("suggested visible landmarks are highlighted on the pitch diagram", hints > 100, f"{hints} amber px")
        for name, x, y in CLUSTERED:  # 4 points on one line: the server refuses, the UI says why
            pg.mouse.click(*frame_xy(x, y)); pg.mouse.click(*pitch_xy(name)); pg.wait_for_timeout(300)
        pg.wait_for_timeout(800)
        check("4 collinear points: no fit, plain explanation", "Cannot fit yet" in pg.inner_text("#cal-quality") and pg.is_disabled("#cal-apply"),
              pg.inner_text("#cal-quality")[:120])
        pg.click("#cal-clear"); pg.wait_for_timeout(300)
        errs.clear()  # the refused solve above logs its 400 response
        base_amber = amber()
        for i, (name, x, y) in enumerate(PAIRS):
            if i % 2:  # both orders work: pitch first, then frame
                pg.mouse.click(*pitch_xy(name)); pg.mouse.click(*frame_xy(x, y))
            else:
                pg.mouse.click(*frame_xy(x, y)); pg.mouse.click(*pitch_xy(name))
            pg.wait_for_timeout(500)
            if i == 3:
                check("after 4 pairs the fitted pitch lines are drawn at once", amber() > base_amber + 500, f"amber px {base_amber} -> {amber()}")
                check("4 points are reported as UNCHECKED, not GOOD", pg.inner_text("#cal-quality b") == "UNCHECKED")
        pg.wait_for_timeout(800)
        q = pg.inner_text("#cal-quality")
        check("10 pairs: quality GOOD with metres", q.startswith("GOOD") and " m" in q, q[:140])
        pg.screenshot(path=shots + "calflow_2_solved.png")
        # drag the ga_r_bl point 40 px away -> worse; back -> GOOD
        a = frame_xy(912, 415); b = frame_xy(912 + 40, 415 + 30)
        pg.mouse.move(*a); pg.mouse.down(); pg.mouse.move(*b, steps=6); pg.mouse.up(); pg.wait_for_timeout(900)
        q_bad = pg.inner_text("#cal-quality b")
        check("dragging a point off its landmark lowers the quality", q_bad in ("OK", "POOR"), q_bad)
        check("the magnifier shows while pointing at the frame", pg.is_visible("#loupe"))
        pg.screenshot(path=shots + "calflow_3_dragged.png")
        pg.mouse.move(*b); pg.mouse.down(); pg.mouse.move(*a, steps=6); pg.mouse.up(); pg.wait_for_timeout(900)
        check("dragging it back restores GOOD", pg.inner_text("#cal-quality b") == "GOOD")
        pg.click("#cal-undo"); pg.wait_for_timeout(700)
        n_after_undo = pg.evaluate("(document.querySelector('#cal-quality span').textContent.match(/over (\\d+) points/)||[])[1]")
        check("UNDO removes the last pair", n_after_undo == "9", f"{n_after_undo} points")
        name, x, y = PAIRS[-1]
        pg.mouse.click(*frame_xy(x, y)); pg.mouse.click(*pitch_xy(name)); pg.wait_for_timeout(900)
        pg.click("#cal-apply")
        pg.wait_for_function("document.querySelector('#cal-msg').textContent.startsWith('APPLIED')||document.querySelector('#cal-msg').textContent.startsWith('Apply failed')", timeout=180000)
        msg = pg.inner_text("#cal-msg")
        import re
        m = re.search(r"Clip calibrated: (\d+) % -> (\d+) %\. Stretch [\d.]+-[\d.]+ s: (\d+) % -> (\d+) %", msg)
        check("APPLY re-projects and reports the coverage change", bool(m) and int(m.group(2)) > int(m.group(1)) and int(m.group(4)) > int(m.group(3)), msg[:200])
        pg.screenshot(path=shots + "calflow_4_applied.png")
        pg.click("#cal-close"); pg.wait_for_timeout(1500)
        check("main view lamp shows the new coverage", pg.inner_text("#lamp-cal").startswith("CALIBRATED"), pg.inner_text("#lamp-cal"))
        pg.screenshot(path=shots + "calflow_5_main.png")
        check("no JS errors", not errs, "; ".join(errs))
        br.close()
finally:
    shutil.rmtree(out, ignore_errors=True)  # the scratch run only (created above)
print("RESULT:", "ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
