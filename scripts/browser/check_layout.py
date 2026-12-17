"""Headless checks of the simplified viewer (Playwright + the cached Chromium).

    python scripts/browser/check_layout.py [LOCAL_URL] [PUBLIC_URL] [REAL_RUN] [SCREENSHOT_DIR]

1. Layout stability: bounding boxes of the video, the plot and the info panel are identical before selecting a track, while it is
   selected and after clearing (desktop 2D, desktop 3D, phone with touch), on the synthetic clip and on a real clip.
2. No table, no custom transport controls; the video uses native controls.
3. The plot follows the native video clock: seeking and playing change the plot; pausing stops it.
4. Public viewer: no upload or calibrate UI, /api is 404.
Exit code 1 if any check fails.
"""
import hashlib
import json
import sys
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright

B = "/home/gary/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell"
local = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8766/").rstrip("/") + "/"
public = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8765/").rstrip("/") + "/"
real = sys.argv[3] if len(sys.argv) > 3 else "upload_20261217_152218_250556"
shots = (sys.argv[4] if len(sys.argv) > 4 else "output/screenshots").rstrip("/") + "/"
FAIL = []
BOXES = ["#vid", "#plot", ".plotbox", "#info", ".cam", ".plotcrt"]


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAIL.append(name)


def boxes(pg):
    """Page-relative boxes (Playwright's are viewport-relative, so a scroll would look like a layout shift)."""
    sx, sy = pg.evaluate("[scrollX, scrollY]")
    out = {}
    for s in BOXES:
        if pg.locator(s).count() and pg.locator(s).is_visible():
            b = pg.locator(s).bounding_box()
            out[s] = {**b, "x": b["x"] + sx, "y": b["y"] + sy}
    return out


def same(a, b):
    return a.keys() == b.keys() and all(all(abs(a[k][f] - b[k][f]) < 0.5 for f in ("x", "y", "width", "height")) for k in a)


def plot_hash(pg):
    return hashlib.md5(pg.evaluate("document.querySelector('#plot').toDataURL()").encode()).hexdigest()


def status(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def stability(pg, label, tap=False, view3d=False):
    pg.wait_for_timeout(2500)
    if view3d:
        pg.click("[data-view='3d']"); pg.wait_for_timeout(2500)
    b0 = boxes(pg)
    pid = pg.evaluate("(()=>{const o=window.WALL.sample(window.WALL.time()).find(o=>o[1]===0||o[1]===1);return o?o[0]:null})()")
    pos = pg.evaluate(f"window.WALL.project3d?window.WALL.project3d({pid}):null") if view3d else pg.evaluate(f"window.WALL.plotPos({pid})")
    if pos is None:
        check(f"{label}: a player to click", False); return
    (pg.touchscreen.tap if tap else pg.mouse.click)(pos[0], pos[1]); pg.wait_for_timeout(500)
    got = pg.evaluate("window.WALL.sel&&window.WALL.sel.id")
    check(f"{label}: click selects the track", got == pid, f"selected {got}, expected {pid}, panel '{pg.inner_text('#info-title')}'")
    b1 = boxes(pg)
    pg.screenshot(path=shots + f"layout_{label}_selected.png")
    pg.click("#info-close"); pg.wait_for_timeout(400)
    b2 = boxes(pg)
    check(f"{label}: video/plot/info boxes identical before, during and after selection", same(b0, b1) and same(b1, b2),
          "" if same(b0, b1) and same(b1, b2) else json.dumps({"before": b0, "selected": b1, "after": b2}))


with sync_playwright() as p:
    br = p.chromium.launch(executable_path=B, args=["--no-sandbox", "--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader"])
    pg = br.new_page(viewport={"width": 1400, "height": 1000}); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    # ---- structure
    pg.goto(local + "#run=synthetic&ft=8"); pg.wait_for_timeout(2500)
    check("no table on the page", pg.locator("table").count() == 0 and pg.locator("#table").count() == 0)
    check("no custom transport controls", all(pg.locator(s).count() == 0 for s in ("#k-play", "#scrub", "#k-speed", "#k-back", "#k-fwd", ".deck", ".seg-row")))
    check("video has native controls", pg.evaluate("document.querySelector('#vid').controls") is True)
    check("clip select keeps every run incl. synthetic", "synthetic" in pg.evaluate("[...document.querySelectorAll('#clip option')].map(o=>o.value)"))
    pg.screenshot(path=shots + "layout_desktop_empty.png")
    # ---- stability
    stability(pg, "desktop_2d_synthetic")
    pg.goto(local + "#run=synthetic&ft=8&view=2d"); pg.reload()
    stability(pg, "desktop_3d_synthetic", view3d=True)
    pg.goto(local + f"#run={real}&ft=20&view=2d"); pg.reload()
    stability(pg, "desktop_2d_real")
    ctx = br.new_context(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    m = ctx.new_page(); m.on("pageerror", lambda e: errs.append(str(e)))
    m.goto(local + "#run=synthetic&ft=8")
    stability(m, "phone_2d_synthetic", tap=True)
    check("phone: no horizontal page scroll", m.evaluate("document.documentElement.scrollWidth<=innerWidth+1"))
    # ---- the plot follows the native video clock
    pg.goto(local + "#run=synthetic&view=2d"); pg.reload(); pg.wait_for_timeout(2500)
    pg.evaluate("(()=>{const v=document.querySelector('#vid');v.currentTime=2})()"); pg.wait_for_timeout(800)
    t2, h2 = pg.evaluate("window.WALL.time()"), plot_hash(pg)
    pg.evaluate("(()=>{const v=document.querySelector('#vid');v.currentTime=9})()"); pg.wait_for_timeout(800)
    t9, h9 = pg.evaluate("window.WALL.time()"), plot_hash(pg)
    check("seek moves the plot clock and redraws the plot", abs(t2 - 2) < 0.1 and abs(t9 - 9) < 0.1 and h2 != h9, f"t {t2:.2f} -> {t9:.2f}")
    pg.evaluate("document.querySelector('#vid').play()"); pg.wait_for_timeout(1500)
    tp, hp_ = pg.evaluate("window.WALL.time()"), plot_hash(pg)
    check("playing advances the plot", tp > t9 + 0.5 and hp_ != h9, f"t {t9:.2f} -> {tp:.2f}")
    pg.evaluate("document.querySelector('#vid').pause()"); pg.wait_for_timeout(400)
    ha = plot_hash(pg); pg.wait_for_timeout(800)
    check("pausing freezes the plot", plot_hash(pg) == ha)
    check("local page: no JS errors", not errs, "; ".join(errs))
    # ---- public viewer
    q = br.new_page(viewport={"width": 1400, "height": 1000}); perrs = []; q.on("pageerror", lambda e: perrs.append(str(e)))
    q.goto(public); q.wait_for_timeout(3500)
    check("public: no upload button", not q.is_visible("#k-upload"))
    check("public: no calibrate button", not q.is_visible("#k-cal"))
    check("public: no dialog open", not q.evaluate("[...document.querySelectorAll('dialog')].some(d=>d.open)"))
    check("public: /api/jobs and /api/runs/real/shots are 404", status(public + "api/jobs") == 404 and status(public + "api/runs/real/shots") == 404)
    check("public: mode.json says no uploads", json.load(urllib.request.urlopen(public + "mode.json")).get("uploads") is False)
    check("public: no table, native controls", q.locator("table").count() == 0 and q.evaluate("document.querySelector('#vid').controls") is True)
    q.screenshot(path=shots + "layout_public.png")
    check("public page: no JS errors", not perrs, "; ".join(perrs))
    br.close()
print("RESULT:", "ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
