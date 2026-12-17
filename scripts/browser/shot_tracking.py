"""Visual spot check of track IDs through a crowd and of the ball path: same moments of two runs side by side (local viewer).

    python scripts/browser/shot_tracking.py NEW_RUN OLD_RUN T1,T2,... [CENTRE_X,CENTRE_Y,RADIUS_M]

Writes output/screenshots/track_<new|old>_t<T>.png (video + plot, ball selected so its recent path is drawn) and a comparison grid
output/screenshots/track_compare.png. Also prints, for both runs, how many distinct track ids were inside the given circle (pitch metres)
during the window: fewer ids for the same people = more stable identities. Headless Chromium; not a human review.
"""
import json
import sys
import urllib.request

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

B = "/home/gary/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell"
base = "http://127.0.0.1:8766/"
new, old, ts = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3].split(",")]
S = "output/screenshots/"
PREFIX = "track" if new.startswith("soccertrack") else "kaggle"


def ids_in_circle(run, t0, t1, c):
    w = json.load(urllib.request.urlopen(base + run + "/wall.json"))
    ids, people = set(), []
    for i in range(int(t0 * w["fps"]), min(w["n"], int(t1 * w["fps"]) + 1)):
        n = 0
        for o in w["frames"][i]:
            if o[1] != -9 and np.hypot(o[2] - c[0], o[3] - c[1]) <= c[2]:
                ids.add(o[0]); n += 1
        people.append(n)
    return len(ids), float(np.median(people)) if people else 0.0


with sync_playwright() as p:
    br = p.chromium.launch(executable_path=B, args=["--no-sandbox"])
    pg = br.new_page(viewport={"width": 1500, "height": 900})
    for tag, run in (("new", new), ("old", old)):
        for t in ts:
            pg.goto(base + f"#run={run}&t={t}&ft={t}&sel=-1"); pg.reload(); pg.wait_for_timeout(3500)
            pg.locator(".wall").screenshot(path=S + f"{PREFIX}_{tag}_t{int(t)}.png")
    br.close()
rows = []
for tag in ("new", "old"):
    ims = [cv2.imread(S + f"{PREFIX}_{tag}_t{int(t)}.png") for t in ts]
    h = min(i.shape[0] for i in ims); ims = [cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in ims]
    row = np.vstack([cv2.copyMakeBorder(i, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for i in ims])
    for k, t in enumerate(ts):
        cv2.putText(row, f"{tag.upper()}  t = {t:.0f} s", (10, 24 + k * (h + 34)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 242, 95), 2)
    rows.append(row)
w = min(r.shape[1] for r in rows); rows = [cv2.resize(r, (w, int(r.shape[0] * w / r.shape[1]))) for r in rows]
hm = max(r.shape[0] for r in rows); rows = [cv2.copyMakeBorder(r, 0, hm - r.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for r in rows]
cv2.imwrite(S + f"{PREFIX}_compare.png", np.hstack(rows))
if len(sys.argv) > 4:
    c = [float(v) for v in sys.argv[4].split(",")]
    for tag, run in (("new", new), ("old", old)):
        n, m = ids_in_circle(run, ts[0], ts[-1], c)
        print(f"{tag} ({run}): {n} distinct track ids inside {c[2]} m of ({c[0]}, {c[1]}) between {ts[0]} and {ts[-1]} s (median {m:.0f} people there per frame)")
print("wrote", S + f"{PREFIX}_compare.png")
