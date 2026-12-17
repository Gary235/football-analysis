"""Flicker metrics from tracks.csv: ID churn, gaps (box blinks), jitter, class/team flips, ball dropouts."""
import csv, sys, collections, statistics as st, math, json

def metrics(path):
    rows = list(csv.DictReader(open(path)))
    pl = [r for r in rows if r["cls"] == "player"]
    frames = sorted({int(r["frame"]) for r in rows})
    step = min(b - a for a, b in zip(frames, frames[1:])) if len(frames) > 1 else 1
    by = collections.defaultdict(list)
    for r in pl:
        by[r["track_id"]].append(r)
    acc = []
    gaps = jit = size_j = flips = 0
    n_gap_tracks = 0; tr_len = []; jits = []; szj = []
    for t, rs in by.items():
        rs.sort(key=lambda r: int(r["frame"])); tr_len.append(len(rs))
        g = 0
        for a, b in zip(rs, rs[1:]):
            d = (int(b["frame"]) - int(a["frame"])) // step
            if d > 1: g += 1
            else:
                cx = lambda r: ((float(r["x1"]) + float(r["x2"])) / 2, float(r["y2"]))
                (xa, ya), (xb, yb) = cx(a), cx(b)
                h = max(float(a["y2"]) - float(a["y1"]), 1)
                jits.append(math.hypot(xb - xa, yb - ya) / h)  # foot motion per frame in body heights
                szj.append(abs((float(b["y2"]) - float(b["y1"])) - h) / h)
        for a, b, c in zip(rs, rs[1:], rs[2:]):
            if int(c["frame"]) - int(a["frame"]) == 2 * step and int(b["frame"]) - int(a["frame"]) == step:
                h = max(float(b["y2"]) - float(b["y1"]), 1)
                acc.append(math.hypot(float(a["x_px"]) - 2 * float(b["x_px"]) + float(c["x_px"]),
                                      float(a["y_px"]) - 2 * float(b["y_px"]) + float(c["y_px"])) / h)
        gaps += g; n_gap_tracks += g > 0
        flips += sum(1 for a, b in zip(rs, rs[1:]) if a["team"] != b["team"])
    ball = sorted(int(r["frame"]) for r in rows if r["cls"] == "ball" and r["interp"] == "0")
    allb = sorted({int(r["frame"]) for r in rows if r["cls"] == "ball"})
    on = set(allb); runs = sum(1 for f in frames if f in on and (f - step) not in on)
    per_frame = collections.Counter(int(r["frame"]) for r in pl)
    cnt = [per_frame.get(f, 0) for f in frames]
    return dict(frames=len(frames), tracks=len(by), median_track_len=st.median(tr_len),
                short_tracks_le5=sum(1 for l in tr_len if l <= 5), gaps=gaps, tracks_with_gaps=n_gap_tracks,
                team_flips=flips, foot_step_med_bodyheights=round(st.median(jits), 3),
                foot_step_p90_bodyheights=round(sorted(jits)[int(.9 * len(jits))], 3),
                foot_jitter_2nd_diff_med=round(st.median(acc), 3), foot_jitter_2nd_diff_p90=round(sorted(acc)[int(.9 * len(acc))], 3),
                box_height_change_med=round(st.median(szj), 3), box_height_change_p90=round(sorted(szj)[int(.9 * len(szj))], 3),
                count_frame_to_frame_abs_change=round(st.mean(abs(a - b) for a, b in zip(cnt, cnt[1:])), 2),
                ball_frames=len(allb), ball_appearances=runs, ball_cov=round(len(allb) / len(frames), 3))

if __name__ == "__main__":
    print(json.dumps(metrics(sys.argv[1]), indent=1))
