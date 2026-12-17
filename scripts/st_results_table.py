"""Markdown table from output/st_exp/results.jsonl (scripts/st_experiment.py) for docs/TRACKING-RESULTS.md.

    python scripts/st_results_table.py MATCH [NAME ...]      # no names: every experiment of that match, in run order (last run wins)
"""
import json
import sys

match, names = sys.argv[1], sys.argv[2:]
res = {}
with open("output/st_exp/results.jsonl") as fh:
    lines = fh.readlines()
for line in lines:
    r = json.loads(line)
    if r["match"] == match:
        res[r["name"]] = r
order = names or list(res)
print("| Experiment | MOTA | IDF1 | ID switches | tracks (GT 22) | det. recall / precision | ball anchored R / P (3 m) | ball all-frames R / P | frames with ball | s/frame (detect + rest) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n in order:
    r = res.get(n)
    if r is None:
        print(f"| {n} | (not run) |"); continue
    b, s = r["ball"], r["s_per_frame"]
    print(f"| {n} | {r['mota']:.3f} | {r['idf1']:.3f} | {r['id_switches']} | {r['tracks']} | {r['det_recall']:.3f} / {r['det_precision']:.3f} | "
          f"{b['measured_anchored']['recall']:.2f} / {b['measured_anchored']['precision']:.2f} (n={b['measured_anchored']['gt_frames']}) | "
          f"{b['all_all_gt']['recall']:.2f} / {b['all_all_gt']['precision']:.2f} | {b['frames_with_ball_pct']} % | {s['total']:.2f} ({s['detect']:.2f} + {s['pipeline']:.2f}) |")
