"""Build the viewer run for the SoccerTrack v2 clip, with ground truth attached (GT toggle in the plot)."""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np
from footballvision.soccertrack import centre_to_topleft
from footballvision.viewer import build_viewer

match = sys.argv[1] if len(sys.argv) > 1 else "118575"
out = Path(f"output/soccertrack_{match}")
new = out / "eval.json"  # written by scripts/run_soccertrack.py (footballvision.st_eval)
if new.exists():
    ev = json.load(open(new)); g0, stride = ev["gsr_offset"], 5; b = ev["ball"]["measured_anchored"]
    notes = (f"Fixed 4096x1080 stitched panorama, 4-minute excerpt of match {match} (1st half), processed with {ev.get('config', '?')}. Our output vs human "
             f"ground truth: player recall {ev['det_recall']:.0%} / precision {ev['det_precision']:.0%} at IoU 0.5, MOTA {ev['mota']:.2f}, IDF1 {ev['idf1']:.2f}, "
             f"{ev['id_switches']} ID switches; ball within 3 m of the (reconstructed) ground truth in {b['recall']:.0%} of event frames. "
             "Use the GT button on the plot to overlay ground truth (x). Details: docs/TRACKING-RESULTS.md.")
else:
    ev = json.load(open("output/soccertrack_eval.json")) if Path("output/soccertrack_eval.json").exists() else {}
    g0, stride = ev.get("gsr_frame_offset", 5994), 5
    det, mt, pe = ev.get("detection_iou50", {}), ev.get("mot", {}), ev.get("pitch_position_error_m", {})
    notes = (f"Fixed 4096x1080 stitched panorama, 4-minute excerpt of match {match} (1st half). Our output vs human ground truth: "
             f"player recall {det.get('recall', 0):.0%} / precision {det.get('precision', 0):.0%} at IoU 0.5, IDF1 {mt.get('idf1', 0):.2f}, "
             f"{mt.get('num_switches', '?')} ID switches, median pitch error {pe.get('median', '?')} m. Use the GT button on the plot to overlay ground truth (x).")
attr = ("Dataset: SoccerTrack v2, Scott, Uchida, Kuroda, Kim, Fujii (2025), arXiv:2508.01802, licensed CC BY 4.0 "
        "(https://creativecommons.org/licenses/by/4.0/). Source: https://huggingface.co/datasets/atomscott/soccertrack-v2. "
        "Video excerpt, detections, tracks and overlay shown here are derived from that dataset; ground-truth crosses are the dataset's annotations. Changes: re-encoded, annotated.")
build_viewer(out, title="SoccerTrack v2 panorama (CC BY 4.0, with ground truth)", attribution=attr, notes=notes)
w = json.load(open(out / "viewer" / "wall.json"))
z = np.load(f"data/soccertrack/gsr_{match}_1st.npz"); a = {k: z[k] for k in z.files}
order = np.argsort(a["frame"], kind="stable"); a = {k: v[order] for k, v in a.items()}
starts = np.searchsorted(a["frame"], np.arange(1, int(a["frame"].max()) + 2))
ball = np.load(f"data/soccertrack/ball/{match}_1st_ball.npz", allow_pickle=True); bidx = {int(f): i for i, f in enumerate(ball["frame"])}
gt = []
for i in range(w["n"]):
    g = g0 + i * stride; sl = slice(starts[g - 1], starts[g]); p = centre_to_topleft(a["pitch"][sl]); fr = []
    for k in range(sl.stop - sl.start):
        role, team = int(a["role"][sl][k]), int(a["team"][sl][k])
        fr.append([int(a["track"][sl][k]), -2 if role >= 2 or team < 0 else team, round(float(p[k, 0]), 2), round(float(p[k, 1]), 2)])
    bi = bidx.get(g)
    if bi is not None and not np.isnan(ball["x"][bi]):
        bp = centre_to_topleft(np.array([[ball["x"][bi], ball["y"][bi]]]))[0]; fr.append([-1, -9, round(float(bp[0]), 2), round(float(bp[1]), 2)])
    gt.append(fr)
w["gt"] = gt; w["synthetic"] = False
json.dump(w, open(out / "viewer" / "wall.json", "w"), separators=(",", ":"))
print("viewer built with GT:", len(gt), "frames")
