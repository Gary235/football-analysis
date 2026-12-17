"""PnLCalib keypoint/line inference worker (RUNS IN ITS OWN PROCESS; keep it out of our library code).

PnLCalib code is GPL-2.0-or-later (weights CC BY 4.0). We do not vendor it: clone it into third_party/PnLCalib (gitignored),
download the weights into weights/pnlcalib/, and talk to this worker through JSON lines. Everything downstream (geometry,
confidence gate, tracking, viewer) is our own code and only sees the JSON.

    python scripts/pnlcalib_worker.py VIDEO --frames 0,25,50 [--every N --start S --end E] [--device cpu] > out.jsonl
"""
import argparse, json, signal, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PNL = ROOT / "third_party" / "PnLCalib"
sys.path.insert(0, str(PNL))
import cv2, numpy as np, torch, yaml
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from model.cls_hrnet import get_cls_net
from model.cls_hrnet_l import get_cls_net as get_cls_net_l
from utils.utils_calib import FramebyFrameCalib
from utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool, get_keypoints_from_heatmap_batch_maxpool_l,
                                 complete_keypoints, coords_to_dict)

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--frames"); ap.add_argument("--every", type=int); ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int); ap.add_argument("--device", default="cpu"); ap.add_argument("--kp_threshold", type=float, default=0.3434)
ap.add_argument("--line_threshold", type=float, default=0.7867); ap.add_argument("--refine", action="store_true")
ap.add_argument("--crop", help="x0,y0,x1,y1 region of the frame to calibrate (e.g. a panorama part)")
a = ap.parse_args()

cfg = yaml.safe_load(open(PNL / "config/hrnetv2_w48.yaml")); cfg_l = yaml.safe_load(open(PNL / "config/hrnetv2_w48_l.yaml"))
wdir = ROOT / "weights" / "pnlcalib"
m_kp = get_cls_net(cfg); m_kp.load_state_dict(torch.load(wdir / "SV_kp", map_location=a.device)); m_kp.to(a.device).eval()
m_ln = get_cls_net_l(cfg_l); m_ln.load_state_dict(torch.load(wdir / "SV_lines", map_location=a.device)); m_ln.to(a.device).eval()
resize = T.Resize((540, 960))
cap = cv2.VideoCapture(a.video)
W, H = int(cap.get(3)), int(cap.get(4)); n = int(cap.get(7))
crop = [int(v) for v in a.crop.split(",")] if a.crop else None
cw, ch = (crop[2] - crop[0], crop[3] - crop[1]) if crop else (W, H)
cam = FramebyFrameCalib(iwidth=cw, iheight=ch, denormalize=True)
if a.frames: idxs = [int(v) for v in a.frames.split(",")]
else: idxs = list(range(a.start, a.end or n, a.every or 1))
class Timeout(Exception):
    pass
def _alarm(*_):
    raise Timeout()
signal.signal(signal.SIGALRM, _alarm)
for fi in idxs:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, frame = cap.read()
    if not ok: continue
    if crop: frame = frame[crop[1]:crop[3], crop[0]:crop[2]]
    t0 = time.perf_counter()
    x = TF.to_tensor(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))).float().unsqueeze(0)
    x = x if x.shape[-1] == 960 else resize(x)
    x = x.to(a.device); _, _, h, w = x.shape
    with torch.no_grad():
        hm = m_kp(x); hl = m_ln(x)
    t1 = time.perf_counter()
    kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(hm[:, :-1]), threshold=a.kp_threshold)
    ln = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(hl[:, :-1]), threshold=a.line_threshold)
    kp, ln = complete_keypoints(kp[0], ln[0], w=w, h=h, normalize=True)
    signal.alarm(25)  # a few degenerate frames made the solver run for minutes; give up on them instead
    try:
        cam.update(kp, ln)
        res = cam.heuristic_voting_ground(refine_lines=a.refine)
    except Timeout:
        res = None
        print(json.dumps(dict(frame=fi, ok=False, reason="solver timeout (25 s)")), flush=True); continue
    except Exception as e:  # noqa: BLE001
        print(json.dumps(dict(frame=fi, ok=False, reason=f"{type(e).__name__}: {e}"[:200])), flush=True); continue
    finally:
        signal.alarm(0)
    t2 = time.perf_counter()
    rec = dict(frame=fi, n_keypoints=len(kp), n_lines=len(ln), net_s=round(t1 - t0, 3), solve_s=round(t2 - t1, 3), ok=res is not None)
    if res is not None:
        Hm = np.asarray(res["homography"], float)  # image px (of the crop) -> pitch metres, centre origin
        rec.update(H_img2pitch_centre=Hm.tolist(), rep_err=float(res["rep_err"]), ransac=res["use_ransac"])
    if crop: rec["crop"] = crop
    print(json.dumps(rec), flush=True)
