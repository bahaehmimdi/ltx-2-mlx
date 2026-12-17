"""One command: 360 turnaround from a source video -> automatic view selection by face similarity -> reference sheet
-> IC-LoRA Ingredients clips -> automatic scoring, best one kept. Every step is skipped if its output exists."""
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path
import cv2
import numpy as np
from face_score import faces, frames, score_video

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True, help="source video: its first frame is the identity")
ap.add_argument("--description", required=True, help="text file: who she is, clothes, place")
ap.add_argument("--action", required=True, help="text file: what happens in the generated shot")
ap.add_argument("--work-dir", required=True)
ap.add_argument("--strengths", type=float, nargs="+", default=[1.3, 1.45, 1.6])
ap.add_argument("--accept", type=float, default=0.70, help="median face similarity that ends the search")
ap.add_argument("--frames", type=int, default=121)
a = ap.parse_args()
W = Path(a.work_dir).expanduser(); W.mkdir(parents=True, exist_ok=True)
desc = Path(a.description).expanduser().read_text().strip()
action = Path(a.action).expanduser().read_text().strip()


def log(*m):
    print("[auto]", *m, flush=True)


def swapouts():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(next(l for l in out.splitlines() if l.startswith("Swapouts")).split()[-1].strip("."))


def run(name, script, *args):
    """A generation in its own process, killed if it makes the machine swap (> 1 GB)."""
    base, t0 = swapouts(), time.time()
    with open(W / f"run_{name}.log", "w") as f:
        p = subprocess.Popen([sys.executable, "-u", str(ROOT / script), *map(str, args)], stdout=f, stderr=subprocess.STDOUT,
                             env={**__import__("os").environ, "LTX2_VAE_DECODE_BUDGET_GB": "0.15"})
        while p.poll() is None:
            time.sleep(5)
            if swapouts() - base > 65536:
                p.kill(); p.wait(); log(name, "STOPPED by swap guard"); return False
    log(name, f"exit {p.returncode}, {time.time() - t0:.0f}s, swap {swapouts() - base} pages")
    return p.returncode == 0


first = W / "frame0.png"
if not first.exists():
    cv2.imwrite(str(first), next(frames(a.video))[1])
im0 = cv2.imread(str(first))
f0 = faces(im0)
if not f0:
    raise SystemExit("no face in the first frame")
ref = f0[0].normed_embedding

# 1. turnaround
turn = W / "turn/seg_000.mp4"
if not turn.exists():
    (W / "turn").mkdir(exist_ok=True)
    shutil.copy(first, W / "turn/start.png")
    (W / "prompt_360.txt").write_text(
        f"{desc} She stands perfectly still in warm soft even light. 360 degree orbit shot: the camera circles smoothly all the "
        "way around her in one continuous turn, showing her front, three-quarter view, left profile, back, right profile, and "
        "returns to her front. Her face and clothing stay the same. Photorealistic, sharp detail, quiet ambient music.\n")
    if not run("turn", "generate_lastframe_ltx25.py", "--start", a.video, "--ref", a.video, "--segments", 1, "--frames", 145,
               "--height", 1024, "--width", 576, "--seed", 3168325110, "--prompt-file", W / "prompt_360.txt", "--work-dir", W / "turn"):
        raise SystemExit("turnaround failed")

# 2. view selection: yaw from the nose position between the eyes, identity from ArcFace
found, back = {}, None
for i, im in frames(turn, 3):
    f = faces(im)
    if not f:
        back = back if back is not None else im  # first frame where the face is gone
        continue
    k = f[0].kps
    yaw = float((k[2][0] - (k[0][0] + k[1][0]) / 2) / (np.linalg.norm(k[1] - k[0]) + 1e-6))
    sim = float(f[0].normed_embedding @ ref)
    view = "front" if abs(yaw) < 0.15 else ("three-quarter left view" if yaw < 0 else "three-quarter right view")
    if view != "front" and sim >= 0.45 and abs(yaw) <= 1.0 and sim > found.get(view, (0.0, None))[0]:
        found[view] = (sim, im)
report = {k: round(v[0], 2) for k, v in found.items()}
log("kept views", report, "| back view:", back is not None)

# 3. reference sheet (768x448, black): original face, original front, then the kept views
def put(sheet, img, x, y, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    b = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_LANCZOS4)
    sheet[y + (h - b.shape[0]) // 2:][:b.shape[0], x + (w - b.shape[1]) // 2:][:, :b.shape[1]] = b


x1, y1, x2, y2 = f0[0].bbox
fw, fh = x2 - x1, y2 - y1
face = im0[max(0, int(y1 - fh * 0.55)):int(y1 + fh * 1.25), max(0, int(x1 - fw * 0.3)):int(x1 + fw * 1.3)]
extra = [(k, v[1]) for k, v in found.items()] + ([("back view", back)] if back is not None else [])
sheet = np.zeros((448, 768, 3), np.uint8)
put(sheet, face, 8, 8, 260, 432)
put(sheet, im0, 276, 8, 236 if extra else 484, 432)
for n, (_, img) in enumerate(extra[:4]):
    put(sheet, img, 520 + (n % 2) * 124, 8 + (n // 2) * 220, 120, 212)
cv2.imwrite(str(W / "sheet.png"), sheet)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(W / "sheet.png"), "-frames:v", str(a.frames), "-r", "24",
                "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(W / "sheet.mp4")], check=True)
panels = ["on the left, a face close-up", "in the middle, a front view"] + (["on the right, " + ", ".join(k for k, _ in extra[:4])] if extra else [])
(W / "prompt.txt").write_text(f"Reference sheet: {desc} Panels: {'; '.join(panels)}, all of the same woman.\n"
                              f"Generated video: a single continuous full-screen cinematic shot. {action}\n")

# 4. generate and score
gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
results = []
for s in a.strengths:
    out = W / f"clip_s{int(round(s * 100))}.mp4"
    if not out.exists() and not run(out.stem, "generate_id_ltx25.py", "--prompt-file", W / "prompt.txt", "--sheet", W / "sheet.mp4",
                                    "--frames", a.frames, "--strength", s, "--out", out, "--width", 768, "--height", 448,
                                    "--seed", 3168325110):
        continue
    med, worst, seen = score_video(out, ref)
    copy = max(float(np.corrcoef(cv2.cvtColor(cv2.resize(im, (768, 448)), cv2.COLOR_BGR2GRAY).ravel(), gray)[0, 1])
               for _, im in frames(out, 12))
    ok = copy < 0.4 and seen > 0.8 and med >= a.accept
    results.append({"clip": out.name, "strength": s, "face_median": round(med, 2), "face_worst": round(worst, 2),
                    "face_seen": round(seen, 2), "sheet_copy": round(copy, 2), "accepted": ok})
    log(results[-1])
    (W / "report.json").write_text(json.dumps({"views": report, "results": results}, indent=1))
    if ok:
        break
real = [r for r in results if r["sheet_copy"] < 0.4]  # a copied sheet scores high on the face and means nothing
if not real:
    log("no usable clip: every one copies the sheet")
else:
    best = max(real, key=lambda r: r["face_median"])
    log("best", best["clip"], "face", best["face_median"], "ACCEPTED" if best["accepted"] else f"REJECTED (< {a.accept})")
