"""Face similarity (ArcFace buffalo_l, ONNX on CPU, scoring only): cosine of every face against the reference."""
import sys
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

_DIR = Path.home() / "models/insightface/models/buffalo_l"
_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)  # ArcFace 112x112 landmarks
_det = _rec = None


class Face:
    def __init__(self, bbox, kps, emb):
        self.bbox, self.kps, self.normed_embedding = bbox, kps, emb


def faces(img, thresh=0.5):
    """SCRFD detection + ArcFace embedding, largest face first."""
    global _det, _rec
    if _det is None:
        _det = ort.InferenceSession(str(_DIR / "det_10g.onnx"), providers=["CPUExecutionProvider"])
        _rec = ort.InferenceSession(str(_DIR / "w600k_r50.onnx"), providers=["CPUExecutionProvider"])
    pad = img.shape[0] // 4  # close-ups: the detector needs some margin around the head
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    scale = 640 / max(big.shape[:2])
    small = cv2.resize(big, (int(big.shape[1] * scale), int(big.shape[0] * scale)))
    canvas = np.zeros((640, 640, 3), np.uint8)
    canvas[: small.shape[0], : small.shape[1]] = small
    out = _det.run(None, {_det.get_inputs()[0].name: cv2.dnn.blobFromImage(canvas, 1 / 128, (640, 640), (127.5,) * 3, swapRB=True)})
    boxes, scores, points = [], [], []
    for i, stride in enumerate((8, 16, 32)):
        sc, bb, kp = out[i].reshape(-1), out[i + 3].reshape(-1, 4) * stride, out[i + 6].reshape(-1, 10) * stride
        n = 640 // stride
        ys, xs = np.mgrid[:n, :n]
        centers = np.repeat(np.stack([xs, ys], -1).reshape(-1, 2) * stride, 2, axis=0).astype(np.float32)
        keep = sc >= thresh
        c = centers[keep]
        boxes.extend(np.concatenate([c - bb[keep, :2], c + bb[keep, 2:]], 1))
        points.extend(kp[keep].reshape(-1, 5, 2) + c[:, None])
        scores.extend(sc[keep])
    if not boxes:
        return []
    xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes]
    result = []
    for i in np.array(cv2.dnn.NMSBoxes(xywh, [float(v) for v in scores], thresh, 0.4)).reshape(-1):
        kps = points[i] / scale
        matrix, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), _TEMPLATE, method=cv2.LMEDS)
        crop = cv2.warpAffine(big, matrix, (112, 112))
        emb = _rec.run(None, {_rec.get_inputs()[0].name: cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)})[0][0]
        result.append(Face(boxes[i] / scale - pad, kps - pad, emb / np.linalg.norm(emb)))
    return sorted(result, key=lambda f: -(f.bbox[2] - f.bbox[0]))


def reference(path):
    f = faces(cv2.imread(str(path)))
    if not f:
        raise SystemExit(f"no face in {path}")
    return f[0].normed_embedding


def frames(video, step=1):
    cap, i = cv2.VideoCapture(str(video)), 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i, im
        i += 1


def score_video(video, ref, step=6):
    """(median, worst, share of sampled frames with a face) of the largest face's similarity."""
    sims, total = [], 0
    for _, im in frames(video, step):
        total += 1
        f = faces(im)
        if f:
            sims.append(float(f[0].normed_embedding @ ref))
    if not sims:
        return 0.0, 0.0, 0.0
    return float(np.median(sims)), float(min(sims)), len(sims) / total


if __name__ == "__main__":
    r = reference(sys.argv[1])
    for v in sys.argv[2:]:
        med, worst, seen = score_video(v, r)
        print(f"{Path(v).name:32s} median {med:.2f}  worst {worst:.2f}  face in {seen:.0%}")
