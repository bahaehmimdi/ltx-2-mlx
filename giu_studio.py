"""LTX Studio GUI: unified pywebview panel for all LTX-2.3 pipelines.

Modes: T2V, I2V, V2V/Retake, Extend, IC-LoRA, LipDub.
All use cached Gemma embeds (no live encoding).
"""
from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import sys
import threading
import time
import struct
import socket
import pickle
from pathlib import Path

import webview
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "packages/ltx-pipelines-mlx/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "api_server"))

import mlx.core as mx

mx.metal.set_cache_limit(4 * 1024**3)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = str(ROOT / "models/pinkcherry-ltx23-ssd")
EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"
RIFE_DIR = Path.home() / "rife-mlx"
HTML_PATH = str(ROOT / "web/panels/ltx_studio.html")
OUTPUT_DIR = Path.home() / "outputs/studio"
INSTAGIRL_UPSCALERS = Path.home() / "Downloads/Instagirlv2.5/upscalers"


def _img_to_b64(img_rgb: np.ndarray, max_side=512) -> str:
    h, w = img_rgb.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img_rgb = cv2.resize(img_rgb, (int(w * s), int(h * s)))
    _, buf = cv2.imencode(".png", img_rgb[:, :, ::-1])
    return base64.b64encode(buf).decode()


def _rife_interpolate(frames_rgb: list[np.ndarray], exp: int) -> list[np.ndarray]:
    if exp <= 0 or len(frames_rgb) < 2:
        return frames_rgb
    sys.path.insert(0, str(RIFE_DIR))
    old_cwd = os.getcwd()
    os.chdir(str(RIFE_DIR))
    from inference import interpolate_mid
    from io_utils import pad_multiple
    tmp = pad_multiple(1.0)

    def _to_mx(img):
        h, w = img.shape[:2]
        ph = ((h - 1) // tmp + 1) * tmp
        pw = ((w - 1) // tmp + 1) * tmp
        padded = np.zeros((ph, pw, 3), dtype=np.float32)
        padded[:h, :w] = img.astype(np.float32) / 255.0
        return mx.array(padded[None]), h, w

    def _from_mx(frame, h, w):
        arr = np.array(frame)[0, :h, :w]
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

    def bisect(img0, img1, h, w, depth):
        if depth == 0:
            return []
        mid = interpolate_mid(img0, img1, scale=1.0)
        return [*bisect(img0, mid, h, w, depth-1), mid, *bisect(mid, img1, h, w, depth-1)]

    result = []
    prev, h, w = _to_mx(frames_rgb[0])
    result.append(frames_rgb[0])
    for i in range(1, len(frames_rgb)):
        cur, _, _ = _to_mx(frames_rgb[i])
        for mid in bisect(prev, cur, h, w, exp):
            result.append(_from_mx(mid, h, w))
        result.append(frames_rgb[i])
        prev = cur
    os.chdir(old_cwd)
    return result


def _resolve_embed(prompt: str) -> str:
    """Return path to a cached embed file. Falls back to first available."""
    key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
    exact = EMBED_CACHE / f"{key}.safetensors"
    if exact.exists():
        return str(exact)
    cached = sorted(EMBED_CACHE.glob("*.safetensors"))
    if cached:
        return str(cached[0])
    return ""


def _extract_frames(video_path: str) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame[:, :, ::-1].copy())
    cap.release()
    return frames


def _write_video(frames: list[np.ndarray], out_path: str, fps: float):
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    for f in frames:
        writer.write(f[:, :, ::-1])
    writer.release()
    enc = out_path.replace(".mp4", "_enc.mp4")
    subprocess.run(["ffmpeg", "-y", "-i", out_path, "-c:v", "libx264", "-crf", "18",
                     "-pix_fmt", "yuv420p", enc], capture_output=True, timeout=120)
    os.replace(enc, out_path)


class RemoteBlockClient:
    def __init__(self, host, port, retries=5):
        for attempt in range(retries):
            try:
                self.sock = socket.create_connection((host, port), timeout=10)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return
            except (OSError, ConnectionRefusedError):
                if attempt == retries - 1:
                    raise
                time.sleep(10)

    def _send_cmd(self, cmd, idx=0):
        self.sock.sendall(struct.pack("!II", cmd, idx))

    def _recv_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(min(n - len(buf), 4 * 1024 * 1024))
            if not chunk:
                raise EOFError
            buf.extend(chunk)
        return bytes(buf)

    def get_info(self):
        self._send_cmd(2, 0)
        sz = struct.unpack("!I", self._recv_exact(4))[0]
        return pickle.loads(self._recv_exact(sz))

    def get_block(self, idx):
        self._send_cmd(0, idx)
        sz = struct.unpack("!I", self._recv_exact(4))[0]
        if sz == 0:
            return None
        raw = pickle.loads(self._recv_exact(sz))
        result = {}
        dtype_map = {
            "mlx.core.bfloat16": mx.bfloat16, "bfloat16": mx.bfloat16,
            "mlx.core.float16": mx.float16, "float16": mx.float16,
            "mlx.core.float32": mx.float32, "float32": mx.float32,
        }
        for param, info in raw.items():
            dt = dtype_map.get(info["dtype"], mx.bfloat16)
            arr = mx.array(memoryview(info["data"]), dtype=mx.uint8)
            result[param] = arr.view(dt).reshape(info["shape"])
        return result

    def close(self):
        try:
            self._send_cmd(255, 0)
        except Exception:
            pass
        self.sock.close()


class Api:
    def __init__(self):
        self.window = None
        self._preview_b64 = None
        self._preview_status = ""
        self._preview_progress = 0
        self._final_frames_b64 = []
        self._generating = False

    def pick_image(self):
        ftypes = ("Image Files (*.png;*.jpg;*.jpeg;*.webp;*.bmp)", "All files (*.*)")
        result = self.window.create_file_dialog(webview.OPEN_DIALOG, file_types=ftypes)
        if not result:
            return None
        path = result[0]
        img = cv2.imread(path)
        if img is None:
            return None
        return {"path": path, "b64": _img_to_b64(img[:, :, ::-1])}

    def pick_lora(self):
        ftypes = ("LoRA Files (*.safetensors)", "All files (*.*)")
        result = self.window.create_file_dialog(webview.OPEN_DIALOG, file_types=ftypes)
        if not result:
            return None
        path = result[0]
        return {"path": path, "name": Path(path).stem}

    def scan_loras(self):
        """Scan entire Mac for LTX LoRA safetensors (skip .cache/huggingface blobs)."""
        seen = set()
        found = []

        def _is_ltx_lora(path):
            low = path.name.lower()
            parent_low = str(path.parent).lower()
            # Exclude known non-LoRA weights
            exclude = {"text_encoder", "vocoder", "vae_decoder", "audio_vae",
                        "transformer", "transformer-distilled", "vae"}
            if path.stem in exclude or path.stem.startswith("_"):
                return False
            if "_embeds" in low or "_emb" in low:
                return False
            # Must contain ltx or mila, or be in an LTX-related directory
            if "ltx" in low or "mila" in low:
                return True
            if "ltx" in parent_low:
                return True
            return False

        def _add(f):
            s = str(f)
            if s in seen:
                return
            seen.add(s)
            if _is_ltx_lora(f):
                found.append({"path": s, "name": f.stem})

        # Priority dirs first
        for d in [
            Path.home() / "Documents",
            Path.home() / "Downloads",
            Path.home() / "Downloads/loras_ext",
            Path.home() / "ltx-2-mlx",
            Path.home() / "ltx2.5",
        ]:
            if d.exists():
                for f in sorted(d.rglob("*lora*.safetensors")):
                    _add(f)
                for f in sorted(d.rglob("*LoRA*.safetensors")):
                    _add(f)
                for f in sorted(d.rglob("*mila*.safetensors")):
                    _add(f)

        # HF cache snapshots (only LTX model dirs)
        hf = Path.home() / ".cache/huggingface/hub"
        if hf.exists():
            for model_dir in hf.iterdir():
                if not model_dir.name.startswith("models--"):
                    continue
                low = model_dir.name.lower()
                if "ltx" not in low:
                    continue
                snaps = model_dir / "snapshots"
                if snaps.exists():
                    for f in snaps.rglob("*.safetensors"):
                        s = str(f)
                        if "/blobs/" in s:
                            continue
                        _add(f)

        # Broad search: home dirs (skip heavy dirs)
        skip = {".cache", ".Trash", "Library", ".wine", ".pinokio", ".ollama",
                ".docker", "node_modules", ".npm", ".conda", ".venvs"}
        home = Path.home()
        for child in sorted(home.iterdir()):
            if child.name in skip or child.name.startswith(".") or not child.is_dir():
                continue
            if str(child) in [str(d) for d in [
                home/"Documents", home/"Downloads", home/"ltx-2-mlx", home/"ltx2.5"]]:
                continue
            try:
                for f in child.rglob("*lora*.safetensors"):
                    _add(f)
                for f in child.rglob("*LoRA*.safetensors"):
                    _add(f)
                for f in child.rglob("*mila*.safetensors"):
                    _add(f)
            except PermissionError:
                continue

        return found

    def pick_video(self):
        ftypes = ("Video Files (*.mp4;*.mov;*.avi;*.mkv;*.webm)", "All files (*.*)")
        result = self.window.create_file_dialog(webview.OPEN_DIALOG, file_types=ftypes)
        if not result:
            return None
        return {"path": result[0]}

    def get_preview(self):
        return {"b64": self._preview_b64, "status": self._preview_status,
                "progress": self._preview_progress}

    def get_all_frames(self):
        return self._final_frames_b64

    def generate(self, params):
        if self._generating:
            return {"error": "Already generating"}
        self._generating = True
        try:
            return self._dispatch(params)
        except Exception as e:
            return {"error": str(e)}
        finally:
            self._generating = False

    # ── Helpers ──────────────────────────────────────────────

    def _status(self, msg, pct=None):
        self._preview_status = msg
        if pct is not None:
            self._preview_progress = pct

    def _load_pipeline(self, cls_name, embed_path, params):
        """Load a pipeline class with cached embeds and remote blocks."""
        subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)

        if cls_name == "DistilledPipeline":
            from ltx_pipelines_mlx.distilled import DistilledPipeline as _Base
        elif cls_name == "ExtendDistilledPipeline":
            from ltx_pipelines_mlx.extend_distilled import ExtendDistilledPipeline as _Base
        elif cls_name == "RetakePipeline":
            from ltx_pipelines_mlx.retake import RetakePipeline as _Base
        elif cls_name == "ICLoraPipeline":
            from ltx_pipelines_mlx.ic_lora import ICLoraPipeline as _Base
        elif cls_name == "LipDubPipeline":
            from ltx_pipelines_mlx.lipdub import LipDubPipeline as _Base
        else:
            raise ValueError(f"Unknown pipeline: {cls_name}")

        resolved = embed_path

        class _Cached(_Base):
            def _load_text_encoder(self):
                pass
            def _encode_text(self, p, **kw):
                d = mx.load(resolved)
                return d["video"], d["audio"]

        model_dir = MODEL_DIR
        if cls_name in ("ICLoraPipeline", "LipDubPipeline"):
            pack = params.get("iclora_pack", "In-Outpainting")
            hf_dir = Path.home() / f".cache/huggingface/hub/models--Lightricks--LTX-2.3-22b-IC-LoRA-{pack}/snapshots"
            if hf_dir.exists():
                snaps = sorted(hf_dir.iterdir())
                if snaps:
                    model_dir = str(snaps[-1])

        pipe = _Cached(model_dir=model_dir, low_memory=True, low_ram_streaming=True)
        if hasattr(pipe, 'generate_audio'):
            pipe.generate_audio = False
        pipe.load()

        # Multi-LoRA
        from ltx_core_mlx.loader.block_streaming import BlockLoraSource
        from ltx_core_mlx.loader import LTXV_LORA_BLOCK_PREFIX, LTXV_LORA_COMFY_RENAMING_MAP
        if pipe.dit is not None:
            sources = list(object.__getattribute__(pipe.dit, "_lora_sources"))
            for lora_entry in params.get("loras", []):
                lp = lora_entry.get("path", "")
                ls = lora_entry.get("strength", 1.0)
                if lp and Path(lp).exists() and ls > 0:
                    sources.append(BlockLoraSource(
                        lp, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                        strength=ls, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))
            object.__setattr__(pipe.dit, "_lora_sources", sources)

        if pipe.dit is not None:
            pipe.dit.set_compute_dtype(mx.bfloat16)

        # Connect remote blocks
        remote = None
        try:
            from tb_detect import resolve_peer
            host = resolve_peer()
            remote = RemoteBlockClient(host, 9999)
            info = remote.get_info()
            remote_blocks = set(info["block_sizes"].keys())
            streamer = object.__getattribute__(pipe.dit, "_streamer")
            PREFIX = "model.diffusion_model.transformer_blocks."
            def _prefetch(rem, rb):
                for idx in sorted(rb):
                    try:
                        bw = rem.get_block(idx)
                        if bw:
                            for p, a in bw.items():
                                streamer._weights[f"{PREFIX}{idx}.{p}"] = a
                    except Exception:
                        break
            threading.Thread(target=_prefetch, args=(remote, remote_blocks), daemon=True).start()
        except Exception:
            pass

        return pipe, remote

    def _build_anchors(self, params):
        from ltx_pipelines_mlx.utils.types import ImageConditioningInput
        images = []
        for a in params.get("anchors", []):
            path, fi, st = a["path"], a.get("frameIdx", 0), a.get("strength", 1.0)
            binding = a.get("binding", "at")
            if binding == "at":
                images.append(ImageConditioningInput.at(path, fi, st))
            elif binding == "replace":
                images.append(ImageConditioningInput.replace(path, fi, st))
            elif binding == "guide":
                images.append(ImageConditioningInput.guide(path, fi, st))
            elif binding == "last":
                images.append(ImageConditioningInput.last(path, st))
        return images or None

    def _upscale_frames(self, frames_rgb, params):
        """Apply upscaler to frames. Returns upscaled frames."""
        upscaler = params.get("upscaler", "none")
        if upscaler == "none":
            return frames_rgb
        tile = params.get("upscale_tile", 256)
        scale = params.get("upscale_scale", 2)

        if upscaler == "seedvr2-3b":
            return self._upscale_seedvr2(frames_rgb, scale)
        else:
            return self._upscale_instagirl(frames_rgb, upscaler, tile)

    def _upscale_instagirl(self, frames_rgb, model_name, tile=256):
        """Upscale with Instagirl/spandrel model (per-frame, PyTorch)."""
        import json
        manifest_path = INSTAGIRL_UPSCALERS / "manifest.json"
        if not manifest_path.exists():
            self._status(f"Instagirl upscalers not found", 92)
            return frames_rgb
        manifest = json.loads(manifest_path.read_text())
        if model_name not in manifest:
            self._status(f"Model {model_name} not in manifest", 92)
            return frames_rgb

        model_file = str(INSTAGIRL_UPSCALERS / manifest[model_name])
        self._status(f"Loading {model_name}...", 90)

        # Write frames to tmp dir, run upscaler script, read back
        import tempfile
        tmp_in = Path(tempfile.mkdtemp(prefix="upscale_in_"))
        tmp_out = Path(tempfile.mkdtemp(prefix="upscale_out_"))
        for i, f in enumerate(frames_rgb):
            cv2.imwrite(str(tmp_in / f"{i:06d}.png"), f[:, :, ::-1])

        # Use spandrel via subprocess
        script = f"""
import sys, os, json
sys.path.insert(0, os.path.expanduser("~/Superupscale"))
import numpy as np, cv2
try:
    import spandrel
except ImportError:
    import torch
    import spandrel
model = spandrel.ModelLoader().load_from_file("{model_file}").eval()
if hasattr(model, 'cuda'):
    try: model = model.cuda()
    except: pass
import torch
inp_dir = "{tmp_in}"
out_dir = "{tmp_out}"
tile = {tile}
files = sorted(os.listdir(inp_dir))
for i, fn in enumerate(files):
    img = cv2.imread(os.path.join(inp_dir, fn))
    h, w = img.shape[:2]
    t = torch.from_numpy(img[:,:,::-1].copy()).permute(2,0,1).unsqueeze(0).float() / 255.0
    with torch.no_grad():
        if h * w > tile * tile:
            # Simple tile
            out = torch.zeros(1, 3, h * model.scale, w * model.scale)
            for y in range(0, h, tile):
                for x in range(0, w, tile):
                    ye, xe = min(y+tile, h), min(x+tile, w)
                    patch = t[:, :, y:ye, x:xe]
                    if hasattr(model, 'cuda'):
                        try: patch = patch.cuda()
                        except: pass
                    op = model(patch).cpu()
                    out[:, :, y*model.scale:ye*model.scale, x*model.scale:xe*model.scale] = op
            result = out
        else:
            if hasattr(model, 'cuda'):
                try: t = t.cuda()
                except: pass
            result = model(t).cpu()
    arr = (result.squeeze(0).permute(1,2,0).clamp(0,1).numpy() * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, fn), arr[:,:,::-1])
    print(f"{{i+1}}/{{len(files)}}", flush=True)
"""
        script_file = tmp_in / "_upscale.py"
        script_file.write_text(script)

        total = len(frames_rgb)
        self._status(f"Upscaling {total} frames with {model_name}...", 90)
        proc = subprocess.Popen(
            [sys.executable, "-I", str(script_file)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for line in proc.stdout:
            line = line.strip()
            if "/" in line:
                try:
                    cur = int(line.split("/")[0])
                    pct = 90 + int(8 * cur / total)
                    self._status(f"Upscaling {cur}/{total}...", pct)
                except ValueError:
                    pass
        proc.wait()

        # Read upscaled frames
        upscaled = []
        for fn in sorted(os.listdir(str(tmp_out))):
            img = cv2.imread(str(tmp_out / fn))
            if img is not None:
                upscaled.append(img[:, :, ::-1].copy())

        # Cleanup
        import shutil
        shutil.rmtree(str(tmp_in), ignore_errors=True)
        shutil.rmtree(str(tmp_out), ignore_errors=True)

        return upscaled if upscaled else frames_rgb

    def _upscale_seedvr2(self, frames_rgb, scale=2):
        """Upscale with SeedVR2 3B via mflux (MLX)."""
        import tempfile
        tmp_in = Path(tempfile.mkdtemp(prefix="seedvr_in_"))
        tmp_out = Path(tempfile.mkdtemp(prefix="seedvr_out_"))

        # Write as video
        h, w = frames_rgb[0].shape[:2]
        tmp_vid = str(tmp_in / "input.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_vid, fourcc, 24.0, (w, h))
        for f in frames_rgb:
            writer.write(f[:, :, ::-1])
        writer.release()

        out_vid = str(tmp_out / "output.mp4")
        total = len(frames_rgb)
        self._status(f"SeedVR2 x{scale} on {total} frames...", 90)

        script = f"""
import sys
sys.path.insert(0, "")
from mflux.models.seedvr2 import SeedVR2
from mflux.config.model_config import ModelConfig
import mlx.core as mx
model = SeedVR2(model_config=ModelConfig.seedvr2_3b())
model.upscale_video("{tmp_vid}", "{out_vid}", scale={scale})
print("done", flush=True)
"""
        script_file = tmp_in / "_seedvr.py"
        script_file.write_text(script)

        ret = subprocess.run(
            [sys.executable, str(script_file)],
            capture_output=True, text=True, timeout=1800,
        )

        if Path(out_vid).exists():
            cap = cv2.VideoCapture(out_vid)
            upscaled = []
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                upscaled.append(frame[:, :, ::-1].copy())
            cap.release()
        else:
            upscaled = frames_rgb

        import shutil
        shutil.rmtree(str(tmp_in), ignore_errors=True)
        shutil.rmtree(str(tmp_out), ignore_errors=True)

        return upscaled if upscaled else frames_rgb

    def _finalize(self, frames_rgb, params, out_name, gen_time):
        """Upscale + RIFE + write video + set final frames."""
        rife_exp = params.get("rife_exp", 0)
        base_fps = params.get("fps", 24)
        rife_time = 0

        # Upscale first (before RIFE — upscale fewer frames)
        frames_rgb = self._upscale_frames(frames_rgb, params)

        if rife_exp > 0 and len(frames_rgb) >= 2:
            self._status(f"RIFE x{2**rife_exp}...", 92)
            t = time.time()
            frames_rgb = _rife_interpolate(frames_rgb, rife_exp)
            rife_time = time.time() - t

        out_fps = base_fps * (2 ** rife_exp) if rife_exp > 0 else base_fps
        out_path = str(OUTPUT_DIR / out_name)
        self._status("Writing video...", 96)
        _write_video(frames_rgb, out_path, out_fps)

        self._status("Building preview...", 98)
        self._final_frames_b64 = [_img_to_b64(f, max_side=1024) for f in frames_rgb]
        total = round(time.time() - gen_time, 1)
        self._status(f"Done: {len(frames_rgb)}f @ {out_fps:.0f}fps in {total}s", 100)
        return {"output": out_path, "fps": out_fps, "frames": len(frames_rgb),
                "time": total, "rife_time": round(rife_time, 1)}

    # ── Dispatch ─────────────────────────────────────────────

    def _dispatch(self, params):
        t0 = time.time()
        self._final_frames_b64 = []
        self._preview_b64 = None
        mode = params.get("mode", "t2v")

        embed = _resolve_embed(params.get("prompt", ""))
        if not embed:
            return {"error": "No cached Gemma embeds — encode a prompt first"}

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        seed = params.get("seed", 42)

        if mode == "t2v":
            return self._gen_t2v(params, embed, t0)
        elif mode == "i2v":
            return self._gen_i2v(params, embed, t0)
        elif mode == "v2v":
            return self._gen_retake(params, embed, t0)
        elif mode == "extend":
            return self._gen_extend(params, embed, t0)
        elif mode == "iclora":
            return self._gen_iclora(params, embed, t0)
        elif mode == "lipdub":
            return self._gen_lipdub(params, embed, t0)
        else:
            return {"error": f"Unknown mode: {mode}"}

    # ── T2V ──────────────────────────────────────────────────

    def _gen_t2v(self, p, embed, t0):
        self._status("Loading pipeline...", 5)
        pipe, remote = self._load_pipeline("DistilledPipeline", embed, p)
        self._status("Generating T2V...", 10)
        out = str(OUTPUT_DIR / f"t2v_{p['seed']}.mp4")
        try:
            pipe.generate_and_save(
                prompt=p["prompt"], output_path=out,
                height=p["height"], width=p["width"],
                num_frames=p["num_frames"], frame_rate=float(p["fps"]),
                seed=p["seed"],
                stage1_steps=p.get("stage1_steps", 8),
                stage2_steps=p.get("stage2_steps", 3),
                enable_teacache=p.get("enable_teacache", False),
                teacache_thresh=p.get("teacache_thresh") if p.get("enable_teacache") else None,
            )
        finally:
            if remote: remote.close()
        frames = _extract_frames(out)
        return self._finalize(frames, p, f"t2v_{p['seed']}.mp4", t0)

    # ── I2V ──────────────────────────────────────────────────

    def _gen_i2v(self, p, embed, t0):
        self._status("Loading pipeline...", 5)
        pipe, remote = self._load_pipeline("DistilledPipeline", embed, p)
        images = self._build_anchors(p)
        if not images:
            if remote: remote.close()
            return {"error": "I2V needs at least one image anchor"}
        self._status("Generating I2V...", 10)
        out = str(OUTPUT_DIR / f"i2v_{p['seed']}.mp4")
        try:
            pipe.generate_and_save(
                prompt=p["prompt"], output_path=out,
                images=images,
                height=p["height"], width=p["width"],
                num_frames=p["num_frames"], frame_rate=float(p["fps"]),
                seed=p["seed"],
                stage1_steps=p.get("stage1_steps", 8),
                stage2_steps=p.get("stage2_steps", 3),
                enable_teacache=p.get("enable_teacache", False),
                teacache_thresh=p.get("teacache_thresh") if p.get("enable_teacache") else None,
            )
        finally:
            if remote: remote.close()
        frames = _extract_frames(out)
        return self._finalize(frames, p, f"i2v_{p['seed']}.mp4", t0)

    # ── V2V / Retake ─────────────────────────────────────────

    def _gen_retake(self, p, embed, t0):
        vp = p.get("video_path")
        if not vp:
            return {"error": "Retake needs a source video"}
        self._status("Loading RetakePipeline...", 5)
        pipe, remote = self._load_pipeline("RetakePipeline", embed, p)
        self._status("Retaking...", 10)
        out = str(OUTPUT_DIR / f"retake_{p['seed']}.mp4")
        try:
            video_lat, audio_lat = pipe.retake_from_video(
                prompt=p["prompt"], video_path=vp,
                start_frame=p.get("retake_start", 0),
                end_frame=p.get("retake_end", 15),
                seed=p["seed"],
                num_steps=p.get("retake_steps", 8),
                cfg_scale=p.get("cfg", 3.0),
                stg_scale=p.get("stg", 1.0),
                negative_prompt=p.get("negative_prompt"),
            )
            pipe._decode_and_save_video(video_lat, audio_lat, out,
                                         frame_rate=pipe.source_frame_rate or float(p["fps"]))
        finally:
            if remote: remote.close()
        frames = _extract_frames(out)
        return self._finalize(frames, p, f"retake_{p['seed']}.mp4", t0)

    # ── Extend ───────────────────────────────────────────────

    def _gen_extend(self, p, embed, t0):
        vp = p.get("video_path")
        if not vp:
            return {"error": "Extend needs a source video"}
        self._status("Loading ExtendPipeline...", 5)
        pipe, remote = self._load_pipeline("ExtendDistilledPipeline", embed, p)
        images = self._build_anchors(p)
        self._status("Extending...", 10)
        out = str(OUTPUT_DIR / f"extend_{p['seed']}.mp4")
        try:
            video_lat, audio_lat = pipe.extend_from_video(
                prompt=p["prompt"], video_path=vp,
                extend_frames=p.get("extend_frames", 12),
                seed=p["seed"],
                stage1_steps=p.get("stage1_steps", 8),
                stage2_steps=p.get("stage2_steps", 3),
                images=images,
            )
            pipe._decode_and_save_video(video_lat, audio_lat, out,
                                         frame_rate=pipe.source_frame_rate or float(p["fps"]))
        finally:
            if remote: remote.close()
        frames = _extract_frames(out)
        return self._finalize(frames, p, f"extend_{p['seed']}.mp4", t0)

    # ── IC-LoRA ──────────────────────────────────────────────

    def _gen_iclora(self, p, embed, t0):
        vc = [(v["path"], v["strength"]) for v in p.get("video_conditioning", [])]
        if not vc:
            return {"error": "IC-LoRA needs at least one reference video"}
        self._status("Loading IC-LoRA pipeline...", 5)
        pipe, remote = self._load_pipeline("ICLoraPipeline", embed, p)
        images = self._build_anchors(p)
        self._status("Generating IC-LoRA...", 10)
        out = str(OUTPUT_DIR / f"iclora_{p['seed']}.mp4")
        try:
            pipe.generate_and_save(
                prompt=p["prompt"], output_path=out,
                video_conditioning=vc,
                height=p["height"], width=p["width"],
                num_frames=p["num_frames"], frame_rate=float(p["fps"]),
                seed=p["seed"],
                stage1_steps=p.get("stage1_steps", 8),
                stage2_steps=p.get("stage2_steps", 3),
                images=images,
                conditioning_attention_strength=p.get("iclora_strength", 1.0),
                single_stage=p.get("iclora_single", False),
                skip_stage_2=p.get("iclora_skip_s2", False),
                negative_prompt=p.get("negative_prompt"),
            )
        finally:
            if remote: remote.close()
        frames = _extract_frames(out)
        return self._finalize(frames, p, f"iclora_{p['seed']}.mp4", t0)

    # ── LipDub ───────────────────────────────────────────────

    def _gen_lipdub(self, p, embed, t0):
        ref = p.get("lipdub_ref")
        if not ref:
            return {"error": "LipDub needs a reference video"}
        self._status("Loading LipDub pipeline...", 5)
        pipe, remote = self._load_pipeline("LipDubPipeline", embed, p)
        images = self._build_anchors(p)
        self._status("Generating LipDub...", 10)
        out = str(OUTPUT_DIR / f"lipdub_{p['seed']}.mp4")
        try:
            video_lat, audio_lat, fr = pipe.generate_lipdub(
                prompt=p["prompt"],
                reference_video_path=ref,
                height=p["height"], width=p["width"],
                reference_strength=p.get("lipdub_ref_strength", 1.0),
                images=images,
                seed=p["seed"],
                stage1_steps=p.get("stage1_steps", 8),
                stage2_steps=p.get("stage2_steps", 3),
            )
            pipe._decode_and_save_video(video_lat, audio_lat, out, frame_rate=fr)
        finally:
            if remote: remote.close()
        frames = _extract_frames(out)
        p["fps"] = fr
        return self._finalize(frames, p, f"lipdub_{p['seed']}.mp4", t0)


    # ── Dentiste Batch ───────────────────────────────────────

    DENTISTE_VIDEOS = {
        "hero-clinic": (
            "Cinematic slow dolly shot of a luxury modern dental clinic interior, "
            "deep navy blue walls with gold accent lighting, marble reception desk, "
            "warm ambient lighting, cream leather chairs, floor-to-ceiling windows "
            "with city view, ultra clean medical environment, shallow depth of field, "
            "anamorphic lens flare, 4K cinematic, professional color grading"
        ),
        "clinic-interior": (
            "Smooth tracking shot through a premium dental treatment room, "
            "state-of-the-art dental chair in cream leather, overhead surgical light, "
            "navy blue accent wall, gold fixtures, digital screens showing 3D scans, "
            "spotless surfaces, warm tungsten lighting mixed with cool clinical light, "
            "luxury medical interior design, cinematic depth of field"
        ),
        "reception-luxury": (
            "Elegant wide shot of a luxury dental clinic reception area, "
            "cream marble floor, navy blue feature wall with gold logo, "
            "modern waiting area with designer furniture, warm recessed lighting, "
            "fresh flowers on glass table, soft natural light from large windows, "
            "premium healthcare interior, cinematic color grading"
        ),
        "salle-soin": (
            "Close-up cinematic shot of modern dental equipment and instruments, "
            "surgical tools perfectly arranged on a navy blue tray, "
            "gold-tinted overhead light reflecting on chrome surfaces, "
            "dental microscope in background, ultra clean sterile environment, "
            "shallow depth of field, macro detail, clinical precision"
        ),
        "smile-result": (
            "Cinematic portrait of a person with a perfect bright white smile, "
            "warm golden hour lighting on face, shallow depth of field, "
            "navy blue blurred background, natural and confident expression, "
            "healthy teeth, professional dental photography style, "
            "soft skin tones, cream and gold color palette"
        ),
        "tech-equipment": (
            "Slow cinematic pan across high-tech dental imaging equipment, "
            "3D CBCT scanner with blue LED indicators, digital screens showing "
            "dental X-ray and 3D jaw model, dark navy room with gold accent strips, "
            "futuristic medical technology, volumetric lighting, "
            "clean lines, premium healthcare facility"
        ),
    }

    DENTISTE_SITE = Path.home() / "dentiste-maroc"
    DENTISTE_ASSETS = DENTISTE_SITE / "public" / "assets"

    def generate_dentiste_batch(self, params):
        """Generate all 6 dental videos, watermark, compress, optionally deploy."""
        if self._generating:
            return {"error": "Already generating"}
        self._generating = True
        try:
            return self._run_dentiste_batch(params)
        except Exception as e:
            return {"error": str(e)}
        finally:
            self._generating = False

    def _run_dentiste_batch(self, params):
        import requests as _req
        seed = params.get("seed", 42)
        auto_deploy = params.get("auto_deploy", True)
        self.DENTISTE_ASSETS.mkdir(parents=True, exist_ok=True)
        tmp = Path("/private/tmp/dentiste_ltx")
        tmp.mkdir(parents=True, exist_ok=True)

        completed = []
        failed = []
        total = len(self.DENTISTE_VIDEOS)

        for idx, (name, prompt) in enumerate(self.DENTISTE_VIDEOS.items()):
            pct_base = int(idx / total * 90)
            self._status(f"[{idx+1}/{total}] Generating {name}...", pct_base)

            out_mp4 = str(tmp / f"{name}_raw.mp4")
            try:
                resp = _req.post("http://localhost:8420/v1/distributed/ltxv-duo", json={
                    "prompt": prompt,
                    "output_path": out_mp4,
                    "width": 704, "height": 480, "num_frames": 97,
                    "frame_rate": 24, "seed": seed + idx,
                    "gen_mode": "distilled", "use_distributed": True,
                    "low_ram": True, "stream": False,
                }, timeout=600)
                if resp.status_code != 200:
                    self._status(f"[{idx+1}/{total}] Error {name}: HTTP {resp.status_code}", pct_base)
                    failed.append(name)
                    continue
                data = resp.json()
                raw_path = data.get("output_path", data.get("path", out_mp4))
                if not os.path.exists(raw_path):
                    raw_path = out_mp4
                if os.path.exists(raw_path):
                    self._status(f"[{idx+1}/{total}] Watermarking {name}...", pct_base + 10)
                    self._watermark_and_compress(raw_path, name)
                    completed.append(name)
                else:
                    failed.append(name)
            except Exception as e:
                self._status(f"[{idx+1}/{total}] Error {name}: {e}", pct_base)
                failed.append(name)

        # Deploy if requested
        msg = f"{len(completed)}/6 videos generated"
        if auto_deploy and completed:
            self._status("Deploying to dentiste.bahaedev.com...", 95)
            try:
                r = subprocess.run(
                    ["npx", "wrangler@4", "deploy"],
                    cwd=str(self.DENTISTE_SITE),
                    capture_output=True, text=True, timeout=120,
                )
                if r.returncode == 0:
                    msg += " — deployed to dentiste.bahaedev.com"
                else:
                    msg += f" — deploy failed: {r.stderr[:100]}"
            except Exception as e:
                msg += f" — deploy error: {e}"

        self._status(msg, 100)
        return {"message": msg, "completed": completed, "failed": failed}

    def _watermark_and_compress(self, input_path, name):
        """Add bahaedev watermark and compress to webm + mp4."""
        webm_out = str(self.DENTISTE_ASSETS / f"{name}.webm")
        mp4_out = str(self.DENTISTE_ASSETS / f"{name}.mp4")
        wm = (
            "drawtext=text='bahaedev':"
            "fontsize=16:fontcolor=white@0.3:"
            "x=w-tw-20:y=h-th-15"
        )
        subprocess.run([
            "ffmpeg", "-y", "-i", input_path, "-vf", wm,
            "-c:v", "libvpx-vp9", "-b:v", "1500k", "-crf", "30",
            "-an", "-deadline", "good", "-cpu-used", "2", "-row-mt", "1",
            webm_out,
        ], capture_output=True, timeout=300)
        subprocess.run([
            "ffmpeg", "-y", "-i", input_path, "-vf", wm,
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-an", "-movflags", "+faststart",
            mp4_out,
        ], capture_output=True, timeout=300)


if __name__ == "__main__":
    api = Api()
    window = webview.create_window(
        "LTX Studio",
        url=HTML_PATH,
        js_api=api,
        width=1100,
        height=700,
        min_size=(800, 500),
    )
    api.window = window
    webview.start(debug=True)
