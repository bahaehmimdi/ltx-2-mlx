"""Realtime I2V GUI: distilled I2V + live RIFE preview between stages.

Stage 1 (half-res) → decode + RIFE → animated preview while stage 2 runs.
Stage 2 (full-res) → decode → final result.
"""
from __future__ import annotations

import base64
import hashlib
import io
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

ROOT = Path(__file__).resolve().parent
MODEL_DIR = str(ROOT / "models/pinkcherry-ltx23-ssd")
EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"
RIFE_DIR = Path.home() / "rife-mlx"
HTML_PATH = str(ROOT / "web/panels/realtime_i2v.html")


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

    def _to_mx(img_rgb):
        h, w = img_rgb.shape[:2]
        ph = ((h - 1) // tmp + 1) * tmp
        pw = ((w - 1) // tmp + 1) * tmp
        padded = np.zeros((ph, pw, 3), dtype=np.float32)
        padded[:h, :w] = img_rgb.astype(np.float32) / 255.0
        return mx.array(padded[None]), h, w

    def _from_mx(frame, h, w):
        arr = np.array(frame)[0, :h, :w]
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

    def bisect(img0, img1, h, w, depth):
        if depth == 0:
            return []
        mid = interpolate_mid(img0, img1, scale=1.0)
        left = bisect(img0, mid, h, w, depth - 1)
        right = bisect(mid, img1, h, w, depth - 1)
        return [*left, mid, *right]

    result = []
    prev, h, w = _to_mx(frames_rgb[0])
    result.append(frames_rgb[0])
    for i in range(1, len(frames_rgb)):
        cur, _, _ = _to_mx(frames_rgb[i])
        mids = bisect(prev, cur, h, w, exp)
        for mid in mids:
            result.append(_from_mx(mid, h, w))
        result.append(frames_rgb[i])
        prev = cur

    os.chdir(old_cwd)
    return result


def _decode_latent_to_frames(pipe, video_latent, tmp_path):
    """Decode video latent to frames via tmp file."""
    pipe._decode_and_save_video(video_latent, mx.zeros((1,)), tmp_path, frame_rate=12.0)
    cap = cv2.VideoCapture(tmp_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame[:, :, ::-1].copy())
    cap.release()
    return frames


class RemoteBlockClient:
    def __init__(self, host, port, retries=5):
        for attempt in range(retries):
            try:
                self.sock = socket.create_connection((host, port), timeout=10)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return
            except (OSError, ConnectionRefusedError) as e:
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
        rgb = img[:, :, ::-1]
        return {"path": path, "b64": _img_to_b64(rgb)}

    def get_preview(self):
        return {
            "b64": self._preview_b64,
            "status": self._preview_status,
            "progress": self._preview_progress,
        }

    def get_all_frames(self):
        return self._final_frames_b64

    def generate(self, image_path, prompt, res, frames, rife_exp, steps, s2steps, seed):
        if self._generating:
            return {"error": "Already generating"}
        self._generating = True
        try:
            return self._do_generate(image_path, prompt, res, frames, rife_exp, steps, s2steps, seed)
        finally:
            self._generating = False

    def _do_generate(self, image_path, prompt, res, frames, rife_exp, steps, s2steps, seed):
        t0 = time.time()
        self._final_frames_b64 = []
        self._preview_status = "Checking embeddings..."
        self._preview_progress = 0

        embed_key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
        embed_file = EMBED_CACHE / f"{embed_key}.safetensors"
        if not embed_file.exists():
            # Use first available cached embed instead of running Gemma
            cached = sorted(EMBED_CACHE.glob("*.safetensors"))
            if cached:
                embed_file = cached[0]
                self._preview_status = f"Using cached embed: {embed_file.stem}"
            else:
                return {"error": "No cached Gemma embeds — encode a prompt first"}

        self._preview_status = "Loading pipeline..."
        self._preview_progress = 5
        subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)

        from ltx_pipelines_mlx.distilled import DistilledPipeline
        from ltx_pipelines_mlx.utils.args import ImageConditioningInput
        from ltx_core_mlx.loader.block_streaming import BlockLoraSource
        from ltx_core_mlx.loader import LTXV_LORA_BLOCK_PREFIX, LTXV_LORA_COMFY_RENAMING_MAP

        resolved_embed = str(embed_file)

        class _Cached(DistilledPipeline):
            def _load_text_encoder(self):
                pass
            def _encode_text(self, p, **kw):
                d = mx.load(resolved_embed)
                return d["video"], d["audio"]

        pipe = _Cached(model_dir=MODEL_DIR, low_memory=True, low_ram_streaming=True)
        pipe.generate_audio = False
        pipe.load()

        mila_lora = Path.home() / "Documents/mila_ltx23_lora.safetensors"
        if mila_lora.exists() and pipe.dit is not None:
            sources = list(object.__getattribute__(pipe.dit, "_lora_sources"))
            sources.append(BlockLoraSource(str(mila_lora), block_prefix=LTXV_LORA_BLOCK_PREFIX,
                                           strength=1.0, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))
            object.__setattr__(pipe.dit, "_lora_sources", sources)

        pipe.dit.set_compute_dtype(mx.float16)

        # Connect remote
        self._preview_status = "Connecting remote..."
        self._preview_progress = 8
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

        # Step hook for live progress
        api_self = self
        orig_hook = pipe._stepwise_hook

        def _live_hook(F, H, W, stage=None):
            cb = orig_hook(F, H, W) if stage is None else orig_hook(F, H, W, stage=stage)
            def _wrapped(step, total, latent, *args):
                s = stage or 1
                if s == 1:
                    pct = 10 + int(40 * (step + 1) / steps)
                else:
                    pct = 65 + int(20 * (step + 1) / max(total, 1))
                api_self._preview_status = f"Stage {s}: step {step+1}/{total}"
                api_self._preview_progress = min(pct, 90)
                if cb:
                    return cb(step, total, latent, *args)
            return _wrapped
        pipe._stepwise_hook = _live_hook

        # Generate with return_stage1 to get intermediate result
        self._preview_status = "Stage 1: generating half-res..."
        self._preview_progress = 10
        t_gen = time.time()

        tmp_dir = Path.home() / "outputs/realtime"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        s2 = max(0, int(s2steps))
        out_path = str(tmp_dir / f"realtime_{seed}.mp4")
        rife_time = 0

        if s2 == 0:
            # Single pass: stage 1 only → decode half-res → RIFE
            try:
                pipe.generate_and_save(
                    prompt=prompt,
                    output_path=out_path,
                    images=[ImageConditioningInput.at(image_path, 0, 1.0)],
                    height=res, width=res,
                    num_frames=frames, frame_rate=12.0,
                    seed=seed,
                    stage1_steps=steps, stage2_steps=1,
                )
            except Exception as e:
                if remote:
                    remote.close()
                return {"error": str(e)}

            gen_time = time.time() - t_gen
            if remote:
                remote.close()

            self._preview_status = "Extracting frames..."
            self._preview_progress = 80
            cap = cv2.VideoCapture(out_path)
            final_frames = []
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                final_frames.append(frame[:, :, ::-1].copy())
            cap.release()

        else:
            # Split: stage 1 alone → decode + RIFE preview → stage 2
            from ltx_pipelines_mlx.distilled import resolve_distilled_nag
            try:
                stage1_result, num_frames_r, height_r, width_r = pipe._stage1(
                    prompt, res, res, frames,
                    frame_rate=12.0, seed=seed,
                    stage1_steps=steps,
                    image=None, images=[ImageConditioningInput.at(image_path, 0, 1.0)],
                    prompt_relay=None, generated_keyframes=0,
                    enable_teacache=False, negative_prompt=None, nag=None,
                )
            except Exception as e:
                if remote:
                    remote.close()
                return {"error": f"Stage 1: {e}"}

            s1_time = time.time() - t_gen
            self._preview_status = f"Stage 1 done ({s1_time:.0f}s) — decoding preview..."
            self._preview_progress = 50

            # Decode half-res for preview
            half_video = pipe.video_patchifier.unpatchify(
                stage1_result.video_tokens, stage1_result.latent_dims)
            tmp_s1 = str(tmp_dir / f"_s1_{seed}.mp4")
            try:
                pipe._decode_and_save_video(half_video, mx.zeros((1,)), tmp_s1, frame_rate=12.0)
                s1_frames = []
                cap = cv2.VideoCapture(tmp_s1)
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    s1_frames.append(frame[:, :, ::-1].copy())
                cap.release()
            except Exception:
                s1_frames = []

            # RIFE interpolate half-res → preview starts playing NOW
            if rife_exp > 0 and len(s1_frames) >= 2:
                self._preview_status = f"RIFE x{2**rife_exp} preview..."
                self._preview_progress = 55
                t_rife = time.time()
                s1_interp = _rife_interpolate(s1_frames, rife_exp)
                rife_time = time.time() - t_rife
                self._final_frames_b64 = [_img_to_b64(f, max_side=1024) for f in s1_interp]
                if s1_interp:
                    self._preview_b64 = self._final_frames_b64[0]
                self._preview_status = f"Preview: {len(s1_interp)}f — running stage 2..."
            elif s1_frames:
                self._final_frames_b64 = [_img_to_b64(f, max_side=1024) for f in s1_frames]
                self._preview_b64 = self._final_frames_b64[0]

            # Stage 2: runs WHILE preview is playing in the GUI
            self._preview_progress = 60
            self._preview_status = f"Stage 2 ({s2} steps)..."
            t_s2 = time.time()
            try:
                video_upscaled = pipe._upsample_latent(half_video)
                video_latent, audio_latent = pipe._stage2(
                    stage1_result, video_upscaled,
                    num_frames=num_frames_r, frame_rate=12.0,
                    seed=seed, stage2_steps=s2,
                    extra_conditionings=[],
                )
            except Exception as e:
                if remote:
                    remote.close()
                return {"error": f"Stage 2: {e}"}

            s2_time = time.time() - t_s2
            gen_time = time.time() - t_gen
            if remote:
                remote.close()

            # Decode full-res final
            self._preview_status = f"Stage 2 done ({s2_time:.0f}s) — decoding full-res..."
            self._preview_progress = 85
            pipe._decode_and_save_video(video_latent, audio_latent, out_path, frame_rate=12.0)
            cap = cv2.VideoCapture(out_path)
            final_frames = []
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                final_frames.append(frame[:, :, ::-1].copy())
            cap.release()
            try:
                os.remove(tmp_s1)
            except Exception:
                pass

        # RIFE final frames
        if rife_exp > 0 and len(final_frames) >= 2:
            self._preview_status = f"RIFE x{2**rife_exp} final..."
            self._preview_progress = 92
            t_rife2 = time.time()
            final_frames = _rife_interpolate(final_frames, rife_exp)
            rife_time += time.time() - t_rife2

        # Write final interpolated video
        out_fps = 12.0 * (2 ** rife_exp) if rife_exp > 0 else 12.0
        h, w = final_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, out_fps, (w, h))
        for f in final_frames:
            writer.write(f[:, :, ::-1])
        writer.release()

        enc_path = out_path.replace(".mp4", "_enc.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-i", out_path,
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", enc_path,
        ], capture_output=True, timeout=60)
        os.replace(enc_path, out_path)

        self._final_frames_b64 = [_img_to_b64(f, max_side=1024) for f in final_frames]
        self._preview_progress = 100
        total_time = round(time.time() - t0, 1)
        self._preview_status = f"Done: {len(final_frames)}f @ {out_fps:.0f}fps in {total_time}s"

        return {
            "output": out_path,
            "fps": out_fps,
            "frames": len(final_frames),
            "time": total_time,
            "gen_time": round(gen_time, 1),
            "rife_time": round(rife_time, 1),
        }


if __name__ == "__main__":
    api = Api()
    window = webview.create_window(
        "Realtime I2V",
        url=HTML_PATH,
        js_api=api,
        width=800,
        height=600,
        min_size=(600, 400),
    )
    api.window = window
    webview.start(debug=True)
