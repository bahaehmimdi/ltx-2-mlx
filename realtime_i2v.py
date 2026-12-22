"""Realtime I2V: low-res distilled (no audio) + RIFE MLX frame interpolation.

Generates fewer frames at low resolution, then uses RIFE to 2x/4x the
frame count for smooth playback.

Usage:
  python3.11 realtime_i2v.py --image photo.jpg --prompt "animate this" [options]

Options:
  --height 256        Generation height (default 256, low for speed)
  --width 256         Generation width (default 256)
  --frames 33         Generated frames (1+8k, default 33)
  --fps 12            Generation frame rate (default 12)
  --rife-exp 2        RIFE interpolation: 2^exp multiplier (1=2x, 2=4x, default 2)
  --seed 42           Random seed
  --output out.mp4    Output path
  --steps 8           Denoising steps (default 8)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import subprocess
import sys
import threading
import time
import socket
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "packages/ltx-pipelines-mlx/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "api_server"))

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = str(ROOT / "models/pinkcherry-ltx23-ssd")
EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"
RIFE_DIR = Path.home() / "rife-mlx"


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


def _encode_prompt(prompt: str) -> str:
    key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
    if not (EMBED_CACHE / f"{key}.safetensors").exists():
        print(f"[realtime] Encoding prompt (Gemma)...", flush=True)
        env = os.environ.copy()
        env["TOKENIZERS_PARALLELISM"] = "false"
        ret = subprocess.run(
            [sys.executable, str(ROOT / "encode_tp_gemma.py"), prompt],
            capture_output=False, timeout=180, env=env,
        )
        if ret.returncode != 0:
            raise RuntimeError("Gemma encoding failed")
        subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)
    return key


def _rife_interpolate(frames_rgb: list[np.ndarray], exp: int) -> list[np.ndarray]:
    """Interpolate frames using RIFE MLX. frames are HWC uint8 RGB."""
    sys.path.insert(0, str(RIFE_DIR))
    old_cwd = os.getcwd()
    os.chdir(str(RIFE_DIR))

    from inference import interpolate_mid
    from io_utils import pad_multiple, to_mlx_padded, from_mlx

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


def main():
    ap = argparse.ArgumentParser(description="Realtime I2V: low-res + RIFE")
    ap.add_argument("--image", "-i", required=True, help="Input image")
    ap.add_argument("--prompt", "-p", required=True, help="Animation prompt")
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--frames", type=int, default=33, help="Frames to generate (1+8k)")
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--rife-exp", type=int, default=2, help="RIFE 2^exp multiplier")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()

    if args.output is None:
        args.output = os.path.expanduser(f"~/outputs/realtime/realtime_i2v.mp4")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    t0 = time.time()

    # 1. Encode prompt
    print(f"[realtime] {args.width}x{args.height}, {args.frames}f @ {args.fps}fps, RIFE x{2**args.rife_exp}", flush=True)
    embed_key = _encode_prompt(args.prompt)
    subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)

    # 2. Load pipeline
    print("[realtime] Loading distilled pipeline...", flush=True)
    from ltx_pipelines_mlx.distilled import DistilledPipeline
    from ltx_pipelines_mlx.utils.args import ImageConditioningInput
    from ltx_core_mlx.loader.block_streaming import BlockLoraSource
    from ltx_core_mlx.loader import LTXV_LORA_BLOCK_PREFIX, LTXV_LORA_COMFY_RENAMING_MAP

    class _Cached(DistilledPipeline):
        def _load_text_encoder(self):
            pass
        def _encode_text(self, p, **kw):
            cached = EMBED_CACHE / f"{hashlib.sha1(p.encode()).hexdigest()[:12]}.safetensors"
            d = mx.load(str(cached))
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

    # 3. Connect remote + prefetch
    from tb_detect import resolve_peer
    try:
        host = resolve_peer()
        print(f"[realtime] Remote: {host}", flush=True)
        remote = RemoteBlockClient(host, 9999)
        info = remote.get_info()
        remote_blocks = set(info["block_sizes"].keys())
        print(f"[realtime] Prefetching {len(remote_blocks)} blocks...", flush=True)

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
    except Exception as e:
        print(f"[realtime] No remote ({e}), local only", flush=True)
        remote = None

    # 4. Generate (low-res, no audio)
    print("[realtime] Generating...", flush=True)
    t_gen = time.time()

    tmp_video = args.output.replace(".mp4", "_raw.mp4")
    pipe.generate_and_save(
        prompt=args.prompt,
        output_path=tmp_video,
        images=[ImageConditioningInput.at(args.image, 0, 1.0)],
        height=args.height, width=args.width,
        num_frames=args.frames, frame_rate=args.fps,
        seed=args.seed,
        stage1_steps=args.steps, stage2_steps=1,
    )
    gen_time = time.time() - t_gen
    print(f"[realtime] Generated in {gen_time:.1f}s", flush=True)

    if remote:
        remote.close()

    # 5. Extract frames from generated video
    print("[realtime] Extracting frames...", flush=True)
    import cv2
    cap = cv2.VideoCapture(tmp_video)
    frames_rgb = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames_rgb.append(frame[:, :, ::-1].copy())  # BGR -> RGB
    cap.release()
    print(f"[realtime] {len(frames_rgb)} frames extracted", flush=True)

    # 6. RIFE interpolation
    if args.rife_exp > 0:
        print(f"[realtime] RIFE x{2**args.rife_exp} interpolation...", flush=True)
        t_rife = time.time()
        frames_rgb = _rife_interpolate(frames_rgb, args.rife_exp)
        rife_time = time.time() - t_rife
        print(f"[realtime] RIFE done: {len(frames_rgb)} frames in {rife_time:.1f}s", flush=True)

    # 7. Write final video
    print("[realtime] Writing output...", flush=True)
    out_fps = args.fps * (2 ** args.rife_exp)
    h, w = frames_rgb[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, out_fps, (w, h))
    for f in frames_rgb:
        writer.write(f[:, :, ::-1])  # RGB -> BGR
    writer.release()

    # Remux with ffmpeg for better compatibility
    final = args.output.replace(".mp4", "_final.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-i", args.output,
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        final,
    ], capture_output=True, timeout=60)
    os.replace(final, args.output)
    os.remove(tmp_video)

    total = time.time() - t0
    print(f"\n[realtime] Done in {total:.1f}s (gen={gen_time:.1f}s"
          f"{f', rife={rife_time:.1f}s' if args.rife_exp > 0 else ''})"
          f" → {args.output}", flush=True)
    print(f"[realtime] {len(frames_rgb)} frames @ {out_fps:.0f}fps, {w}x{h}", flush=True)


if __name__ == "__main__":
    main()
