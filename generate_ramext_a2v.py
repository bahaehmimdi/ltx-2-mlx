"""LTX-2.3 audio-to-video (a2v distilled) with remote RAM extension over Thunderbolt.

Copy of generate_ramext_ltx.py: the input audio is frozen conditioning, the video is generated to match it.
bf16 compute, no Mila LoRA by default (only --lora).

Original doc:

All GPU compute on local Mac. First N transformer blocks served from
remote Mac's RAM over TCP (~5 GB/s via Thunderbolt), remaining blocks
streamed from local SSD. Saves ~30% streaming time vs full SSD.

Remote: ram_server.py --ckpt <path> --max-gb 11
Local:  python3.11 generate_ramext_ltx.py --prompt "..." --out video.mp4
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import pickle
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

MODEL_DIR = ROOT / "models" / "pinkcherry-ltx23-ssd"
MILA_LORA = str(Path.home() / "Documents" / "mila_ltx23_lora.safetensors")
EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"

DTYPE_MAP = {
    "mlx.core.bfloat16": mx.bfloat16, "bfloat16": mx.bfloat16,
    "mlx.core.float16": mx.float16, "float16": mx.float16,
    "mlx.core.float32": mx.float32, "float32": mx.float32,
}


class RemoteBlockClient:
    """Fetch transformer blocks from remote RAM server over TCP."""

    def __init__(self, host: str, port: int = 9999):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self._sock.connect((host, port))

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        got = 0
        while got < n:
            chunk = self._sock.recv(min(n - got, 1024 * 1024))
            if not chunk:
                raise ConnectionError("Remote closed")
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def get_info(self) -> dict:
        self._sock.sendall(struct.pack("!II", 2, 0))
        size = struct.unpack("!I", self._recv_exact(4))[0]
        return pickle.loads(self._recv_exact(size))

    def get_block(self, idx: int) -> dict[str, mx.array] | None:
        """Fetch block idx. Returns None if not on remote."""
        self._sock.sendall(struct.pack("!II", 0, idx))
        size = struct.unpack("!I", self._recv_exact(4))[0]
        if size == 0:
            return None
        data = self._recv_exact(size)
        raw = pickle.loads(data)
        result = {}
        for param, info in raw.items():
            dtype = DTYPE_MAP.get(info["dtype"], mx.bfloat16)
            arr = mx.array(memoryview(info["data"]), dtype=mx.uint8)
            result[param] = arr.view(dtype).reshape(info["shape"])
        return result

    def close(self):
        if self._sock:
            try:
                self._sock.sendall(struct.pack("!II", 255, 0))
            except Exception:
                pass
            self._sock.close()
            self._sock = None


sys.path.insert(0, str(Path(__file__).resolve().parent / "api_server"))
from tb_detect import resolve_peer

def resolve_tb_host() -> str:
    try:
        return resolve_peer()
    except Exception:
        return "drawthings-mac"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=704)
    ap.add_argument("--frames", type=int, default=121)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="ramext_ltx.mp4")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--no-mila", action="store_true")
    ap.add_argument("--stage1-steps", type=int, default=None)
    ap.add_argument("--stage2-steps", type=int, default=None)
    ap.add_argument("--bf16", action="store_true", help="Use bfloat16 instead of float16")
    ap.add_argument("--image", type=str, default=None, help="Reference image for I2V conditioning")
    ap.add_argument("--audio", type=str, required=True, help="Input audio (>= clip length)")
    ap.add_argument("--audio-start", type=float, default=0.0)
    return ap.parse_args()


def main():
    args = parse_args()
    host = args.host or resolve_tb_host()
    print(f"[ramext] Remote: {host}:{args.port}", flush=True)

    # LoRAs
    loras = []
    for s in args.lora:
        if ":" in s and s.rsplit(":", 1)[-1].replace(".", "", 1).isdigit():
            p, sc = s.rsplit(":", 1)
            loras.append((str(Path(p).expanduser()), float(sc)))
        else:
            loras.append((str(Path(s).expanduser()), 1.0))

    # Purge local only
    subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)
    print("[ramext] Local purged", flush=True)

    # Pre-encode prompt
    embed_key = hashlib.sha1(args.prompt.encode()).hexdigest()[:12]
    if not (EMBED_CACHE / f"{embed_key}.safetensors").exists():
        print("[ramext] Encoding prompt with Gemma bf16...", flush=True)
        ret = subprocess.run([sys.executable, str(ROOT / "encode_gemma_streaming.py"), args.prompt])
        if ret.returncode != 0:
            raise SystemExit(f"Gemma encoding failed (exit {ret.returncode})")
        subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)
    print(f"[ramext] Embeddings: {embed_key}", flush=True)

    # Connect to remote
    remote = RemoteBlockClient(host, args.port)
    info = remote.get_info()
    remote_blocks = set(info["block_sizes"].keys())
    print(f"[ramext] Remote has blocks {sorted(remote_blocks)} ({len(remote_blocks)}/48)", flush=True)

    # Build pipeline
    from ltx_pipelines_mlx.a2vid_distilled import A2VidDistilledPipeline
    from ltx_core_mlx.loader.block_streaming import BlockStreamer, BlockLoraSource
    from ltx_core_mlx.loader import LTXV_LORA_BLOCK_PREFIX, LTXV_LORA_COMFY_RENAMING_MAP

    class _RAMExtPipeline(A2VidDistilledPipeline):
        def _load_text_encoder(self):
            pass

        def _encode_text(self, prompt, **kw):
            cached = EMBED_CACHE / f"{hashlib.sha1(prompt.encode()).hexdigest()[:12]}.safetensors"
            d = mx.load(str(cached))
            self._cached_embeds = d
            return d["video"], d["audio"]

    pipe = _RAMExtPipeline(
        model_dir=str(MODEL_DIR),
        low_memory=True,
        low_ram_streaming=True,
    )
    pipe.load()
    print(f"[ramext] Pipeline loaded, MLX: {mx.get_active_memory() / 2**30:.1f} GB", flush=True)

    # Attach LoRAs
    lora_sources = list(object.__getattribute__(pipe.dit, "_lora_sources"))
    if loras:
        for lp, strength in loras:
            lora_sources.append(BlockLoraSource(
                lp, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                strength=strength, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
            ))
        object.__setattr__(pipe.dit, "_lora_sources", lora_sources)

    # Async pre-fetch: background thread loads remote blocks into streamer's
    # weight dict while inference runs. First step uses SSD for all blocks,
    # subsequent steps find remote blocks already in RAM.
    streamer = object.__getattribute__(pipe.dit, "_streamer")
    CKPT_BLOCK_PREFIX = "model.diffusion_model.transformer_blocks."

    # Use fp16 compute for ~19% faster matmuls on M1 Pro
    compute_dtype = mx.bfloat16
    pipe.dit.set_compute_dtype(compute_dtype)
    print(f"[ramext] Compute dtype: {compute_dtype}", flush=True)

    import threading
    prefetch_done = threading.Event()
    prefetch_count = [0]

    def _prefetch_worker():
        for idx in sorted(remote_blocks):
            block_weights = remote.get_block(idx)
            if block_weights is not None:
                for param, arr in block_weights.items():
                    full_key = f"{CKPT_BLOCK_PREFIX}{idx}.{param}"
                    streamer._weights[full_key] = arr
                prefetch_count[0] += 1
        prefetch_done.set()
        print(f"\n[ramext] Prefetch complete: {prefetch_count[0]} blocks in RAM", flush=True)

    prefetch_thread = threading.Thread(target=_prefetch_worker, daemon=True)
    prefetch_thread.start()
    print(f"[ramext] Prefetch started in background ({len(remote_blocks)} blocks)", flush=True)

    # Generate
    out_path = os.path.expanduser(args.out)
    print(f"[ramext] Generating: {args.frames}f {args.height}x{args.width}, seed={args.seed}", flush=True)

    t0 = time.time()
    gen_kwargs = dict(
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        frame_rate=args.fps,
        seed=args.seed,
    )
    if args.stage1_steps is not None:
        gen_kwargs["stage1_steps"] = args.stage1_steps
    if args.stage2_steps is not None:
        gen_kwargs["stage2_steps"] = args.stage2_steps
    if args.image is not None:
        gen_kwargs["image"] = str(Path(args.image).expanduser())
    gen_kwargs.pop("num_frames"); gen_kwargs.pop("frame_rate")
    pipe.generate_and_save(output_path=out_path, audio_path=str(Path(args.audio).expanduser()),
                           num_frames=args.frames, frame_rate=args.fps,
                           audio_start_time=args.audio_start, **gen_kwargs)
    remote.close()
    total = time.time() - t0
    print(f"\n[ramext] Done in {total:.1f}s — {out_path}", flush=True)


if __name__ == "__main__":
    main()
