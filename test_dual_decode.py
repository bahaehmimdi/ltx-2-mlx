#!/usr/bin/env python3.11
"""Test: generate max quality LTX-2.5 video, decode with both TAEHV and full VAE, save both.

Uses two-Mac split (blocks 36-47 on remote), 1920x1056, 57 frames, 8+3 steps.
Outputs:
  gen/dual_test/  full_vae_<stamp>.mp4   — full conv VAE decode (reference quality)
                  taehv_<stamp>.mp4      — TAEHV tiny decoder (preview quality)
                  latent_<stamp>.safetensors — raw latents for later re-decode
"""
import os, sys, time
from pathlib import Path

os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
os.environ.setdefault("LTX2_VAE_DECODE_BUDGET_GB", "0.15")

import mlx.core as mx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

SPLIT_DIR = Path.home() / "ltxv-duo" / "ltx25_split"
sys.path.insert(0, str(SPLIT_DIR))

OUTDIR = ROOT / "gen" / "dual_test"
OUTDIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]

PROMPT = "a cinematic wide shot of a majestic mountain landscape at golden hour, dramatic clouds rolling over snow-capped peaks, warm light casting long shadows across alpine meadows, 4k, photorealistic, detailed textures"
WIDTH, HEIGHT, FRAMES = 1920, 1024, 57
FPS, SEED = 24.0, 42
S1_STEPS, S2_STEPS = 8, 3
SPLIT, LAST = 36, 47
TAEHV_DECODE = "--no-taehv" not in sys.argv  # pass --no-taehv to skip tiny decoder output

stamp = time.strftime("%Y%m%d_%H%M%S")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_split():
    import subprocess, tempfile
    import remote_range

    # Resolve TB IPs
    r = subprocess.run(["ssh", "-G", "drawthings-mac"], capture_output=True, text=True, timeout=5)
    remote_ip = None
    for line in r.stdout.splitlines():
        if line.lower().startswith("hostname"):
            remote_ip = line.split()[1]
            break
    r2 = subprocess.run(["route", "-n", "get", remote_ip], capture_output=True, text=True, timeout=5)
    iface = None
    for line in r2.stdout.splitlines():
        if "interface:" in line:
            iface = line.split(":")[1].strip()
    r3 = subprocess.run(["ifconfig", iface], capture_output=True, text=True, timeout=5)
    local_ip = None
    for line in r3.stdout.splitlines():
        if "inet " in line:
            local_ip = line.strip().split()[1]

    log(f"TB: local={local_ip} remote={remote_ip}")

    # File server
    pointer = tempfile.NamedTemporaryFile("w", suffix=".ckpt", delete=False).name
    ckpt = os.path.join(str(MODEL_DIR), "transformer-distilled.safetensors")
    with open(pointer, "w") as f:
        f.write(ckpt)

    fs = subprocess.Popen(
        [sys.executable, "-u", str(SPLIT_DIR / "block_file_server_ltx.py"),
         "--bind", local_ip, "--port", "9851", "--model-pointer", pointer],
        stdout=sys.stderr, stderr=subprocess.STDOUT)
    time.sleep(1.5)

    def on_ckpt(path):
        with open(pointer + ".tmp", "w") as f:
            f.write(path)
        os.replace(pointer + ".tmp", pointer)

    on_ckpt(ckpt)
    state = remote_range.install(
        split=SPLIT, last=LAST, host="drawthings-mac", host2=None,
        file_server_host=local_ip, file_server_port=9851,
        on_ckpt=on_ckpt, disk_only=False)
    log(f"Split installed: blocks {SPLIT}-{LAST} on remote")
    return state, fs


def main():
    log("=" * 60)
    log("LTX-2.5 Dual Decode Test")
    log(f"Prompt: {PROMPT[:60]}...")
    log(f"{WIDTH}x{HEIGHT}, {FRAMES}f, {FPS}fps, seed={SEED}, steps={S1_STEPS}+{S2_STEPS}")
    log("=" * 60)

    # Setup two-Mac split
    state, fs = setup_split()

    # Build pipeline
    from ltx_pipelines_mlx.distilled import DistilledPipeline
    from ltx25_common import pre_encode

    class _P(DistilledPipeline):
        _emb = {}
        def _load_text_encoder(self): pass
        def _encode_text(self, p, **kw): return self._emb[p]
        def load(self):
            super().load()
            self.dit.set_compute_dtype(mx.bfloat16)

    pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True)

    # Encode prompt
    log("Encoding prompt with Gemma 4...")
    t0 = time.time()
    pre_encode(pipe, [PROMPT])
    log(f"Prompt encoded in {time.time()-t0:.1f}s")

    # Generate
    log("Generating (two-stage)...")
    t_gen = time.time()
    video, audio, stage1 = pipe.generate_two_stage(
        prompt=PROMPT,
        height=HEIGHT, width=WIDTH,
        num_frames=FRAMES,
        frame_rate=FPS,
        seed=SEED,
        stage1_steps=S1_STEPS,
        stage2_steps=S2_STEPS,
        return_stage1=True,
    )
    dt_gen = time.time() - t_gen
    log(f"Generation done in {dt_gen:.1f}s — video latent: {list(video.shape)}")

    # Save latents
    latent_path = str(OUTDIR / f"latent_{stamp}.safetensors")
    mx.save_safetensors(latent_path, {"video": video, "audio": audio})
    log(f"Latents saved: {latent_path} ({os.path.getsize(latent_path)/1e6:.1f} MB)")

    # --- TAEHV decode (optional) ---
    taehv_path = None
    dt_taehv = 0
    if TAEHV_DECODE:
        log("Decoding with TAEHV tiny decoder...")
        from taehv_mlx import TinyDecoder
        tiny = TinyDecoder(str(ROOT / "weights" / "taeltx2_3.pth"))
        t_taehv = time.time()
        frames_tiny = tiny.decode(video)
        mx.eval(frames_tiny)
        dt_taehv = time.time() - t_taehv
        log(f"TAEHV decode: {dt_taehv:.3f}s — {frames_tiny.shape[1]} frames, shape={list(frames_tiny.shape)}")

        import numpy as np
        import subprocess as _sp
        frames_np = np.array(frames_tiny[0] * 255).clip(0, 255).astype(np.uint8)
        taehv_path = str(OUTDIR / f"taehv_{stamp}.mp4")
        T, C, H, W = frames_np.shape
        log(f"TAEHV frames: {T}x{H}x{W}")

        ffmpeg = _sp.Popen(
            ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
             "-pix_fmt", "yuv420p", taehv_path],
            stdin=_sp.PIPE, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
        for i in range(T):
            frame_hwc = frames_np[i].transpose(1, 2, 0)
            ffmpeg.stdin.write(frame_hwc.tobytes())
        ffmpeg.stdin.close()
        ffmpeg.wait()
        log(f"TAEHV video saved: {taehv_path}")

        del frames_tiny, frames_np, tiny
        mx.clear_cache()
    else:
        log("TAEHV decode skipped (--no-taehv)")

    # --- Full VAE decode ---
    log("Decoding with full conv VAE...")
    full_path = str(OUTDIR / f"full_vae_{stamp}.mp4")
    t_vae = time.time()
    pipe._decode_and_save_video(video, audio, full_path, frame_rate=FPS, seed=SEED)
    dt_vae = time.time() - t_vae
    log(f"Full VAE decode + save: {dt_vae:.1f}s")

    # Summary
    log("=" * 60)
    log("RESULTS:")
    log(f"  Full VAE : {full_path}")
    log(f"  TAEHV    : {taehv_path}")
    log(f"  Latents  : {latent_path}")
    log(f"  Timings  : gen={dt_gen:.1f}s  taehv={dt_taehv:.3f}s  vae={dt_vae:.1f}s")
    log(f"  Total    : {time.time()-t0:.1f}s")
    log("=" * 60)

    # Cleanup
    for k in ("remote", "remote1", "remote2"):
        if k in state:
            state[k].close()
    fs.terminate()


if __name__ == "__main__":
    main()
