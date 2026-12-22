#!/usr/bin/env python3.11
"""Generate fee portrait video: LoRA + two-Mac split + temporal-only VAE decode.

Portrait 704x1280, 121 frames (~5s), fee LoRA ohwxfee_02000, 8+3 steps.
Outputs both TAEHV preview and full VAE (temporal-only, zero spatial grid).
"""
import os, sys, time
from pathlib import Path

os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
os.environ.setdefault("LTX2_VAE_DECODE_BUDGET_GB", "100")  # force temporal-only

import mlx.core as mx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

SPLIT_DIR = Path.home() / "ltxv-duo" / "ltx25_split"
sys.path.insert(0, str(SPLIT_DIR))

OUTDIR = ROOT / "gen" / "fee_portrait"
OUTDIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
LORA_PATH = Path.home() / "outputs/fee/lora/ohwxfee_02000.safetensors"
MOTION_LORA = Path.home() / "Documents/mvmt_ltx_25_500.safetensors"

PROMPT = (
    "Ohwxfee, a beautiful young fairy woman with long, intricately braided brown hair adorned with delicate flowers. "
    "She wears an elegant dress crafted from natural leaves and petals, with large, iridescent, softly glowing fairy wings. "
    "She stands in a magical enchanted forest at twilight, surrounded by floating fireflies and shimmering magical particles. "
    "In a portrait shot, she gently sways naturally, maintaining a warm, friendly smile as she looks directly into the camera "
    "and says clearly: 'Watch my story on TikTok!' "
    "As she speaks, golden sparkles and glowing blue magical particles gracefully swirl around her hands. "
    "Her delicate wings slowly flutter, radiating a beautiful ethereal glow. "
    "Tiny fireflies drift gently through the background, creating a dreamy, enchanting atmosphere. "
    "Soft cinematic fantasy lighting, subtle magical reflections, realistic skin texture, photorealistic facial details, "
    "natural expressions, and lifelike movements. Warm golden color grading with subtle mystical blue accents. "
    "One continuous shot, slow and smooth camera movement, shallow depth of field, beautifully blurred magical forest background. "
    "Maintain consistent facial features, hairstyle, body proportions, clothing, and character identity throughout the entire video. "
    "Style: Ultra-realistic cinematic fantasy film, 4K resolution, highly detailed textures, natural body movement, "
    "seamless animation, enchanting atmosphere."
)

WIDTH, HEIGHT, FRAMES = 960, 1728, 57
FPS, SEED = 24.0, 42
S1_STEPS, S2_STEPS = 8, 3
SPLIT, LAST = 36, 47

stamp = time.strftime("%Y%m%d_%H%M%S")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Monkey-patch tiling to temporal-only (no spatial grid)
def _patch_temporal_only():
    from ltx_core_mlx.model.video_vae.video_vae import TilingConfig, TemporalTilingConfig
    import ltx_core_mlx.model.video_vae.video_vae as vae_mod
    def _temporal_only(latent_shape, frame_rate=24.0, budget_bytes=None):
        tc = TemporalTilingConfig(tile_size_in_frames=16, tile_overlap_in_frames=8)
        return TilingConfig(temporal_config=tc)
    vae_mod._compute_decode_tiling = _temporal_only


def setup_split():
    import subprocess, tempfile
    import remote_range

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
    log("Fee Portrait — LoRA + Two-Mac + Temporal-Only VAE")
    log(f"Prompt: {PROMPT[:80]}...")
    log(f"{WIDTH}x{HEIGHT}, {FRAMES}f, {FPS}fps, seed={SEED}, steps={S1_STEPS}+{S2_STEPS}")
    log(f"LoRA: {LORA_PATH.name} + {MOTION_LORA.name}")
    log("=" * 60)

    _patch_temporal_only()

    state, fs = setup_split()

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
    pipe._pending_loras = [(str(LORA_PATH), 1.0), (str(MOTION_LORA), 1.0)]

    log("Encoding prompt with Gemma 4...")
    t0 = time.time()
    pre_encode(pipe, [PROMPT])
    log(f"Prompt encoded in {time.time()-t0:.1f}s")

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
    log(f"Latents saved: {latent_path}")

    # TAEHV preview (optional)
    if "--no-taehv" not in sys.argv:
        log("Decoding with TAEHV...")
        from taehv_mlx import TinyDecoder
        import numpy as np, subprocess
        tiny = TinyDecoder(str(ROOT / "weights" / "taeltx2_3.pth"))
        t_t = time.time()
        frames_tiny = tiny.decode(video)
        mx.eval(frames_tiny)
        log(f"TAEHV decode: {time.time()-t_t:.2f}s")

        taehv_path = str(OUTDIR / f"taehv_{stamp}.mp4")
        # Sharpen TAEHV in numpy: 3x3 unsharp mask per frame
        frames_f = np.array(frames_tiny[0].astype(mx.float32))  # (T, 3, H, W) [0,1]
        T, C, H, W = frames_f.shape
        from scipy.ndimage import uniform_filter
        for i in range(T):
            for c in range(C):
                blurred = uniform_filter(frames_f[i, c], size=5)
                frames_f[i, c] = frames_f[i, c] + 1.5 * (frames_f[i, c] - blurred)
        frames_np = np.clip(frames_f * 255, 0, 255).astype(np.uint8)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
             "-vf", "eq=contrast=1.1:brightness=0.02",
             "-c:v", "libx264", "-preset", "medium", "-crf", "16",
             "-pix_fmt", "yuv420p", taehv_path],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for i in range(T):
            ff.stdin.write(frames_np[i].transpose(1, 2, 0).tobytes())
        ff.stdin.close(); ff.wait()
        log(f"TAEHV saved (sharpened): {taehv_path}")
        del frames_tiny, frames_np, tiny
        mx.clear_cache()

    # Full VAE decode (temporal-only, zero spatial grid)
    log("Decoding with full conv VAE (temporal-only)...")
    full_path = str(OUTDIR / f"fee_portrait_{stamp}.mp4")
    t_vae = time.time()
    pipe._decode_and_save_video(video, audio, full_path, frame_rate=FPS, seed=SEED)
    dt_vae = time.time() - t_vae
    log(f"Full VAE decode: {dt_vae:.1f}s")

    log("=" * 60)
    log("RESULTS:")
    log(f"  Video  : {full_path}")
    log(f"  Latents: {latent_path}")
    log(f"  Timings: gen={dt_gen:.1f}s vae={dt_vae:.1f}s total={time.time()-t0:.1f}s")
    log("=" * 60)

    for k in ("remote", "remote1", "remote2"):
        if k in state:
            state[k].close()
    fs.terminate()


if __name__ == "__main__":
    main()
