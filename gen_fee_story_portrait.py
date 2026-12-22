#!/usr/bin/env python3.11
"""2-minute fee story in portrait (960x1728), two-Mac split, hand-fix prompts.
Runs generate_long_ltx25.py in-process after installing the split monkey-patch."""
import os, sys, subprocess, tempfile, time
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"

ROOT = Path(__file__).resolve().parent
SPLIT_DIR = Path.home() / "ltxv-duo/ltx25_split"
sys.path.insert(0, str(SPLIT_DIR))

os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
os.environ["LTX2_VAE_DECODE_BUDGET_GB"] = "100"  # temporal-only

MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
os.environ["LTX25_MODEL_DIR"] = str(MODEL_DIR)

SPLIT, LAST = 36, 47
PROMPT_DIR = ROOT / "gen/fee_story_portrait/prompts"
WORK_DIR = ROOT / "gen/fee_story_portrait/work"
OUT = ROOT / "gen/fee_story_portrait/fee_story_portrait_2min.mp4"
FEE_LORA = str(Path.home() / "outputs/fee/lora/ohwxfee_02000.safetensors")
MOTION_LORA = str(Path.home() / "Documents/mvmt_ltx_25_500.safetensors")
ANCHOR = str(Path.home() / "outputs/fee/test/fee_lora_hq.mp4")


def resolve_tb():
    r = subprocess.run(["ssh", "-G", "drawthings-mac"], capture_output=True, text=True, timeout=5)
    remote_ip = None
    for line in r.stdout.splitlines():
        if line.lower().startswith("hostname"):
            remote_ip = line.split()[1]; break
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
    return local_ip, remote_ip


def setup_split():
    import remote_range
    local_ip, remote_ip = resolve_tb()
    print(f"[split] TB: local={local_ip} remote={remote_ip}", flush=True)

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
    print(f"[split] blocks {SPLIT}-{LAST} on remote", flush=True)
    return state, fs


def patch_temporal_only():
    from ltx_core_mlx.model.video_vae.video_vae import TilingConfig, TemporalTilingConfig
    import ltx_core_mlx.model.video_vae.video_vae as vae_mod
    def _temporal_only(latent_shape, frame_rate=24.0, budget_bytes=None):
        tc = TemporalTilingConfig(tile_size_in_frames=16, tile_overlap_in_frames=8)
        return TilingConfig(temporal_config=tc)
    vae_mod._compute_decode_tiling = _temporal_only


if __name__ == "__main__":
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    print("[fee-story] Setting up two-Mac split...", flush=True)
    state, fs = setup_split()
    patch_temporal_only()

    prompts = sorted(PROMPT_DIR.glob("p*.txt"))
    print(f"[fee-story] {len(prompts)} prompt files, 24 chunks x 5s = 120s", flush=True)
    print(f"  H=1728 W=960 steps=8+3 carry=8", flush=True)
    print(f"  LoRAs: fee + motion", flush=True)
    print(f"  Anchor: {ANCHOR}", flush=True)
    print(f"  Output: {OUT}", flush=True)

    # Build sys.argv for generate_long_ltx25.py
    argv = [
        str(ROOT / "generate_long_ltx25.py"),
        "--seconds", "120",
        "--chunk-frames", "120",
        "--carry", "8",
        "--height", "1728", "--width", "960",
        "--stage1-steps", "8", "--stage2-steps", "3",
        "--lora", FEE_LORA,
        "--lora", MOTION_LORA,
        "--anchor", ANCHOR,
        "--end-anchor", ANCHOR,
        "--seed", "7",
        "--work-dir", str(WORK_DIR),
        "--out", str(OUT),
    ]
    for p in prompts:
        argv.extend(["--prompt-file", str(p)])

    sys.argv = argv

    # Run in-process so the split monkey-patch is active
    print("[fee-story] exec generate_long_ltx25.py ...", flush=True)
    try:
        exec(compile(open(str(ROOT / "generate_long_ltx25.py")).read(),
                      str(ROOT / "generate_long_ltx25.py"), "exec"),
             {"__name__": "__main__", "__file__": str(ROOT / "generate_long_ltx25.py")})
    finally:
        fs.terminate()
