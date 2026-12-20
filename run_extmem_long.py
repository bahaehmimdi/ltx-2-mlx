"""generate_long_ltx25.py with ALL compute on this Mac; the second Mac is only a weight server (memory extension).

Blocks FIRST..47 of the distilled transformer live on the remote SSD (shipped by ship_blocks_ssd.py) and are pulled
over Thunderbolt each time the block streamer binds them; blocks 0..FIRST-1 stay on this Mac's SSD.
    python3.11 run_extmem_long.py [--first 24] -- <generate_long_ltx25.py args>
"""
import argparse, os, runpy, subprocess, sys, time
SPLIT_DIR = os.path.expanduser("~/ltxv-duo/ltx25_split")
sys.path.insert(0, SPLIT_DIR)
ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument("--first", type=int, default=24)
ap.add_argument("--host", default="drawthings-mac")
ap.add_argument("--port", type=int, default=9852)
ap.add_argument("--ram-blocks", type=int, default=9, help="blocks the remote keeps in its RAM")
ap.add_argument("--pack", default="e378b7e1b50fcb1795fce74219b40bb0b1ede1e2")
args, rest = ap.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]

ip = next(l.split()[1] for l in subprocess.run(["ssh", "-G", args.host], capture_output=True, text=True).stdout.splitlines()
          if l.startswith("hostname "))
srv = subprocess.Popen(["ssh", "-o", "BatchMode=yes", args.host,
                        f"cd ~/ltx25-split && exec python3 -u block_dir_server.py --dir ~/ltx25-split/blocks/{args.pack}/transformer-distilled --bind {ip} --port {args.port} --ram-blocks {args.ram_blocks}"])
time.sleep(4)

import mlx.core as mx  # noqa: E402
from block_server_stream import RemoteBlockLoader  # noqa: E402
from ltx_core_mlx.loader.block_streaming import BlockStreamer  # noqa: E402

loader = RemoteBlockLoader(ip, args.port)
orig_bind = BlockStreamer.bind
stats = {"n": 0, "s": 0.0, "gb": 0.0}

def bind(self, block, idx, evict_previous=None, lora_sources=None, cast_dtype=None):
    if idx < args.first:
        return orig_bind(self, block, idx, evict_previous=evict_previous, lora_sources=lora_sources, cast_dtype=cast_dtype)
    if evict_previous is not None and evict_previous in self._block_key_map:
        for full_key, _ in self._block_key_map[evict_previous]:
            self._weights.pop(full_key, None)
    t = time.time()
    weights = loader.load_block(idx)  # [(param_name, array)] pulled from the remote SSD over Thunderbolt
    mx.eval([v for _, v in weights])
    stats["n"] += 1; stats["s"] += time.time() - t; stats["gb"] += sum(v.nbytes for _, v in weights) / 2**30
    fused = [s for s in lora_sources or [] if s.fuse]
    unfused = [s for s in lora_sources or [] if not s.fuse]
    if fused:
        weights = self._fuse_lora_into_block(weights, idx, fused)
    if unfused:
        weights = weights + self._lora_factors_for_block(block, idx, unfused)
    if cast_dtype is not None:
        prefixes = tuple(f"{name}." for name, _ in block.compute_modules())
        floats = (mx.float16, mx.bfloat16, mx.float32)
        weights = [(n, w.astype(cast_dtype) if n.startswith(prefixes) and w.dtype in floats else w) for n, w in weights]
    block.load_weights(weights, strict=True)

BlockStreamer.bind = bind
sys.argv = ["generate_long_ltx25.py", *rest]
try:
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "generate_long_ltx25.py"), run_name="__main__")
finally:
    print(f"[extmem] {stats['n']} blocks pulled from the remote, {stats['gb']:.1f} GB in {stats['s']:.0f}s "
          f"({stats['gb'] / max(stats['s'], 1e-9):.2f} GB/s)", file=sys.stderr, flush=True)
    srv.terminate()
    subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, "pkill -f block_dir_server.py"])
