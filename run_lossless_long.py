"""generate_long_ltx25.py with ALL transformer weights held in RAM, losslessly compressed, across both Macs.

Blocks [0, split) are compressed in THIS Mac's RAM and decoded on its GPU when the block streamer binds them; blocks
[split, 47] are compressed in the SECOND Mac's RAM (block_lossless_server.py), decoded on its GPU and sent over
Thunderbolt. All compute stays here. The weights are read from SSD once, at start-up, to fill the RAM; no SSD reads
while generating. Decoded weights are bit-identical to the originals, LoRA fusion/casting is the streamer's own.
    python3.11 run_lossless_long.py [--split 33] -- <generate_long_ltx25.py args>
"""
import argparse, os, runpy, socket, subprocess, sys, time
SPLIT_DIR = os.path.expanduser("~/ltxv-duo/ltx25_split")
sys.path.insert(0, SPLIT_DIR)
ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument("--split", type=int, default=33, help="first block held by the second Mac")
ap.add_argument("--host", default="drawthings-mac")
ap.add_argument("--port", type=int, default=9852)
ap.add_argument("--pack", default="e378b7e1b50fcb1795fce74219b40bb0b1ede1e2")
args, rest = ap.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]

ip = next(l.split()[1] for l in subprocess.run(["ssh", "-G", args.host], capture_output=True, text=True).stdout.splitlines()
          if l.startswith("hostname "))
subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, "pkill -f block_lossless_server.py; pkill -f block_dir_server.py; sudo -n purge"])
srv = subprocess.Popen(["ssh", "-o", "BatchMode=yes", args.host,
                        f"cd ~/ltx25-split && PYTHONPATH=. exec venv/bin/python -u block_lossless_server.py "
                        f"--dir ~/ltx25-split/blocks/{args.pack}/transformer-distilled --first {args.split} --last 47 "
                        f"--bind {ip} --port {args.port}"])
t0 = time.time()
while True:  # the server listens once every block is compressed in its RAM
    try:
        socket.create_connection((ip, args.port), timeout=2).close(); break
    except OSError:
        if srv.poll() is not None or time.time() - t0 > 900:
            sys.exit("second Mac server did not come up")
        time.sleep(3)
print(f"[lossless] second Mac ready after {time.time() - t0:.0f}s", file=sys.stderr, flush=True)

import mlx.core as mx  # noqa: E402
import lossless_bf16 as L  # noqa: E402
from block_server_stream import RemoteBlockLoader  # noqa: E402
from ltx_core_mlx.loader.block_streaming import BlockStreamer  # noqa: E402

loader = RemoteBlockLoader(ip, args.port)
LOCAL = {}  # (ckpt, idx) -> [(name, kind, payload)]
st = {"dec_s": 0.0, "dec_n": 0, "rem_s": 0.0, "rem_n": 0, "enc_s": 0.0}

def bind(self, block, idx, evict_previous=None, lora_sources=None, cast_dtype=None):
    if evict_previous is not None and evict_previous in self._block_key_map:
        for full_key, _ in self._block_key_map[evict_previous]:
            self._weights.pop(full_key, None)
    if idx >= args.split:
        t = time.time()
        weights = loader.load_block(idx)  # decoded on the second Mac's GPU, sent over Thunderbolt
        mx.eval([v for _, v in weights])
        st["rem_s"] += time.time() - t; st["rem_n"] += 1
    else:
        key = (str(self._weight_paths[0]), idx)
        if key not in LOCAL:  # first use: read once from the SSD mapping, keep only the compressed form in RAM
            t = time.time()
            if self._block_key_map[idx][0][0] not in self._weights:
                self._weights = self._reload_dict()
            ent = []
            for full_key, name in self._block_key_map[idx]:
                w = self._weights[full_key]
                ent.append((name, "enc", L.to_mx(L.encode(w))) if w.dtype == mx.bfloat16 else (name, "raw", w * mx.ones((), w.dtype)))
            mx.eval([p for _, k, p in ent if k == "raw"] + [x for _, k, p in ent if k == "enc" for x in p.values()])
            LOCAL[key] = ent
            st["enc_s"] += time.time() - t
        t = time.time()
        weights = [(n, L.decode(p) if k == "enc" else p) for n, k, p in LOCAL[key]]
        mx.eval([v for _, v in weights])
        st["dec_s"] += time.time() - t; st["dec_n"] += 1
    fused = [s for s in lora_sources or [] if s.fuse]
    unfused = [s for s in lora_sources or [] if not s.fuse]
    if fused:
        weights = self._fuse_lora_into_block(weights, idx, fused)
    if unfused:
        weights = weights + self._lora_factors_for_block(block, idx, unfused)
    if cast_dtype is not None:
        prefixes = tuple(f"{n}." for n, _ in block.compute_modules())
        floats = (mx.float16, mx.bfloat16, mx.float32)
        weights = [(n, w.astype(cast_dtype) if n.startswith(prefixes) and w.dtype in floats else w) for n, w in weights]
    block.load_weights(weights, strict=True)

BlockStreamer.bind = bind
sys.argv = ["generate_long_ltx25.py", *rest]
try:
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "generate_long_ltx25.py"), run_name="__main__")
finally:
    print(f"[lossless] local: {st['dec_n']} decodes {st['dec_s']:.0f}s (+{st['enc_s']:.0f}s first-use encode); remote: "
          f"{st['rem_n']} blocks {st['rem_s']:.0f}s; local blocks held compressed: {len(LOCAL)}", file=sys.stderr, flush=True)
    srv.terminate()
    subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, "pkill -f block_lossless_server.py"])
