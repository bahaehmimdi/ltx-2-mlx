"""generate_long_ltx25.py with ALL transformer weights held in RAM, losslessly compressed (Huffman), across both Macs.

Blocks [0, split) are compressed in THIS Mac's RAM and decoded on its GPU when the block streamer binds them; blocks
[split, 47] are compressed in the SECOND Mac's RAM (block_huff_server.py), decoded on its GPU and sent over
Thunderbolt. All compute stays here. The weights are read from SSD once, at start-up, to fill the RAM; no SSD reads
while generating. Decoded weights are bit-identical to the originals, LoRA fusion/casting is the streamer's own.
    python3.11 run_lossless_long.py [--split 33] -- <generate_long_ltx25.py args>
"""
import argparse, os, runpy, socket, subprocess, sys, time
SPLIT_DIR = os.path.expanduser("~/ltxv-duo/ltx25_split")
if not os.path.isdir(SPLIT_DIR): SPLIT_DIR = os.path.expanduser("~/ltx25-split")  # the 16 GB Mac keeps huff_store.py there
sys.path.insert(0, SPLIT_DIR)
ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument("--ssd-from", type=int, default=None, help="blocks from this index are read from THIS Mac's SSD (original bf16 safetensors, read-only, next block prefetched during compute): no link hop, no write")
ap.add_argument("--purge-step", action="store_true", help="sudo -n purge at the start of every forward (block 0): frees file cache before the GPU working set jumps at the stage-2 transition")
ap.add_argument("--solo", action="store_true", help="autonomous Mac: no second Mac, every block is read from THIS Mac's SSD (original bf16 safetensors, read-only, next block read ahead while this one computes)")
ap.add_argument("--huff-local", default=None, help="with --solo --ssd-from N: blocks [0,N) are lossless-compressed files in this directory on THIS Mac's SSD (block_i.huff.pkl, read-only, next one read ahead), decoded on the GPU; blocks [N,47] come from this Mac's block files (transformer-distilled-blocks/)")
ap.add_argument("--split", type=int, default=33, help="first block held by the second Mac")
ap.add_argument("--host", default="drawthings-mac")
ap.add_argument("--port", type=int, default=9852)
ap.add_argument("--pack", default="e378b7e1b50fcb1795fce74219b40bb0b1ede1e2")
args, rest = ap.parse_known_args()
if args.solo:
    args.split = 0
    if args.ssd_from is None: args.ssd_from = 0
if rest and rest[0] == "--":
    rest = rest[1:]

ip = None if args.solo else next(l.split()[1] for l in subprocess.run(["ssh", "-G", args.host], capture_output=True, text=True).stdout.splitlines()
          if l.startswith("hostname "))
srv = None
if not args.solo:
  subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, "pkill -f block_huff_server.py; pkill -f block_dir_server.py; sudo -n purge"])
  srv = subprocess.Popen(["ssh", "-o", "BatchMode=yes", args.host,
                          f"cd ~/ltx25-split && PYTHONPATH=. exec venv/bin/python -u block_huff_server.py "
                          f"--dir ~/ltx25-split/huff --first {args.split} --last {(args.ssd_from if args.ssd_from is not None else 48) - 1} "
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
import huff_store as HS  # noqa: E402
import pickle  # noqa: E402
from block_server_stream import RemoteBlockLoader  # noqa: E402
from ltx_core_mlx.loader.block_streaming import BlockStreamer  # noqa: E402

import resource, json as _json, struct as _struct, threading as _th
def mem(tag):
    print(f"[mem] {tag}: MLX active {mx.get_active_memory() / 2**30:.2f} GB, cache {mx.get_cache_memory() / 2**30:.2f} GB, "
          f"RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GB (peak)", file=sys.stderr, flush=True)
mx.set_cache_limit(1 << 30)
loader = RemoteBlockLoader(ip, args.port) if not args.solo else None
loader2 = RemoteBlockLoader(ip, args.port) if not args.solo else None  # second socket: receives the NEXT remote block while this one computes (network only, no MLX in the thread)
REMOTE_END = args.ssd_from if args.ssd_from is not None else 48
_PF, _PFT = {}, {}
def _prefetch(i):
    if args.solo or i in _PFT or not (args.split <= i < REMOTE_END): return
    def w():
        try: _PF[i] = ("ok", loader2.fetch(i))
        except Exception as e: _PF[i] = ("err", e)
    _PFT[i] = _th.Thread(target=w, daemon=True); _PFT[i].start()
_HB, _HBT = {}, {}
def _huff_ahead(i):
    if not args.huff_local or i in _HBT or not (0 <= i < args.ssd_from): return
    def w():
        with open(os.path.join(os.path.expanduser(args.huff_local), f"block_{i}.huff.pkl"), "rb") as f: _HB[i] = f.read()  # bytes only, no MLX in the thread
    _HBT[i] = _th.Thread(target=w, daemon=True); _HBT[i].start()
LOCAL = {}  # idx -> [(name, kind, payload)] compressed, in this Mac's RAM
st = {"ssd_s": 0.0, "ssd_n": 0, "dec_s": 0.0, "dec_n": 0, "rem_s": 0.0, "rem_n": 0, "enc_s": 0.0}
_t = time.time()
for _i in range(args.split):
    blob = subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, f"cat ~/ltx25-split/huff/block_{_i}.huff.pkl"],
                          capture_output=True, check=True).stdout
    _, LOCAL[_i] = HS.from_blob(blob)
    del blob
    mx.clear_cache()
mem("after fill")
print(f"[huff] blocks 0-{args.split - 1} compressed in this Mac's RAM: {sum(HS.nbytes(e) for e in LOCAL.values()) / 2**30:.2f} GB "
      f"({time.time() - _t:.0f}s)", file=sys.stderr, flush=True)

_OFFS = {}  # block idx -> [(path, start, end)] byte ranges in the safetensors (for read-ahead)
def _offsets(streamer):
    for path in streamer._weight_paths:
        with open(path, "rb") as f:
            n = _struct.unpack("<Q", f.read(8))[0]; hdr = _json.loads(f.read(n))
        for fk, pn in [x for v in streamer._block_key_map.values() for x in v]:
            if fk in hdr:
                i = int(fk[len(streamer._block_prefix):].split(".")[0])
                a, b = hdr[fk]["data_offsets"]; _OFFS.setdefault(i, []).append((path, 8 + n + a, 8 + n + b))
def _readahead(idx):
    def run():
        for path, a, b in _OFFS.get(idx, []):
            fd = os.open(path, os.O_RDONLY)
            try:
                while a < b:
                    c = os.pread(fd, min(32 << 20, b - a), a); a += len(c) or (b - a)
            finally:
                os.close(fd)
    _th.Thread(target=run, daemon=True).start()

def bind(self, block, idx, evict_previous=None, lora_sources=None, cast_dtype=None):
    if args.purge_step and idx == 0:
        mx.clear_cache(); subprocess.run(["sudo", "-n", "purge"], capture_output=True)
    _huff_ahead(idx + 1)
    _prefetch(idx + 1)  # next remote block travels while this one is bound and computed
    if args.ssd_from is not None:
        if not _OFFS: _offsets(self)
        if idx + 1 >= args.ssd_from and idx + 1 <= 47: _readahead(idx + 1)  # next SSD block is read while this one computes
    if evict_previous is not None and evict_previous in self._block_key_map:
        for full_key, _ in self._block_key_map[evict_previous]:
            self._weights.pop(full_key, None)
    if args.ssd_from is not None and idx >= args.ssd_from:
        t = time.time()
        if self._block_key_map[idx][0][0] not in self._weights:
            self._weights = self._reload_dict()
        weights = [(pn, self._weights[fk]) for fk, pn in self._block_key_map[idx]]
        mx.eval([w for _, w in weights])
        st["ssd_s"] += time.time() - t; st["ssd_n"] += 1
    elif args.huff_local and idx < args.ssd_from:
        t = time.time()
        _huff_ahead(idx); _HBT.pop(idx).join(); blob = _HB.pop(idx)
        _, ent = HS.from_blob(blob); del blob
        weights = []
        for n, k, p in ent:
            w = HS.decode_entry(k, p); mx.eval(w); weights.append((n, w))
        del ent; mx.clear_cache()
        st["dec_s"] += time.time() - t; st["dec_n"] += 1
    elif idx >= args.split:
        t = time.time()
        if idx in _PFT:  # already received (or arriving) in the background
            _PFT.pop(idx).join(); kind, buf = _PF.pop(idx)
            weights = loader.parse(idx, buf) if kind == "ok" else loader.load_block(idx)
            del buf
        else:
            weights = loader.load_block(idx)  # decoded on the second Mac's GPU, sent over Thunderbolt
        mx.eval([v for _, v in weights])
        st["rem_s"] += time.time() - t; st["rem_n"] += 1
    else:
        t = time.time()
        weights = []
        for n, k, p in LOCAL[idx]:  # one tensor at a time: decoding a whole block in one graph piles up GBs of temporaries
            w = HS.decode_entry(k, p)
            mx.eval(w)
            weights.append((n, w))
        mx.clear_cache()
        st["dec_s"] += time.time() - t; st["dec_n"] += 1
    if st["dec_n"] + st["rem_n"] in (1, 40, 200): mem(f"bind #{st['dec_n'] + st['rem_n']}")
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

if args.huff_local:  # the SSD block dir only has [ssd_from, 47]: declare the others (same parameter names) so block_count is 48
    _bs_init0 = BlockStreamer.__init__
    def _bs_init_all(self, weight_paths, block_prefix):
        import glob as _g
        wp = [weight_paths] if isinstance(weight_paths, (str, os.PathLike)) else list(weight_paths)
        extra = sorted(_g.glob(os.path.join(os.path.dirname(str(wp[0])), os.path.splitext(os.path.basename(str(wp[0])))[0] + "-blocks", "block_*.safetensors")))
        _bs_init0(self, wp + [x for x in extra if x not in map(str, wp)], block_prefix)
        lo = min(self._block_key_map); tpl = self._block_key_map[lo]
        for j in range(0, lo):
            self._block_key_map[j] = [(fk.replace(f"{block_prefix}{lo}.", f"{block_prefix}{j}."), pn) for fk, pn in tpl]
    BlockStreamer.__init__ = _bs_init_all
BlockStreamer.bind = bind
sys.argv = ["generate_long_ltx25.py", *rest]
try:
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "generate_long_ltx25.py"), run_name="__main__")
finally:
    print(f"[lossless] local: {st['dec_n']} decodes {st['dec_s']:.0f}s ; remote: "
          f"{st['rem_n']} blocks {st['rem_s']:.0f}s; ssd: {st['ssd_n']} blocks {st['ssd_s']:.0f}s; local blocks held compressed: {len(LOCAL)}", file=sys.stderr, flush=True)
    if srv is not None:
        srv.terminate()
        subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, "pkill -f block_huff_server.py"])
