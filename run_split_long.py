"""generate_long_ltx25.py with transformer blocks [split..last] run on the second Mac (memory extension).

Blocks are streamed from this Mac's file server over Thunderbolt (no copy on the remote SSD).
    python3.11 run_split_long.py --split 36 [--check] -- <generate_long_ltx25.py args>
"""
import argparse, os, runpy, subprocess, sys, tempfile, time
SPLIT_DIR = os.path.expanduser("~/ltxv-duo/ltx25_split")
sys.path.insert(0, SPLIT_DIR)
import remote_range  # noqa: E402

ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument("--split", type=int, default=36)
ap.add_argument("--last", type=int, default=47)
ap.add_argument("--host", default="drawthings-mac")
ap.add_argument("--fs-host", required=True, help="this Mac's IP on the Thunderbolt link, as seen from the remote")
ap.add_argument("--fs-port", type=int, default=9851)
ap.add_argument("--model", default=os.path.expanduser("~/.cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots/e378b7e1b50fcb1795fce74219b40bb0b1ede1e2"))
ap.add_argument("--check", action="store_true")
args, rest = ap.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]
if args.check:
    os.environ["LTX25_SPLIT_CHECK"] = "1"
pointer = tempfile.NamedTemporaryFile("w", suffix=".ckpt", delete=False).name
last = [None]
def on_ckpt(path):
    if path != last[0]:
        with open(pointer + ".tmp", "w") as f: f.write(path)
        os.replace(pointer + ".tmp", pointer); last[0] = path
on_ckpt(os.path.join(args.model, "transformer-distilled.safetensors"))
fs = subprocess.Popen([sys.executable, "-u", os.path.join(SPLIT_DIR, "block_file_server_ltx.py"), "--bind", args.fs_host,
                       "--port", str(args.fs_port), "--model-pointer", pointer], stdout=sys.stderr, stderr=subprocess.STDOUT)
time.sleep(1.5)
state = remote_range.install(split=args.split, last=args.last, host=args.host, host2=None,
                             file_server_host=args.fs_host, file_server_port=args.fs_port, on_ckpt=on_ckpt, disk_only=False)
sys.argv = ["generate_long_ltx25.py", *rest]
try:
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "generate_long_ltx25.py"), run_name="__main__")
finally:
    for k in ("remote", "remote1", "remote2"):
        if k in state: state[k].close()
    fs.terminate()
