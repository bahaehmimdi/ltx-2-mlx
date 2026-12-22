"""Colorize full video in 121-frame chunks, cumulating into one file."""
import sys, os, time, hashlib, subprocess, threading, struct, socket, pickle, tempfile
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "packages/ltx-pipelines-mlx/src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "packages/ltx-core-mlx/src"))

from pathlib import Path
import mlx.core as mx

ROOT = Path(__file__).parent
MODEL_DIR = str(ROOT / "models/pinkcherry-ltx23-ssd")
IC_LORA = str(Path.home() / "Documents/ltx-2.3-22b-ic-lora-colorization-0.9.safetensors")
MILA_LORA = str(Path.home() / "Documents/mila_ltx23_lora.safetensors")
EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"
OUT_DIR = Path(os.path.expanduser("~/outputs/colorized"))
CHUNK = 121
PROMPT = "A vibrant colorful scene with rich saturated colors, warm lighting, cinematic color grading"

INPUT_VIDEO = "/Users/bahae/Documents/new inputs/a.mp4"
CUMUL_OUTPUT = str(OUT_DIR / "a_full_colorized.mp4")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "api_server"))
from tb_detect import resolve_peer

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
                print(f"    Connection attempt {attempt+1} failed: {e}, retrying in 10s...", flush=True)
                time.sleep(10)
    def _send_cmd(self, cmd, idx=0):
        self.sock.sendall(struct.pack("!II", cmd, idx))
    def _recv_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(min(n - len(buf), 4*1024*1024))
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
        data = self._recv_exact(sz)
        raw = pickle.loads(data)
        result = {}
        dtype_map = {"mlx.core.bfloat16": mx.bfloat16, "bfloat16": mx.bfloat16,
                     "mlx.core.float16": mx.float16, "float16": mx.float16,
                     "mlx.core.float32": mx.float32, "float32": mx.float32}
        for param, info in raw.items():
            dt = dtype_map.get(info["dtype"], mx.bfloat16)
            arr = mx.array(memoryview(info["data"]), dtype=mx.uint8)
            result[param] = arr.view(dt).reshape(info["shape"])
        return result
    def close(self):
        try:
            self._send_cmd(255, 0)
        except:
            pass
        self.sock.close()

def restart_ram_server(host=None):
    ssh_target = f"pc@{host}" if host else "drawthings-mac"
    ssh_opts = ["-o", "ConnectTimeout=10"]
    if host:
        ssh_opts += ["-i", os.path.expanduser("~/.ssh/id_ed25519_drawthings_mac")]
    subprocess.run(["ssh"] + ssh_opts + [ssh_target,
        "kill $(pgrep -f ram_server) 2>/dev/null; sleep 2; "
        "nohup /Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 "
        "/Users/pc/ltx-2-mlx/ram_server.py "
        "--ckpt /Users/pc/ltx-2-mlx/models/pinkcherry-ltx23-ssd/transformer-distilled-1.1.safetensors "
        "--max-gb 11 > /tmp/ram_server.log 2>&1 &"],
        capture_output=True, timeout=60)
    time.sleep(20)

def probe_video(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate",
         "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, timeout=10)
    vals = r.stdout.strip().splitlines()
    num, den = vals[0].strip().split("/")
    fps = round(int(num) / int(den), 2)
    dur = float(vals[1].strip())
    frames = int(dur * fps)
    return frames, fps, dur

def trim_chunk(input_path, start_frame, num_frames, fps, output_path):
    start_sec = start_frame / fps
    dur_sec = num_frames / fps
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(start_sec), "-i", input_path,
         "-t", str(dur_sec), "-c:v", "libx264", "-crf", "18", "-c:a", "aac", output_path],
        capture_output=True, timeout=60)
    return os.path.exists(output_path)

def concat_videos(file_list, output_path):
    list_file = "/tmp/concat_list.txt"
    with open(list_file, "w") as f:
        for p in file_list:
            f.write(f"file '{p}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
         "-c", "copy", output_path],
        capture_output=True, timeout=300)
    return os.path.exists(output_path)

def replace_audio(video_path, original_path, total_dur, output_path):
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-i", original_path,
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest",
         output_path],
        capture_output=True, timeout=120)

def main():
    total_frames, fps, duration = probe_video(INPUT_VIDEO)
    print(f"Input: {total_frames} frames, {fps} fps, {duration}s", flush=True)

    num_chunks = (total_frames + CHUNK - 1) // CHUNK
    print(f"Processing {num_chunks} chunks of {CHUNK} frames", flush=True)

    # Ensure embeds cached
    embed_key = hashlib.sha1(PROMPT.encode()).hexdigest()[:12]
    if not (EMBED_CACHE / f"{embed_key}.safetensors").exists():
        print("Encoding prompt with Gemma...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "encode_tp_gemma.py"), PROMPT],
                       capture_output=True, text=True, timeout=120)
        subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)

    chunk_dir = OUT_DIR / "chunks"
    chunk_dir.mkdir(exist_ok=True)

    completed_chunks = []
    # Check for already completed chunks
    for i in range(num_chunks):
        cp = chunk_dir / f"chunk_{i:04d}.mp4"
        if cp.exists() and os.path.getsize(cp) > 1000:
            completed_chunks.append(str(cp))
            print(f"  Chunk {i} already done, skipping", flush=True)
        else:
            break

    start_chunk = len(completed_chunks)
    total_t0 = time.time()

    for i in range(start_chunk, num_chunks):
        start_frame = i * CHUNK
        frames_left = total_frames - start_frame
        n_frames = min(CHUNK, frames_left)

        print(f"\n{'='*60}", flush=True)
        print(f"Chunk {i+1}/{num_chunks}: frames {start_frame}-{start_frame+n_frames-1} "
              f"({n_frames} frames)", flush=True)
        print(f"{'='*60}", flush=True)

        # 1. Trim
        trim_path = str(chunk_dir / f"trim_{i:04d}.mp4")
        print(f"  Trimming...", flush=True)
        if not trim_chunk(INPUT_VIDEO, start_frame, n_frames, fps, trim_path):
            print(f"  ERROR: trim failed for chunk {i}", flush=True)
            continue

        # 2. Find remote + restart ram_server
        host = resolve_peer()
        print(f"  Restarting ram_server...", flush=True)
        restart_ram_server(host)

        # 3. Purge
        subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)
        remote = RemoteBlockClient(host, 9999)
        info = remote.get_info()
        remote_blocks = set(info["block_sizes"].keys())

        # 5. Load pipeline (fresh each chunk to avoid memory buildup)
        from ltx_pipelines_mlx.ic_lora import ICLoraPipeline
        from ltx_core_mlx.loader.block_streaming import BlockLoraSource
        from ltx_core_mlx.loader import LTXV_LORA_BLOCK_PREFIX, LTXV_LORA_COMFY_RENAMING_MAP

        class _Cached(ICLoraPipeline):
            def _load_text_encoder(self):
                pass
            def _encode_text(self, p, **kw):
                cached = EMBED_CACHE / f"{hashlib.sha1(p.encode()).hexdigest()[:12]}.safetensors"
                d = mx.load(str(cached))
                return d["video"], d["audio"]

        pipe = _Cached(model_dir=MODEL_DIR, lora_paths=[(IC_LORA, 1.0)],
                       low_memory=True, low_ram_streaming=True)
        pipe.load()
        pipe._fuse_loras()

        if Path(MILA_LORA).exists() and pipe.dit is not None:
            sources = list(object.__getattribute__(pipe.dit, "_lora_sources"))
            sources.append(BlockLoraSource(MILA_LORA, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                                           strength=1.0, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))
            object.__setattr__(pipe.dit, "_lora_sources", sources)

        pipe.dit.set_compute_dtype(mx.float16)

        # 6. Prefetch remote blocks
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

        pf_thread = threading.Thread(target=_prefetch, args=(remote, remote_blocks), daemon=True)
        pf_thread.start()

        # 7. Generate
        chunk_out = str(chunk_dir / f"chunk_{i:04d}.mp4")
        t0 = time.time()

        orig_hook = pipe._stepwise_hook
        def _status_hook(F, H, W, stage):
            cb = orig_hook(F, H, W, stage=stage)
            def _wrapped(step, total, latent, *args):
                elapsed = time.time() - t0
                print(f"    Stage {stage}: step {step+1}/{total} ({elapsed:.0f}s)", flush=True)
                if cb:
                    return cb(step, total, latent, *args)
            return _wrapped
        pipe._stepwise_hook = _status_hook

        result = pipe.generate_and_save(
            prompt=PROMPT, output_path=chunk_out,
            video_conditioning=[(trim_path, 1.0)],
            height=480, width=704, num_frames=n_frames,
            frame_rate=fps, seed=42,
            stage1_steps=8, stage2_steps=2,
            conditioning_attention_strength=1.0)

        elapsed = time.time() - t0
        print(f"  Chunk {i+1} done in {elapsed:.0f}s → {result}", flush=True)

        completed_chunks.append(chunk_out)

        # 8. Cumulative concat
        print(f"  Concatenating {len(completed_chunks)} chunks...", flush=True)
        concat_videos(completed_chunks, CUMUL_OUTPUT)
        cumul_dur_r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", CUMUL_OUTPUT],
            capture_output=True, text=True, timeout=10)
        print(f"  Cumulative: {CUMUL_OUTPUT} ({cumul_dur_r.stdout.strip()}s)", flush=True)

        # 9. Cleanup
        remote.close()
        del pipe, _Cached
        mx.metal.clear_cache()
        os.remove(trim_path)

        total_elapsed = time.time() - total_t0
        remaining = (num_chunks - i - 1) * (total_elapsed / (i - start_chunk + 1))
        print(f"  Total elapsed: {total_elapsed/3600:.1f}h, "
              f"est. remaining: {remaining/3600:.1f}h", flush=True)

    # Final: replace audio with original
    print(f"\nReplacing audio with original...", flush=True)
    final_out = str(OUT_DIR / "a_full_colorized_final.mp4")
    replace_audio(CUMUL_OUTPUT, INPUT_VIDEO, duration, final_out)
    print(f"\nDone! → {final_out}", flush=True)

if __name__ == "__main__":
    main()
