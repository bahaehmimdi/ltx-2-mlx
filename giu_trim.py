"""Video Trim → IC-LoRA Colorization GUI.
Select video, pick start frame with slider, trim 121 frames, colorize.
"""
import hashlib
import io
import os
import pickle
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))

import logging
import webview

LOG_FILE = Path.home() / "outputs" / "colorized" / "giu_trim.log"
OUT_DIR = Path.home() / "outputs" / "colorized"
OUT_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=str(LOG_FILE), level=logging.DEBUG,
                    format="%(asctime)s %(levelname)s %(message)s", force=True)
log = logging.getLogger("giu_trim")
log.info("=== GUI starting ===")
EMBED_CACHE = Path.home() / ".cache" / "ltx23_embeds"
MODEL_DIR = str(ROOT / "models/pinkcherry-ltx23-ssd")
IC_LORA = str(Path.home() / "Documents/ltx-2.3-22b-ic-lora-colorization-0.9.safetensors")
MILA_LORA = str(Path.home() / "Documents/mila_ltx23_lora.safetensors")
TRIM_FRAMES = 121

DTYPE_MAP = {
    "mlx.core.bfloat16": "bfloat16", "bfloat16": "bfloat16",
    "mlx.core.float16": "float16", "float16": "float16",
    "mlx.core.float32": "float32", "float32": "float32",
}

HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: -apple-system, system-ui, sans-serif; background:#1a1a2e; color:#e0e0e0; padding:20px; }
h2 { margin-bottom:16px; color:#fff; }
.row { margin-bottom:14px; }
label { display:block; font-size:13px; color:#aaa; margin-bottom:4px; }
button { padding:8px 20px; border:none; border-radius:6px; cursor:pointer; font-size:14px; font-weight:600; }
.btn-pick { background:#3a86ff; color:#fff; }
.btn-pick:hover { background:#2d6fe0; }
.btn-go { background:#06d6a0; color:#111; }
.btn-go:hover { background:#05b88a; }
.btn-go:disabled { background:#444; color:#888; cursor:not-allowed; }
input[type=range] { width:100%; accent-color:#3a86ff; }
input[type=text] { width:100%; padding:6px 10px; border:1px solid #444; border-radius:6px; background:#222; color:#eee; font-size:13px; }
#preview { max-width:100%; max-height:360px; border-radius:8px; background:#000; display:none; margin-top:10px; }
#info { font-size:12px; color:#888; margin-top:6px; }
#status { margin-top:12px; font-size:13px; color:#aaa; min-height:20px; }
.frame-info { display:flex; justify-content:space-between; font-size:13px; color:#ccc; margin-top:4px; }
.range-label { font-size:12px; color:#666; }
</style>
</head><body>
<h2>IC-LoRA Colorize</h2>

<div class="row">
  <button class="btn-pick" onclick="pickVideo()">Select Video</button>
  <span id="filename" style="margin-left:10px;font-size:13px;color:#aaa;"></span>
</div>

<div class="row" id="slider-row" style="display:none;">
  <label>Start Frame (121 frames will be used from here)</label>
  <input type="range" id="slider" min="0" max="100" value="0" oninput="onSlide(this.value)">
  <div class="frame-info">
    <span id="frame-label">Frame 0</span>
    <span id="range-end">→ Frame 120</span>
    <span id="time-label">0.00s → 4.84s</span>
  </div>
</div>

<img id="preview">

<div class="row" id="prompt-row" style="display:none;">
  <label>Prompt</label>
  <input type="text" id="prompt" value="A vibrant colorful scene with rich saturated colors, warm lighting, cinematic color grading">
</div>

<div class="row" id="go-row" style="display:none;">
  <button class="btn-go" id="go-btn" onclick="doColorize()">Trim & Colorize</button>
</div>

<div id="status"></div>
<div id="info"></div>

<script>
let videoPath = null;
let totalFrames = 0;
let fps = 0;

async function pickVideo() {
  console.log('pickVideo called, pywebview.api =', pywebview.api);
  let r;
  try {
    r = await pywebview.api.pick_video();
  } catch(e) {
    document.getElementById('status').textContent = 'Error: ' + e;
    console.error('pick_video error:', e);
    return;
  }
  console.log('pick_video result:', r);
  if (!r) return;
  videoPath = r.path;
  totalFrames = r.total_frames;
  fps = r.fps;
  document.getElementById('filename').textContent = r.name;
  const maxStart = Math.max(0, totalFrames - 121);
  document.getElementById('slider').max = maxStart;
  document.getElementById('slider').value = 0;
  document.getElementById('slider-row').style.display = 'block';
  document.getElementById('prompt-row').style.display = 'block';
  document.getElementById('go-row').style.display = 'block';
  document.getElementById('info').textContent = totalFrames + ' frames, ' + fps + ' fps, ' + r.duration + 's';
  onSlide(0);
}

let _debounce = null;
function onSlide(val) {
  val = parseInt(val);
  const end = val + 120;
  document.getElementById('frame-label').textContent = 'Frame ' + val;
  document.getElementById('range-end').textContent = '→ Frame ' + end;
  document.getElementById('time-label').textContent = (val/fps).toFixed(2) + 's → ' + (end/fps).toFixed(2) + 's';
  clearTimeout(_debounce);
  _debounce = setTimeout(() => extractFrame(val), 80);
}

async function extractFrame(idx) {
  const r = await pywebview.api.extract_frame(videoPath, idx);
  if (r) {
    const img = document.getElementById('preview');
    img.src = r + '?t=' + Date.now();
    img.style.display = 'block';
  }
}

async function doColorize() {
  const btn = document.getElementById('go-btn');
  btn.disabled = true;
  document.getElementById('status').textContent = 'Trimming 121 frames...';
  const startFrame = parseInt(document.getElementById('slider').value);
  const prompt = document.getElementById('prompt').value;

  const r = await pywebview.api.trim_and_colorize(videoPath, startFrame, fps, prompt);
  btn.disabled = false;
  if (r && r.ok) {
    document.getElementById('status').textContent = 'Done → ' + r.path;
  } else {
    document.getElementById('status').textContent = 'Error: ' + (r ? r.error : 'unknown');
  }
}

// Poll status
setInterval(async () => {
  try {
    const s = await pywebview.api.get_status();
    if (s) document.getElementById('status').textContent = s;
  } catch(e) {}
}, 1000);

window.addEventListener('pywebviewready', function() {
  console.log('pywebview ready');
  document.getElementById('status').textContent = 'Ready';
});
</script>
</body></html>"""


class RemoteBlockClient:
    def __init__(self, host, port=9999):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self._sock.connect((host, port))

    def _recv_exact(self, n):
        chunks, got = [], 0
        while got < n:
            chunk = self._sock.recv(min(n - got, 1024 * 1024))
            if not chunk:
                raise ConnectionError("Remote closed")
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def get_info(self):
        self._sock.sendall(struct.pack("!II", 2, 0))
        size = struct.unpack("!I", self._recv_exact(4))[0]
        return pickle.loads(self._recv_exact(size))

    def get_block(self, idx):
        import mlx.core as mx
        self._sock.sendall(struct.pack("!II", 0, idx))
        size = struct.unpack("!I", self._recv_exact(4))[0]
        if size == 0:
            return None
        raw = pickle.loads(self._recv_exact(size))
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
        if self._sock:
            try:
                self._sock.sendall(struct.pack("!II", 255, 0))
            except Exception:
                pass
            self._sock.close()
            self._sock = None


sys.path.insert(0, str(ROOT / "api_server"))
from tb_detect import resolve_peer


class Api:
    def __init__(self):
        self._tmp = tempfile.mkdtemp(prefix="trim_")
        self._status = ""
        self._probe_cache = {}

    def get_status(self):
        return self._status

    def pick_video(self):
        log.info("pick_video called")
        try:
            types = ("Video Files (*.mp4;*.mov;*.mkv;*.avi;*.webm)",)
            result = window.create_file_dialog(webview.OPEN_DIALOG, file_types=types)
            log.info(f"file_dialog result: {result}")
            if not result:
                log.info("no file selected")
                return None
            path = result[0] if isinstance(result, (list, tuple)) else str(result)
            log.info(f"selected: {path}")
            info = self._probe(path)
            log.info(f"probe: {info}")
            if not info:
                log.error("probe returned None")
                return None
            ret = {"path": path, "name": Path(path).name,
                   "total_frames": info["frames"], "fps": info["fps"],
                   "duration": info["duration"]}
            log.info(f"returning: {ret}")
            return ret
        except Exception as e:
            log.exception(f"pick_video error: {e}")
            return None

    def extract_frame(self, path, idx):
        if not path:
            return None
        try:
            out = os.path.join(self._tmp, "preview.jpg")
            fps = self._probe(path)["fps"]
            log.debug(f"extract_frame {idx} @ {idx/fps:.2f}s")
            subprocess.run(
                ["ffmpeg", "-y", "-ss", str(idx / fps), "-i", path,
                 "-frames:v", "1", "-q:v", "2", out],
                capture_output=True, timeout=10)
            return out if os.path.exists(out) else None
        except Exception as e:
            log.exception(f"extract_frame error: {e}")
            return None

    def trim_and_colorize(self, path, start_frame, fps, prompt):
        threading.Thread(target=self._run, args=(path, start_frame, fps, prompt), daemon=True).start()
        return {"ok": True, "path": "generating..."}

    def _run(self, path, start_frame, fps, prompt):
        try:
            import mlx.core as mx
            from ltx_pipelines_mlx.ic_lora import ICLoraPipeline
            from ltx_core_mlx.loader.block_streaming import BlockLoraSource
            from ltx_core_mlx.loader import LTXV_LORA_BLOCK_PREFIX, LTXV_LORA_COMFY_RENAMING_MAP

            # 1. Trim
            self._status = "Trimming 121 frames..."
            name = Path(path).stem
            trimmed = os.path.join(self._tmp, f"{name}_trim.mp4")
            t_start = start_frame / fps
            t_dur = TRIM_FRAMES / fps
            subprocess.run(
                ["ffmpeg", "-y", "-ss", str(t_start), "-i", path,
                 "-t", str(t_dur), "-c", "copy", "-avoid_negative_ts", "1", trimmed],
                capture_output=True, timeout=30)
            if not os.path.exists(trimmed):
                self._status = "Error: trim failed"
                return

            # 2. Encode prompt
            self._status = "Encoding prompt..."
            embed_key = hashlib.sha1(prompt.encode()).hexdigest()[:12]
            if not (EMBED_CACHE / f"{embed_key}.safetensors").exists():
                ret = subprocess.run([sys.executable, str(ROOT / "encode_tp_gemma.py"), prompt],
                                     capture_output=True, text=True, timeout=120)
                if ret.returncode != 0:
                    self._status = f"Error: Gemma failed"
                    return
                subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)

            subprocess.run(["sudo", "purge"], capture_output=True, timeout=10)

            # 3. Connect remote
            self._status = "Connecting remote..."
            host = resolve_peer()
            remote = RemoteBlockClient(host, 9999)
            info = remote.get_info()
            remote_blocks = set(info["block_sizes"].keys())

            # 4. Build pipeline
            self._status = "Loading pipeline..."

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

            # 5. Prefetch
            self._status = "Prefetching remote blocks..."
            streamer = object.__getattribute__(pipe.dit, "_streamer")
            PREFIX = "model.diffusion_model.transformer_blocks."
            done_ev = threading.Event()

            def _prefetch():
                for idx in sorted(remote_blocks):
                    bw = remote.get_block(idx)
                    if bw:
                        for p, a in bw.items():
                            streamer._weights[f"{PREFIX}{idx}.{p}"] = a
                done_ev.set()

            threading.Thread(target=_prefetch, daemon=True).start()

            # 6. Generate
            self._status = "Generating (stage 1)..."
            out_path = str(OUT_DIR / f"{name}_color_{start_frame}.mp4")
            t0 = time.time()

            orig_hook = pipe._stepwise_hook

            def _status_hook(F, H, W, stage):
                cb = orig_hook(F, H, W, stage=stage)
                def _wrapped(step, total, latent, *args):
                    self._status = f"Stage {stage}: step {step+1}/{total}"
                    if cb:
                        return cb(step, total, latent, *args)
                return _wrapped

            pipe._stepwise_hook = _status_hook

            result = pipe.generate_and_save(
                prompt=prompt, output_path=out_path,
                video_conditioning=[(trimmed, 1.0)],
                height=480, width=704, num_frames=TRIM_FRAMES,
                frame_rate=25.0, seed=42,
                stage1_steps=8, stage2_steps=2,
                conditioning_attention_strength=1.0)

            elapsed = time.time() - t0
            self._status = f"Done in {elapsed:.0f}s → {result}"

        except Exception as e:
            self._status = f"Error: {e}"

    def _probe(self, path):
        if path in self._probe_cache:
            return self._probe_cache[path]
        log.debug(f"probing: {path}")
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=r_frame_rate",
                 "-show_entries", "format=duration",
                 "-of", "default=nw=1:nk=1", path],
                capture_output=True, text=True, timeout=10)
            log.debug(f"ffprobe stdout: {r.stdout!r}")
            vals = r.stdout.strip().splitlines()
            if len(vals) < 2:
                log.error(f"probe: not enough lines: {vals}")
                return None
            num, den = vals[0].strip().split("/")
            fps_val = round(int(num) / int(den), 2)
            dur = float(vals[1].strip())
            frames = int(dur * fps_val)
            info = {"frames": frames, "fps": fps_val, "duration": round(dur, 2)}
            self._probe_cache[path] = info
            log.debug(f"probe result: {info}")
            return info
        except Exception as e:
            log.exception(f"probe error: {e}")
            return None


if __name__ == "__main__":
    api = Api()
    html_path = str(ROOT / "web/panels/trim_colorize.html")
    window = webview.create_window("IC-LoRA Colorize", url=html_path, js_api=api, width=720, height=680)
    webview.start(debug=True)
