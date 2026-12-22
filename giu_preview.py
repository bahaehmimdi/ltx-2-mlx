#!/usr/bin/env python3.11
"""GUI: LTX-2.5 generation with TAEHV real-time preview.

Generates video with LTX-2.5 distilled, showing live preview frames via TAEHV
tiny decoder (22.5 MB) during denoising. Full VAE decode at the end for final quality.

Logs every step, timing, memory usage. All readable in the log panel.

Run: python3.11 giu_preview.py
"""
from __future__ import annotations

import atexit
import base64
import gc
import io
import json
import os
import platform as _plat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_PY = "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3"
if _plat.machine() != "arm64":
    os.execvp("/usr/bin/arch", ["/usr/bin/arch", "-arm64", _PY] + sys.argv)

os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")

import webview

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
SPLIT_DIR = HOME / "ltxv-duo" / "ltx25_split"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
if SPLIT_DIR.exists():
    sys.path.insert(0, str(SPLIT_DIR))

OUTDIR = ROOT / "gen" / "preview_test"
OUTDIR.mkdir(parents=True, exist_ok=True)

# --- Two-Mac split infrastructure ---

SPLIT_DEFAULT = 36
SPLIT_LAST = 47

def _resolve_tb():
    """Resolve Thunderbolt IPs dynamically via ssh config."""
    try:
        r = subprocess.run(["ssh", "-G", "drawthings-mac"], capture_output=True, text=True, timeout=5)
        remote_ip = None
        for line in r.stdout.splitlines():
            if line.lower().startswith("hostname"):
                remote_ip = line.split()[1]
                break
        if not remote_ip:
            return None, None, None
        r2 = subprocess.run(["route", "-n", "get", remote_ip], capture_output=True, text=True, timeout=5)
        iface = None
        for line in r2.stdout.splitlines():
            if "interface:" in line:
                iface = line.split(":")[1].strip()
                break
        if not iface:
            return remote_ip, None, None
        r3 = subprocess.run(["ifconfig", iface], capture_output=True, text=True, timeout=5)
        local_ip = None
        for line in r3.stdout.splitlines():
            if "inet " in line:
                local_ip = line.strip().split()[1]
                break
        return remote_ip, local_ip, iface
    except Exception:
        return None, None, None


def _check_tb_latency(remote_ip):
    """Check TB latency. Returns ms or None on failure."""
    try:
        r = subprocess.run(["ping", "-c", "2", "-t", "2", remote_ip],
                           capture_output=True, text=True, timeout=5)
        for line in r.stdout.splitlines():
            if "avg" in line:
                return float(line.split("/")[4])
        return None
    except Exception:
        return None


_split_state = {}  # keeps RemoteRange + file server across generations
_fs_proc = None


def _setup_split(split, last, model_dir, log_fn=print):
    """Install remote_range split. Returns state dict or None on failure."""
    global _fs_proc, _split_state
    import remote_range

    remote_ip, local_ip, iface = _resolve_tb()
    if not remote_ip or not local_ip:
        log_fn("TB link not found — cannot split")
        return None

    latency = _check_tb_latency(remote_ip)
    if latency is None or latency > 5.0:
        log_fn(f"TB latency too high ({latency}ms) or unreachable")
        return None
    log_fn(f"TB link OK: local={local_ip} remote={remote_ip} latency={latency:.1f}ms iface={iface}")

    # Launch block file server if not already running
    if _fs_proc is None or _fs_proc.poll() is not None:
        pointer = tempfile.NamedTemporaryFile("w", suffix=".ckpt", delete=False).name
        ckpt_path = os.path.join(str(model_dir), "transformer-distilled.safetensors")
        with open(pointer, "w") as f:
            f.write(ckpt_path)

        fs_script = str(SPLIT_DIR / "block_file_server_ltx.py")
        _fs_proc = subprocess.Popen(
            [sys.executable, "-u", fs_script, "--bind", local_ip, "--port", "9851", "--model-pointer", pointer],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        time.sleep(1.5)
        log_fn(f"Block file server started on {local_ip}:9851 (pid={_fs_proc.pid})")

        def on_ckpt(path):
            try:
                with open(pointer + ".tmp", "w") as f:
                    f.write(path)
                os.replace(pointer + ".tmp", pointer)
            except Exception:
                pass

        on_ckpt(ckpt_path)
        _split_state = remote_range.install(
            split=split, last=last, host="drawthings-mac", host2=None,
            file_server_host=local_ip, file_server_port=9851,
            on_ckpt=on_ckpt, disk_only=False,
        )
        log_fn(f"Split installed: blocks {split}-{last} on remote Mac")
    else:
        log_fn("Split already active, reusing")

    return _split_state


def _teardown_split():
    """Clean up split state."""
    global _fs_proc, _split_state
    for k in ("remote", "remote1", "remote2"):
        if k in _split_state:
            try:
                _split_state[k].close()
            except Exception:
                pass
    _split_state.clear()
    if _fs_proc is not None:
        _fs_proc.terminate()
        _fs_proc = None


# Check for TAEHV weights
TAEHV_WEIGHTS = None
for _cand in [
    ROOT / "weights" / "taeltx2_3.pth",
    ROOT / "taeltx2_3.pth",
    HOME / ".cache" / "taehv" / "taeltx2_3.pth",
]:
    if _cand.exists():
        TAEHV_WEIGHTS = str(_cand)
        break


def _mem_info():
    """Return (used_gb, free_gb) of unified memory."""
    try:
        import mlx.core as mx
        active = mx.metal.get_active_memory() / 1e9
        peak = mx.metal.get_peak_memory() / 1e9
        return active, peak
    except Exception:
        return 0, 0


def _img_to_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _frame_to_b64(frame_array) -> str:
    """Convert numpy HWC uint8 array to base64 JPEG."""
    from PIL import Image
    img = Image.fromarray(frame_array)
    return _img_to_b64(img)


HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>LTX-2.5 Preview</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{--bg:#111;--panel:#1a1a1a;--border:#2a2a2a;--accent:#e94560;--accent2:#a855f7;
  --text:#e0e0e0;--muted:#888;--desc:#aaa;--input-bg:#222;--input-border:#333;--log-bg:#0d0d0d}
body{font-family:'SF Mono',Menlo,Consolas,monospace;background:var(--bg);color:var(--text);
  font-size:12px;overflow:hidden;height:100vh}
.wrap{display:flex;height:100vh}

.settings{width:320px;background:var(--panel);border-right:1px solid var(--border);
  display:flex;flex-direction:column;flex-shrink:0;overflow:hidden}
.set-head{padding:10px 12px;border-bottom:1px solid var(--border)}
.set-head h3{font-size:13px;font-weight:700;color:var(--accent)}
.set-scroll{overflow-y:auto;flex:1;padding-bottom:20px}

.sec{padding:8px 12px;border-bottom:1px solid var(--border)}
.sec-title{font-size:11px;font-weight:700;color:var(--text);margin-bottom:4px;text-transform:uppercase;letter-spacing:.05em}
.sec-desc{font-size:10px;color:var(--muted);margin-bottom:6px;line-height:1.3}
.dt-select,.dt-input{width:100%;padding:5px 8px;border:1px solid var(--input-border);border-radius:6px;
  background:var(--input-bg);font-size:11px;color:var(--text);font-family:inherit}
textarea.dt-input{resize:vertical;min-height:60px}
.dt-input:focus,.dt-select:focus{border-color:var(--accent);outline:none}
.row{display:flex;gap:6px;width:100%}
.col{flex:1;display:flex;flex-direction:column;gap:2px}
.col label{font-size:9px;color:var(--muted);font-weight:600;text-transform:uppercase}

.switch-row{display:flex;align-items:center;gap:8px;margin-bottom:4px}
.switch{position:relative;width:32px;height:18px;cursor:pointer}
.switch input{opacity:0;width:0;height:0}
.slider{position:absolute;top:0;left:0;right:0;bottom:0;background:var(--input-border);border-radius:9px;transition:.2s}
.slider::before{content:'';position:absolute;width:14px;height:14px;left:2px;top:2px;background:#666;
  border-radius:50%;transition:.2s}
.switch input:checked+.slider{background:var(--accent)}
.switch input:checked+.slider::before{transform:translateX(14px);background:#fff}

.btn{width:100%;padding:8px;border:none;border-radius:8px;background:var(--accent);color:#fff;
  font-size:12px;font-weight:700;cursor:pointer;font-family:inherit;transition:.15s;margin-top:4px}
.btn:hover{filter:brightness(1.1)}
.btn:disabled{opacity:.4;cursor:default}
.btn.purple{background:var(--accent2)}

.progress{height:3px;background:var(--border);border-radius:2px;margin-top:4px;overflow:hidden;display:none}
.progress-fill{height:100%;background:var(--accent);border-radius:2px;transition:width .3s;width:0}

.right{flex:1;display:flex;flex-direction:column;overflow:hidden}

.preview-area{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;
  background:#000;position:relative;overflow:hidden}
.preview-area img{max-width:100%;max-height:100%;object-fit:contain}
.preview-label{position:absolute;top:8px;left:12px;font-size:10px;color:var(--accent);font-weight:700;
  background:rgba(0,0,0,.7);padding:2px 8px;border-radius:4px}
.preview-info{position:absolute;bottom:8px;right:12px;font-size:10px;color:var(--muted);
  background:rgba(0,0,0,.7);padding:2px 8px;border-radius:4px}
.mem-bar{position:absolute;top:8px;right:12px;font-size:9px;color:#4ecdc4;font-weight:600;
  background:rgba(0,0,0,.7);padding:2px 8px;border-radius:4px}

.log-panel{height:200px;border-top:1px solid var(--border);background:var(--log-bg);overflow-y:auto;
  padding:6px 10px;font-size:10px;color:var(--desc);flex-shrink:0;line-height:1.5}
.log-panel div{white-space:pre-wrap;word-break:break-all}
.log-panel .log-info{color:#4ecdc4}
.log-panel .log-warn{color:#fbbf24}
.log-panel .log-err{color:#ef4444}
.log-panel .log-step{color:#a855f7}
.log-panel .log-time{color:#888}
.log-panel .log-mem{color:#22c55e}

.frame-strip{height:60px;border-top:1px solid var(--border);background:var(--panel);
  display:flex;overflow-x:auto;gap:2px;padding:4px;flex-shrink:0}
.frame-strip img{height:52px;border-radius:3px;cursor:pointer;border:2px solid transparent;flex-shrink:0}
.frame-strip img:hover{border-color:var(--accent)}
.frame-strip img.active{border-color:var(--accent)}
</style></head><body>
<div class="wrap">
  <div class="settings">
    <div class="set-head"><h3>LTX-2.5 + TAEHV Preview</h3></div>
    <div class="set-scroll">

      <div class="sec">
        <div class="sec-title">Prompt</div>
        <textarea class="dt-input" id="prompt" rows="4">a cinematic wide shot of a majestic mountain landscape at golden hour, dramatic clouds, 4k, detailed</textarea>
      </div>

      <div class="sec">
        <div class="sec-title">Generation</div>
        <div class="row">
          <div class="col"><label>Width</label><input type="number" class="dt-input" id="width" value="1280" step="64"></div>
          <div class="col"><label>Height</label><input type="number" class="dt-input" id="height" value="704" step="64"></div>
        </div>
        <div class="row" style="margin-top:4px">
          <div class="col"><label>Frames</label><input type="number" class="dt-input" id="frames" value="121" step="8"></div>
          <div class="col"><label>FPS</label><input type="number" class="dt-input" id="fps" value="24"></div>
          <div class="col"><label>Seed</label><input type="number" class="dt-input" id="seed" value="42"></div>
        </div>
      </div>

      <div class="sec">
        <div class="sec-title">Steps</div>
        <div class="row">
          <div class="col"><label>Stage 1</label><input type="number" class="dt-input" id="s1steps" value="8" min="1" max="20"></div>
          <div class="col"><label>Stage 2</label><input type="number" class="dt-input" id="s2steps" value="3" min="1" max="10"></div>
        </div>
      </div>

      <div class="sec">
        <div class="sec-title">TAEHV Preview</div>
        <div class="sec-desc">22.5 MB tiny decoder for live preview during denoising. Final output uses full VAE.</div>
        <div class="switch-row">
          <label class="switch"><input type="checkbox" id="preview-on" __PREVIEW_CHECKED__><span class="slider"></span></label>
          <span style="font-size:11px">Enable live preview</span>
        </div>
        <div class="row">
          <div class="col"><label>Preview every N steps</label>
            <select class="dt-select" id="preview-every">
              <option value="1">Every step</option>
              <option value="2" selected>Every 2 steps</option>
              <option value="4">Every 4 steps</option>
            </select>
          </div>
        </div>
      </div>

      <div class="sec">
        <div class="sec-title">Overlap / Blend</div>
        <div class="sec-desc">For long video chunking (future).</div>
        <div class="row">
          <div class="col"><label>Overlap frames</label><input type="number" class="dt-input" id="overlap" value="4" min="0" max="16"></div>
          <div class="col"><label>Blend</label>
            <select class="dt-select" id="blend">
              <option value="cosine">Cosine</option>
              <option value="linear">Linear</option>
              <option value="none">None</option>
            </select>
          </div>
        </div>
      </div>

      <div class="sec">
        <div class="sec-title">Two-Mac Split</div>
        <div class="sec-desc">Split transformer blocks over Thunderbolt to the second Mac (memory extension).</div>
        <div class="switch-row">
          <label class="switch"><input type="checkbox" id="split-on" __SPLIT_CHECKED__><span class="slider"></span></label>
          <span style="font-size:11px">Enable two-Mac split</span>
        </div>
        <div class="row">
          <div class="col"><label>Split at block</label><input type="number" class="dt-input" id="split-at" value="36" min="0" max="47"></div>
          <div class="col"><label>Last block</label><input type="number" class="dt-input" id="split-last" value="47" min="0" max="47"></div>
        </div>
        <div id="tb-status" style="font-size:10px;color:var(--muted);margin-top:4px"></div>
      </div>

      <div class="sec">
        <button class="btn" id="btn-run" onclick="doGenerate()">Generate with Preview</button>
        <button class="btn purple" id="btn-stop" onclick="doStop()" style="margin-top:4px" disabled>Stop</button>
        <div class="progress" id="progress"><div class="progress-fill" id="progress-fill"></div></div>
      </div>

      <div class="sec">
        <div class="sec-title">Stored Latents</div>
        <div class="sec-desc">Latents are saved after stage 2. Decode any with the full conv VAE without re-generating.</div>
        <button class="btn" id="btn-decode" onclick="doDecodeLast()" style="background:#4ecdc4">Decode Last (Full VAE)</button>
        <select class="dt-select" id="latent-list" style="margin-top:4px" onchange="onLatentSelect(this.value)">
          <option value="">— select saved latent —</option>
        </select>
        <div id="latent-info" style="font-size:10px;color:var(--muted);margin-top:2px"></div>
      </div>

    </div>
  </div>

  <div class="right">
    <div class="preview-area" id="preview-area">
      <span style="color:var(--muted);font-size:12px">Preview will appear here during generation</span>
    </div>
    <div class="frame-strip" id="frame-strip"></div>
    <div class="log-panel" id="log-panel"></div>
  </div>
</div>

<script>
let previewFrames = [];

function setRunning(on) {
  document.getElementById('btn-run').disabled = on;
  document.getElementById('btn-stop').disabled = !on;
  document.getElementById('progress').style.display = on ? 'block' : 'none';
}

function addLog(msg, cls) {
  const d = document.getElementById('log-panel');
  const el = document.createElement('div');
  if (cls) el.className = 'log-' + cls;
  const ts = new Date().toLocaleTimeString('en-US', {hour12:false,hour:'2-digit',minute:'2-digit',second:'2-digit'});
  el.textContent = `[${ts}] ${msg}`;
  d.appendChild(el);
  if (d.children.length > 500) d.removeChild(d.firstChild);
  d.scrollTop = d.scrollHeight;
}

function setProgress(pct) {
  document.getElementById('progress-fill').style.width = pct + '%';
}

function setMem(active, peak) {
  let el = document.querySelector('.mem-bar');
  if (!el) {
    el = document.createElement('div');
    el.className = 'mem-bar';
    document.getElementById('preview-area').appendChild(el);
  }
  el.textContent = `RAM: ${active.toFixed(1)} GB / peak ${peak.toFixed(1)} GB`;
}

function showPreviewFrame(b64, label, info) {
  const area = document.getElementById('preview-area');
  area.innerHTML = '';
  const img = document.createElement('img');
  img.src = 'data:image/jpeg;base64,' + b64;
  area.appendChild(img);

  if (label) {
    const lbl = document.createElement('div');
    lbl.className = 'preview-label';
    lbl.textContent = label;
    area.appendChild(lbl);
  }
  if (info) {
    const inf = document.createElement('div');
    inf.className = 'preview-info';
    inf.textContent = info;
    area.appendChild(inf);
  }

  // Add to strip
  const strip = document.getElementById('frame-strip');
  const thumb = document.createElement('img');
  thumb.src = img.src;
  thumb.onclick = function() {
    document.querySelectorAll('.frame-strip img').forEach(i => i.classList.remove('active'));
    this.classList.add('active');
    const mainImg = document.querySelector('.preview-area img');
    if (mainImg) mainImg.src = this.src;
  };
  strip.appendChild(thumb);
  strip.scrollLeft = strip.scrollWidth;
  previewFrames.push(b64);
}

function showFinalFrame(b64) {
  const area = document.getElementById('preview-area');
  area.innerHTML = '';
  const img = document.createElement('img');
  img.src = 'data:image/jpeg;base64,' + b64;
  area.appendChild(img);
  const lbl = document.createElement('div');
  lbl.className = 'preview-label';
  lbl.style.color = '#4ecdc4';
  lbl.textContent = 'FINAL (full VAE)';
  area.appendChild(lbl);
}

function clearPreview() {
  document.getElementById('preview-area').innerHTML =
    '<span style="color:var(--muted);font-size:12px">Generating...</span>';
  document.getElementById('frame-strip').innerHTML = '';
  previewFrames = [];
}

async function doGenerate() {
  setRunning(true);
  clearPreview();
  document.getElementById('log-panel').innerHTML = '';
  const p = {
    prompt: document.getElementById('prompt').value,
    width: parseInt(document.getElementById('width').value),
    height: parseInt(document.getElementById('height').value),
    frames: parseInt(document.getElementById('frames').value),
    fps: parseFloat(document.getElementById('fps').value),
    seed: parseInt(document.getElementById('seed').value),
    s1_steps: parseInt(document.getElementById('s1steps').value),
    s2_steps: parseInt(document.getElementById('s2steps').value),
    preview: document.getElementById('preview-on').checked,
    preview_every: parseInt(document.getElementById('preview-every').value),
    overlap: parseInt(document.getElementById('overlap').value),
    blend: document.getElementById('blend').value,
    split: document.getElementById('split-on').checked,
    split_at: parseInt(document.getElementById('split-at').value),
    split_last: parseInt(document.getElementById('split-last').value),
  };
  await pywebview.api.generate(JSON.stringify(p));
}

async function doStop() {
  await pywebview.api.stop();
}

async function doDecodeLast() {
  const sel = document.getElementById('latent-list').value;
  setRunning(true);
  document.getElementById('log-panel').innerHTML = '';
  if (sel) {
    await pywebview.api.decode_file(sel);
  } else {
    await pywebview.api.decode_last();
  }
}

function onLatentSaved(name) {
  document.getElementById('latent-info').textContent = 'Last: ' + name;
  refreshLatentList();
}

function onLatentSelect(path) {
  if (!path) return;
  document.getElementById('latent-info').textContent = 'Selected: ' + path.split('/').pop();
}

async function refreshLatentList() {
  const raw = await pywebview.api.list_latents();
  const files = JSON.parse(raw);
  const sel = document.getElementById('latent-list');
  sel.innerHTML = '<option value="">— select saved latent —</option>';
  for (const f of files) {
    const opt = document.createElement('option');
    opt.value = f.path;
    opt.textContent = f.name + ' (' + f.size_mb.toFixed(1) + ' MB)';
    sel.appendChild(opt);
  }
}

function onDone() { setRunning(false); }
window.addEventListener('pywebviewready', () => { refreshLatentList(); });
</script></body></html>"""


LATENT_DIR = ROOT / "gen" / "latents"
LATENT_DIR.mkdir(parents=True, exist_ok=True)


class Api:
    def __init__(self):
        self.window = None
        self.running = False
        self._stop = False
        self._tiny_dec = None
        self._last_latent_path = None  # path to last saved .safetensors

    def _js(self, code):
        if self.window:
            try:
                self.window.evaluate_js(code)
            except Exception:
                pass

    def _log(self, msg, cls=""):
        safe = msg.replace("\\", "\\\\").replace("`", "\\`").replace("$", "\\$").replace("'", "\\'")
        self._js(f"addLog(`{safe}`, '{cls}')")

    def _log_info(self, msg): self._log(msg, "info")
    def _log_warn(self, msg): self._log(msg, "warn")
    def _log_err(self, msg): self._log(msg, "err")
    def _log_step(self, msg): self._log(msg, "step")
    def _log_time(self, msg): self._log(msg, "time")
    def _log_mem(self, msg): self._log(msg, "mem")

    def _update_mem(self):
        active, peak = _mem_info()
        self._js(f"setMem({active:.2f},{peak:.2f})")
        self._log_mem(f"Memory: active={active:.2f} GB  peak={peak:.2f} GB")

    def _load_tiny_decoder(self):
        if self._tiny_dec is not None:
            return self._tiny_dec
        if TAEHV_WEIGHTS is None:
            self._log_warn("TAEHV weights not found — preview disabled")
            return None
        self._log_info(f"Loading TAEHV tiny decoder from {TAEHV_WEIGHTS}...")
        t0 = time.time()
        from taehv_mlx import TinyDecoder
        self._tiny_dec = TinyDecoder(TAEHV_WEIGHTS)
        self._log_info(f"TAEHV loaded in {time.time()-t0:.2f}s (22.5 MB)")
        return self._tiny_dec

    def stop(self):
        self._stop = True
        self._log_warn("Stop requested...")

    def generate(self, params_json):
        if self.running:
            return
        self.running = True
        self._stop = False
        threading.Thread(target=self._run, args=(json.loads(params_json),), daemon=True).start()

    def decode_last(self):
        """Re-decode the last saved latents with the full conv VAE."""
        if self.running:
            return
        if not self._last_latent_path or not Path(self._last_latent_path).exists():
            self._log_err("No saved latents to decode")
            return
        self.running = True
        self._stop = False
        threading.Thread(target=self._run_decode, args=(self._last_latent_path,), daemon=True).start()

    def decode_file(self, path):
        """Decode a specific latent .safetensors file with full VAE."""
        if self.running:
            return
        self.running = True
        self._stop = False
        threading.Thread(target=self._run_decode, args=(path,), daemon=True).start()

    def list_latents(self):
        """Return list of saved latent files."""
        files = sorted(LATENT_DIR.glob("*.safetensors"), reverse=True)
        return json.dumps([{"name": f.name, "path": str(f), "size_mb": f.stat().st_size / 1e6} for f in files[:20]])

    def _run_decode(self, latent_path):
        """Decode saved latents with full conv VAE."""
        import mlx.core as mx
        try:
            self._log_info("=" * 60)
            self._log_info(f"Full VAE decode: {Path(latent_path).name}")
            self._log_info("=" * 60)

            # Load metadata
            meta_path = latent_path.replace(".safetensors", ".json")
            fps = 24.0
            seed = 42
            if Path(meta_path).exists():
                import json as _json
                with open(meta_path) as f:
                    meta = _json.load(f)
                fps = meta.get("fps", 24.0)
                seed = meta.get("seed", 42)
                self._log(f"Prompt: {meta.get('prompt', '?')[:80]}...")
                self._log(f"Size: {meta.get('width')}x{meta.get('height')}, Frames: {meta.get('num_frames')}, Seed: {seed}")

            # Load latents
            self._log_info("Loading latents from disk...")
            t0 = time.time()
            data = mx.load(latent_path)
            video = data["video"]
            audio = data.get("audio")
            mx.eval(video)
            if audio is not None:
                mx.eval(audio)
            dt_load = time.time() - t0
            self._log_time(f"Latents loaded in {dt_load:.1f}s: video={list(video.shape)}")
            self._update_mem()

            # Find model and create pipeline for VAE decode only
            MODEL_DIR = None
            snap_dir = HOME / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots"
            if snap_dir.exists():
                snaps = sorted(snap_dir.glob("*"))
                if snaps:
                    MODEL_DIR = snaps[-1]
            if MODEL_DIR is None:
                self._log_err("LTX-2.5 model not found")
                return

            from ltx_pipelines_mlx.distilled import DistilledPipeline
            pipe = DistilledPipeline(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True, distilled=True)

            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_path = str(OUTDIR / f"ltx25_decode_{stamp}_s{seed}.mp4")

            self._log_step("Full VAE decode + save...")
            self._js("setProgress(50)")
            t_vae = time.time()
            pipe._decode_and_save_video(video, audio, out_path, frame_rate=fps, seed=seed)
            dt_vae = time.time() - t_vae
            self._log_time(f"VAE decode + save in {dt_vae:.1f}s")
            self._js("setProgress(100)")

            # Show final frame
            try:
                from PIL import Image
                result = subprocess.run(
                    ["ffmpeg", "-i", out_path, "-vframes", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                    capture_output=True, timeout=10)
                if result.returncode == 0:
                    img = Image.open(io.BytesIO(result.stdout))
                    b64 = _img_to_b64(img)
                    self._js(f"showFinalFrame('{b64}')")
            except Exception:
                pass

            self._log_info("=" * 60)
            self._log_info(f"DONE: {out_path}")
            self._log_time(f"Total: {time.time()-t0:.1f}s (load={dt_load:.1f} vae={dt_vae:.1f})")
            self._update_mem()
            self._log_info("=" * 60)

        except Exception as e:
            self._log_err(f"ERROR: {e}")
            import traceback
            self._log_err(traceback.format_exc())
        finally:
            self.running = False
            self._js("onDone()")

    def _taehv_preview(self, tiny, latent, label_prefix, mx):
        """Decode latent with TAEHV and push preview frames to the GUI."""
        import numpy as np
        t_prev = time.time()
        try:
            frames_preview = tiny.decode(latent)
            mx.eval(frames_preview)
            dt_prev = time.time() - t_prev
            n_frames = frames_preview.shape[1]
            self._log_time(f"TAEHV decode: {dt_prev:.3f}s for {n_frames} frames")

            frames_np = np.array(frames_preview[0] * 255).clip(0, 255).astype(np.uint8)
            indices = [(0, "first"), (n_frames // 2, "mid"), (n_frames - 1, "last")]
            for idx, tag in indices:
                if 0 <= idx < frames_np.shape[0]:
                    frame = frames_np[idx].transpose(1, 2, 0)  # CHW -> HWC
                    b64 = _frame_to_b64(frame)
                    lbl = f"{label_prefix} {tag}"
                    self._js(f"showPreviewFrame('{b64}', '{lbl}', 'TAEHV {dt_prev:.2f}s')")
        except Exception as e:
            self._log_err(f"TAEHV preview failed: {e}")

    def _run(self, p):
        import mlx.core as mx

        try:
            self._log_info("=" * 60)
            self._log_info("LTX-2.5 Generation Start")
            self._log_info("=" * 60)
            self._log(f"Prompt: {p['prompt'][:80]}...")
            self._log(f"Size: {p['width']}x{p['height']}, Frames: {p['frames']}, FPS: {p['fps']}")
            self._log(f"Seed: {p['seed']}, Steps: s1={p['s1_steps']} s2={p['s2_steps']}")
            self._log(f"Preview: {'ON' if p['preview'] else 'OFF'} (every {p.get('preview_every',2)} steps)")
            self._update_mem()

            # Load tiny decoder if preview enabled
            tiny = None
            if p["preview"]:
                tiny = self._load_tiny_decoder()
                self._update_mem()

            # Find LTX-2.5 model
            MODEL_DIR = None
            snap_dir = HOME / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots"
            if snap_dir.exists():
                snaps = sorted(snap_dir.glob("*"))
                if snaps:
                    MODEL_DIR = snaps[-1]
            if MODEL_DIR is None:
                self._log_err("LTX-2.5 model not found in HF cache")
                return

            self._log_info(f"Model: {MODEL_DIR.name[:20]}...")

            # --- Two-Mac split ---
            if p.get("split"):
                self._log_step("Setting up two-Mac split over Thunderbolt...")
                split_state = _setup_split(
                    p.get("split_at", SPLIT_DEFAULT),
                    p.get("split_last", SPLIT_LAST),
                    MODEL_DIR,
                    log_fn=self._log_info,
                )
                if split_state is None:
                    self._log_err("Two-Mac split setup failed — aborting")
                    return
                self._update_mem()
            else:
                self._log_info("Single Mac mode (no split)")

            # Encode prompt
            self._log_info("Encoding prompt with Gemma 4...")
            t0 = time.time()
            from ltx_pipelines_mlx.distilled import DistilledPipeline
            from ltx25_common import pre_encode

            class _Preview(DistilledPipeline):
                _emb = {}
                def _load_text_encoder(self): pass
                def _encode_text(self, p_text, **kw): return self._emb[p_text]
                def load(self):
                    super().load()
                    self.dit.set_compute_dtype(mx.bfloat16)

            pipe = _Preview(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True, distilled=True)
            pre_encode(pipe, [p["prompt"]])
            dt_enc = time.time() - t0
            self._log_time(f"Prompt encoded in {dt_enc:.1f}s")
            self._update_mem()

            if self._stop:
                self._log_warn("Stopped before generation")
                return

            # Run generation via generate_two_stage with return_stage1
            self._log_info("Starting two-stage generation...")
            total_steps = p["s1_steps"] + p["s2_steps"]
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_path = str(OUTDIR / f"ltx25_{stamp}_s{p['seed']}.mp4")

            # --- Stage 1 ---
            self._log_step(f"Stage 1: {p['s1_steps']} steps at half resolution...")
            t_s1 = time.time()

            stage1_result, num_frames, r_height, r_width = pipe._stage1(
                p["prompt"],
                p["height"], p["width"],
                p["frames"],
                frame_rate=p["fps"],
                seed=p["seed"],
                stage1_steps=p["s1_steps"],
                image=None, images=None, prompt_relay=None,
                generated_keyframes=0,
                enable_teacache=False,
            )

            dt_s1 = time.time() - t_s1
            self._log_time(f"Stage 1 done in {dt_s1:.1f}s ({r_width}x{r_height}, {num_frames} frames)")
            self._js(f"setProgress({p['s1_steps']/total_steps*100:.0f})")
            self._update_mem()

            # Preview stage 1
            if tiny is not None:
                self._log_info("TAEHV preview of stage 1 half-res latent...")
                half = pipe.video_patchifier.unpatchify(stage1_result.video_tokens, stage1_result.latent_dims)
                self._taehv_preview(tiny, half, "S1", mx)

            if self._stop:
                self._log_warn("Stopped after stage 1")
                return

            # --- Upsample + Stage 2 ---
            self._log_step(f"Stage 2: {p['s2_steps']} steps at full resolution...")
            t_s2 = time.time()

            video_half = pipe.video_patchifier.unpatchify(stage1_result.video_tokens, stage1_result.latent_dims)
            video_upscaled = pipe._upsample_latent(video_half)
            self._log_info(f"Latent upsampled: {list(video_upscaled.shape)}")

            video, audio = pipe._stage2(
                stage1_result, video_upscaled,
                num_frames=num_frames,
                frame_rate=p["fps"],
                seed=p["seed"],
                stage2_steps=p["s2_steps"],
                extra_conditionings=[],
            )

            dt_s2 = time.time() - t_s2
            self._log_time(f"Stage 2 done in {dt_s2:.1f}s")
            self._js(f"setProgress(100)")
            self._update_mem()

            # Preview stage 2
            if tiny is not None:
                self._log_info("TAEHV preview of stage 2 full-res latent...")
                self._taehv_preview(tiny, video, "S2", mx)

            # --- Save latents to disk ---
            latent_path = str(LATENT_DIR / f"ltx25_{stamp}_s{p['seed']}.safetensors")
            self._log_info(f"Saving latents to {latent_path}...")
            mx.save_safetensors(latent_path, {"video": video, "audio": audio})
            self._last_latent_path = latent_path
            v_gb = video.nbytes / 1e9
            a_gb = audio.nbytes / 1e9 if audio is not None else 0
            self._log_info(f"Latents saved: video={list(video.shape)} ({v_gb:.2f} GB) audio={list(audio.shape) if audio is not None else 'none'} ({a_gb:.2f} GB)")
            # Save metadata alongside
            meta_path = latent_path.replace(".safetensors", ".json")
            import json as _json
            with open(meta_path, "w") as _f:
                _json.dump({"prompt": p["prompt"], "width": p["width"], "height": p["height"],
                            "frames": p["frames"], "fps": p["fps"], "seed": p["seed"],
                            "s1_steps": p["s1_steps"], "s2_steps": p["s2_steps"],
                            "num_frames": num_frames}, _f)
            self._js(f"onLatentSaved('{Path(latent_path).name}')")

            if self._stop:
                self._log_warn("Stopped before VAE decode — latents saved, use Decode Last")
                return

            # --- Full VAE decode ---
            self._log_step("Full VAE decode + save...")
            t_vae = time.time()
            pipe._decode_and_save_video(video, audio, out_path, frame_rate=p["fps"], seed=p["seed"])
            dt_vae = time.time() - t_vae
            self._log_time(f"VAE decode + save in {dt_vae:.1f}s")

            # Show final frame from output video
            try:
                from PIL import Image
                result = subprocess.run(
                    ["ffmpeg", "-i", out_path, "-vframes", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                    capture_output=True, timeout=10)
                if result.returncode == 0:
                    img = Image.open(io.BytesIO(result.stdout))
                    b64 = _img_to_b64(img)
                    self._js(f"showFinalFrame('{b64}')")
            except Exception:
                pass

            t_gen = time.time() - t0
            self._log_info("=" * 60)
            self._log_info(f"DONE: {out_path}")
            self._log_time(f"Total: {t_gen:.1f}s (enc={dt_enc:.1f} s1={dt_s1:.1f} s2={dt_s2:.1f} vae={dt_vae:.1f})")
            self._update_mem()
            self._log_info("=" * 60)

        except Exception as e:
            self._log_err(f"ERROR: {e}")
            import traceback
            self._log_err(traceback.format_exc())
        finally:
            self.running = False
            self._js("onDone()")


def main():
    preview_checked = "checked" if TAEHV_WEIGHTS else ""
    # Check if TB split is available
    remote_ip, local_ip, _ = _resolve_tb()
    split_available = remote_ip is not None and local_ip is not None and SPLIT_DIR.exists()
    split_checked = "checked" if split_available else ""
    html = HTML.replace("__PREVIEW_CHECKED__", preview_checked).replace("__SPLIT_CHECKED__", split_checked)

    api = Api()
    window = webview.create_window(
        "LTX-2.5 + TAEHV Preview",
        html=html,
        js_api=api,
        width=1200, height=850,
        min_size=(900, 600),
        background_color="#111111",
    )
    api.window = window
    atexit.register(_teardown_split)
    webview.start(debug=False)


if __name__ == "__main__":
    main()
