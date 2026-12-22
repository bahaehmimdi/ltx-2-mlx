"""LTX-2.5 Unified GUI — T2V / I2V / V2V + Retake / Extend / LoRAs / Audio
pywebview panel with tabs
"""
import sys, os, time, gc, functools, subprocess, wave, threading, json, shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "packages/ltx-core-mlx/src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "packages/ltx-pipelines-mlx/src"))

import mlx.core as mx
import numpy as np
from pathlib import Path
from PIL import Image
import webview

MODEL_DIR = Path(os.path.dirname(__file__)) / "models/ltx-2.5-mlx-bf16-distilled"
OUT_DIR = Path(os.path.expanduser("~/outputs/ltx25_gui"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR = OUT_DIR / "frames"
FRAME_DIR.mkdir(parents=True, exist_ok=True)

LORA_SCAN_DIRS = [
    Path(os.path.expanduser("~/Documents")),
    Path(os.path.expanduser("~/models-loras")),
    Path(os.path.expanduser("~/models-loras/converted/ltx")),
    Path(os.path.expanduser("~/models-loras/Instagirlv2.5")),
    Path(os.path.expanduser("~/Downloads/Instagirlv2.5")),
    Path(os.path.expanduser("~/Desktop/LoRAs by model")),
]

STAGE_2_SIGMAS = [0.909375, 0.725, 0.421875, 0.0]


def scan_ltx_loras(scan_dirs):
    from safetensors import safe_open
    steps = {"none (distilled default)": {"file": None, "sigmas": [1.0, 0.909375, 0.725, 0.421875, 0.0]}}
    characters = {"none": {"file": None, "trigger": ""}}
    effects = {"none": {"file": None}}
    seen_paths = set()
    for scan_dir in scan_dirs:
        if not scan_dir.is_dir():
            continue
        for root, _, files in os.walk(str(scan_dir)):
            for fname in files:
                if not fname.endswith(".safetensors"):
                    continue
                fpath = Path(root) / fname
                real = fpath.resolve()
                if real in seen_paths:
                    continue
                if fpath.is_symlink():
                    target = str(os.readlink(str(fpath)))
                    if target.startswith("/Volumes/"):
                        continue
                seen_paths.add(real)
                try:
                    with safe_open(str(fpath), framework="numpy") as sf:
                        keys = list(sf.keys())
                        has_lora = any("lora_A" in k or "lora_down" in k for k in keys)
                        has_ltx = any(".attn1." in k and "diffusion_model" in k for k in keys)
                        if not (has_lora and has_ltx):
                            continue
                        meta = sf.metadata() or {}
                        sigmas_str = meta.get("sigmas", "")
                        meta_name = meta.get("name", meta.get("ss_output_name", ""))
                        size_mb = fpath.stat().st_size / 1e6
                        abs_path = str(fpath)
                        fname_lower = fname.lower()
                        if "stage2" in fname_lower or "stage_2" in fname_lower:
                            label = fpath.stem.replace("_", " ").replace("comfyui", "").strip()
                            effects[label] = {"file": abs_path}
                        elif sigmas_str and ("step" in fname_lower or "distill" in fname_lower):
                            sigmas = [float(s.strip()) for s in sigmas_str.split(",")]
                            n_steps = len(sigmas) - 1
                            label = f"{n_steps}-step"
                            steps[label] = {"file": abs_path, "sigmas": sigmas}
                        else:
                            display = fpath.stem
                            generic_names = {"model", "epoch_1", "epoch_2", "epoch_3", "checkpoint"}
                            if meta_name and meta_name.lower().replace(" ", "_") not in generic_names and meta_name != fname:
                                display = meta_name
                            display = display.replace("_", " ").replace("LTX2.5", "").replace("LTX2.3", "")
                            display = display.replace("ltx25", "").replace("ltx23", "").replace(".safetensors", "")
                            display = display.replace("comfyui", "").strip()
                            if not display or display.lower() == "model":
                                display = fpath.parent.name.replace("-mlx", "").replace("_", " ")
                            trig_clean = display.lower().replace("lora", "")
                            for rm in ["ltx23", "ltx25", "ltx 2.3", "ltx 2.5", "v1", "v2", "v3",
                                        "32rank", "64rank", "128rank", "mlx", "safetensors",
                                        "000000500", "000001000", "000002500", "steps", "rank"]:
                                trig_clean = trig_clean.replace(rm, "")
                            trigger = " ".join(trig_clean.strip().split()[:2])
                            characters[f"{display} ({size_mb:.0f}MB)"] = {"file": abs_path, "trigger": trigger}
                except Exception:
                    continue
    print(f"Detected LTX LoRAs: {len(steps)-1} step, {len(characters)-1} character, {len(effects)-1} effect")
    return {"steps": steps, "characters": characters, "effects": effects}


LORAS = scan_ltx_loras(LORA_SCAN_DIRS)

HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>LTX-2.5 Studio</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:#1a1a2e;color:#e0e0e0;padding:12px;font-size:13px}
h1{font-size:18px;color:#7c83ff;margin-bottom:8px}
.tabs{display:flex;gap:2px;margin-bottom:10px}
.tab{padding:8px 18px;background:#16213e;border:1px solid #333;border-bottom:none;border-radius:8px 8px 0 0;cursor:pointer;font-size:13px;font-weight:600;color:#888;transition:all .2s}
.tab.active{background:#0f3460;color:#7c83ff;border-color:#7c83ff}
.tab-content{display:none;padding:10px;background:#0f3460;border:1px solid #333;border-radius:0 8px 8px 8px;margin-bottom:10px}
.tab-content.active{display:block}
.row{display:flex;gap:10px;margin-bottom:8px;align-items:flex-start}
.col{flex:1;display:flex;flex-direction:column;gap:3px}
label{font-size:11px;color:#aaa;font-weight:600;text-transform:uppercase;letter-spacing:0.5px}
select,input[type=text],input[type=number],textarea{
  background:#16213e;border:1px solid #333;color:#e0e0e0;padding:6px 8px;border-radius:5px;font-size:12px;width:100%}
textarea{resize:vertical;min-height:60px;font-family:inherit}
select:focus,input:focus,textarea:focus{outline:none;border-color:#7c83ff}
.lora-item{display:flex;align-items:center;gap:5px;background:#16213e;padding:4px 8px;border-radius:4px;margin-bottom:3px}
.lora-item input[type=checkbox]{accent-color:#7c83ff;flex-shrink:0}
.lora-item .ln{font-size:11px;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lora-item input[type=range]{width:55px;accent-color:#7c83ff}
.lora-item .ls{font-size:10px;color:#7c83ff;width:26px;text-align:center}
button{background:#7c83ff;color:#fff;border:none;padding:8px 20px;border-radius:5px;font-size:13px;
  cursor:pointer;font-weight:600;transition:all .2s}
button:hover{background:#6a71e0}
button:disabled{background:#444;cursor:not-allowed}
.btn-row{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.btn-secondary{background:#2d6a4f;font-size:12px;padding:6px 14px}
.btn-secondary:hover{background:#40916c}
.btn-danger{background:#e74c3c;font-size:12px;padding:6px 14px}
.btn-danger:hover{background:#c0392b}
#status{margin-top:6px;padding:8px;background:#0f3460;border-radius:5px;font-size:11px;
  min-height:36px;white-space:pre-wrap;max-height:120px;overflow-y:auto;border:1px solid #333}
.progress-wrap{margin-top:6px;background:#16213e;border-radius:5px;overflow:hidden;height:24px;position:relative;display:none}
.progress-bar{height:100%;background:linear-gradient(90deg,#7c83ff,#a78bfa);transition:width .3s;border-radius:5px}
.progress-text{position:absolute;top:0;left:0;right:0;bottom:0;display:flex;align-items:center;
  justify-content:center;font-size:11px;font-weight:600;color:#fff;text-shadow:0 1px 2px rgba(0,0,0,.5)}
#preview{margin-top:8px;text-align:center}
#preview video{max-width:100%;max-height:350px;border-radius:6px;border:1px solid #333;background:#000}
.toggle-row{display:flex;align-items:center;gap:6px;margin-bottom:3px}
.toggle{position:relative;width:32px;height:18px;cursor:pointer;flex-shrink:0}
.toggle input{opacity:0;width:0;height:0}
.toggle .sl{position:absolute;top:0;left:0;right:0;bottom:0;background:#333;border-radius:9px;transition:.3s}
.toggle input:checked+.sl{background:#7c83ff}
.toggle .sl:before{content:"";position:absolute;height:12px;width:12px;left:3px;bottom:3px;background:#fff;border-radius:50%;transition:.3s}
.toggle input:checked+.sl:before{transform:translateX(14px)}
.drop-zone{border:2px dashed #444;border-radius:8px;padding:20px;text-align:center;color:#666;cursor:pointer;transition:all .2s;min-height:60px;display:flex;align-items:center;justify-content:center}
.drop-zone:hover,.drop-zone.dragover{border-color:#7c83ff;color:#7c83ff}
.drop-zone img,.drop-zone video{max-height:100px;border-radius:4px;margin-top:6px}
.audio-opts{background:#16213e;padding:6px 8px;border-radius:5px;margin-top:4px}
.audio-opts label{font-size:10px}
.lastframe-preview{margin-top:4px;text-align:center}
.lastframe-preview img{max-height:60px;border-radius:4px;border:1px solid #333}
</style></head><body>
<h1>LTX-2.5 Studio</h1>

<div class="tabs">
  <div class="tab active" onclick="switchTab('t2v')">T2V</div>
  <div class="tab" onclick="switchTab('i2v')">I2V</div>
  <div class="tab" onclick="switchTab('v2v')">V2V</div>
  <div class="tab" onclick="switchTab('colorize')" style="color:#e67e22">Colorize</div>
</div>

<!-- T2V Tab -->
<div class="tab-content active" id="tab_t2v">
  <div class="row">
    <div class="col" style="flex:3"><label>Prompt</label>
      <textarea id="t2v_prompt" placeholder="Describe your video..."></textarea></div>
    <div class="col" style="flex:1"><label>Seed</label>
      <input type="number" id="t2v_seed" value="42">
      <label style="margin-top:4px">Frames</label>
      <input type="number" id="t2v_frames" value="97" min="9" max="257" step="8"></div>
  </div>
</div>

<!-- I2V Tab -->
<div class="tab-content" id="tab_i2v">
  <div class="row">
    <div class="col" style="flex:2"><label>Prompt</label>
      <textarea id="i2v_prompt" placeholder="Describe the motion..."></textarea></div>
    <div class="col" style="flex:1">
      <label>Reference Image</label>
      <div class="drop-zone" id="i2v_drop" onclick="pickFile('i2v')">
        Drop image or click to browse</div>
      <input type="file" id="i2v_file" accept="image/*" style="display:none" onchange="onFilePick('i2v',this)">
    </div>
    <div class="col" style="flex:0.6"><label>Seed</label>
      <input type="number" id="i2v_seed" value="42">
      <label style="margin-top:4px">Frames</label>
      <input type="number" id="i2v_frames" value="97" min="9" max="257" step="8"></div>
  </div>
</div>

<!-- V2V Tab -->
<div class="tab-content" id="tab_v2v">
  <div class="row">
    <div class="col" style="flex:2"><label>Prompt</label>
      <textarea id="v2v_prompt" placeholder="Describe the transformation..."></textarea></div>
    <div class="col" style="flex:1">
      <label>Source Video</label>
      <div class="drop-zone" id="v2v_drop" onclick="pickFile('v2v')">
        Drop video or click to browse</div>
      <input type="file" id="v2v_file" accept="video/*" style="display:none" onchange="onFilePick('v2v',this)">
    </div>
    <div class="col" style="flex:0.6"><label>Seed</label>
      <input type="number" id="v2v_seed" value="42">
      <label style="margin-top:4px">Strength</label>
      <input type="number" id="v2v_strength" value="0.6" min="0.1" max="1.0" step="0.05">
    </div>
  </div>
</div>

<!-- Colorize Tab -->
<div class="tab-content" id="tab_colorize">
  <div class="row">
    <div class="col" style="flex:2"><label>Prompt (COLORIZE format)</label>
      <textarea id="colorize_prompt" placeholder="Reference shows a grayscale scene of... Edited shows the same scene with natural colors restored. COLORIZE vivid colors..."></textarea></div>
    <div class="col" style="flex:1">
      <label>Source Video</label>
      <div class="drop-zone" id="colorize_drop" onclick="pickFile('colorize')">
        Drop video or click to browse</div>
      <input type="file" id="colorize_file" accept="video/*" style="display:none" onchange="onFilePick('colorize',this)">
    </div>
    <div class="col" style="flex:0.6"><label>Seed</label>
      <input type="number" id="colorize_seed" value="42">
      <label style="margin-top:4px">LoRA Strength</label>
      <input type="number" id="colorize_lora_str" value="1.0" min="0.5" max="1.5" step="0.05">
      <label style="margin-top:4px">Frames</label>
      <input type="number" id="colorize_frames" value="121" min="9" max="257" step="8">
    </div>
  </div>
  <div class="row">
    <div class="col"><label>Resolution</label>
      <select id="colorize_res">
        <option value="544,960" selected>960x544 (landscape)</option>
        <option value="960,544">544x960 (portrait)</option>
        <option value="480,704">704x480</option>
      </select></div>
    <div class="col">
      <div class="toggle-row"><label class="toggle"><input type="checkbox" id="colorize_single_stage" checked><span class="sl"></span></label><label>Single stage (recommended)</label></div>
    </div>
  </div>
</div>

<!-- Shared Settings -->
<div class="row">
  <div class="col"><label>Steps LoRA</label><select id="steps_lora"></select></div>
  <div class="col"><label>Character</label><select id="character"></select></div>
  <div class="col"><label>Effect</label><select id="effect"></select></div>
  <div class="col"><label>Resolution (half)</label>
    <select id="resolution">
      <option value="352,240">352x240 (->704x480)</option>
      <option value="240,352">240x352 (->480x704)</option>
      <option value="288,288">288x288 (->576x576)</option>
    </select></div>
</div>

<div class="row">
  <div class="col">
    <div class="toggle-row"><label class="toggle"><input type="checkbox" id="enable_stage2" checked><span class="sl"></span></label><label>Stage 2 refine</label></div>
    <div class="toggle-row"><label class="toggle"><input type="checkbox" id="enable_audio" checked><span class="sl"></span></label><label>Audio</label></div>
  </div>
  <div class="col">
    <div class="audio-opts">
      <label>Audio: Fade in</label><input type="number" id="audio_fade_in" value="0" min="0" max="5000" step="100" style="width:60px"> ms
      <label style="margin-left:8px">Fade out</label><input type="number" id="audio_fade_out" value="300" min="0" max="5000" step="100" style="width:60px"> ms
      <label style="margin-left:8px">Volume</label><input type="range" id="audio_volume" min="0" max="200" value="100" style="width:60px"><span id="audio_vol_lbl">100%</span>
    </div>
  </div>
</div>

<div class="row">
  <div class="col"><label>Extra LoRAs</label><div id="extra_loras"></div></div>
</div>

<div class="btn-row">
  <button id="btn_generate" onclick="doGenerate('generate')">Generate</button>
  <button class="btn-secondary" id="btn_retake" onclick="doGenerate('retake')" disabled>Retake (new seed)</button>
  <button class="btn-secondary" id="btn_extend" onclick="doGenerate('extend')" disabled>Extend</button>
  <button class="btn-danger" id="btn_stop" onclick="pywebview.api.stop()" disabled>Stop</button>
</div>

<div class="lastframe-preview" id="lastframe_box" style="display:none">
  <span style="font-size:10px;color:#aaa">Last frame:</span>
  <img id="lastframe_img" src="">
</div>

<div class="progress-wrap" id="progress_wrap">
  <div class="progress-bar" id="progress_bar" style="width:0%"></div>
  <div class="progress-text" id="progress_text">0%</div>
</div>
<div id="status">Ready</div>
<div id="preview"></div>

<script>
const LORAS = LORAS_JSON_PLACEHOLDER;
let currentTab = 't2v';
let lastFramePath = null;
let lastParams = null;
let inputFiles = {i2v: null, v2v: null, colorize: null};
let genStart = 0;

function switchTab(tab) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelector('.tab:nth-child(' + ({t2v:1,i2v:2,v2v:3,colorize:4}[tab]) + ')').classList.add('active');
  document.getElementById('tab_'+tab).classList.add('active');
  currentTab = tab;
}

function pickFile(mode) { document.getElementById(mode+'_file').click(); }
function onFilePick(mode, input) {
  if (!input.files[0]) return;
  const f = input.files[0];
  inputFiles[mode] = f.name;
  const drop = document.getElementById(mode+'_drop');
  if (mode === 'i2v') drop.innerHTML = '<img src="'+URL.createObjectURL(f)+'">';
  else drop.innerHTML = '<video src="'+URL.createObjectURL(f)+'" style="max-height:80px" autoplay muted loop></video>';
}

function init() {
  ['steps_lora','character','effect'].forEach(id => {
    const sel = document.getElementById(id);
    const cat = id === 'steps_lora' ? 'steps' : id === 'character' ? 'characters' : 'effects';
    Object.keys(LORAS[cat]).forEach(k => {
      const o = document.createElement('option'); o.value=k; o.text=k; sel.add(o);
    });
  });
  const container = document.getElementById('extra_loras');
  const all = {};
  ['characters','effects'].forEach(cat => {
    Object.entries(LORAS[cat]).forEach(([k,v]) => { if (v.file && k!=='none') all[k]=v.file; });
  });
  Object.entries(all).forEach(([name,path]) => {
    const div = document.createElement('div'); div.className='lora-item';
    const cb = document.createElement('input'); cb.type='checkbox'; cb.dataset.path=path; cb.className='lora-cb';
    const lbl = document.createElement('span'); lbl.className='ln'; lbl.textContent=name; lbl.title=path;
    const sl = document.createElement('input'); sl.type='range'; sl.min='0'; sl.max='2.0'; sl.step='0.1'; sl.value='1.0'; sl.className='lora-slider';
    const sv = document.createElement('span'); sv.className='ls'; sv.textContent='1.0';
    sl.oninput = () => { sv.textContent = parseFloat(sl.value).toFixed(1); };
    div.append(cb,lbl,sl,sv); container.appendChild(div);
  });
  document.getElementById('audio_volume').oninput = function() {
    document.getElementById('audio_vol_lbl').textContent = this.value+'%';
  };
  // drag-drop
  ['i2v','v2v','colorize'].forEach(mode => {
    const dz = document.getElementById(mode+'_drop');
    dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
    dz.addEventListener('drop', e => {
      e.preventDefault(); dz.classList.remove('dragover');
      if (e.dataTransfer.files[0]) {
        const inp = document.getElementById(mode+'_file');
        inp.files = e.dataTransfer.files;
        onFilePick(mode, inp);
      }
    });
  });
}

function log(msg) { const s=document.getElementById('status'); s.textContent+=msg+'\n'; s.scrollTop=s.scrollHeight; }
function setProgress(pct,label) {
  const w=document.getElementById('progress_wrap'),b=document.getElementById('progress_bar'),t=document.getElementById('progress_text');
  w.style.display='block'; b.style.width=pct+'%';
  const el=(Date.now()-genStart)/1000; let eta='';
  if(pct>0&&pct<100){const r=(el/pct)*(100-pct);const m=Math.floor(r/60),s=Math.floor(r%60);eta=' — ETA '+(m>0?m+'m':'')+s+'s';}
  t.textContent=(label||Math.round(pct)+'%')+eta;
}
function showVideo(path) {
  document.getElementById('preview').innerHTML='<video controls autoplay loop src="file://'+path+'?'+Date.now()+'"></video>';
}
function setLastFrame(path) {
  lastFramePath=path;
  if(path){
    document.getElementById('lastframe_box').style.display='block';
    document.getElementById('lastframe_img').src='file://'+path+'?'+Date.now();
    document.getElementById('btn_extend').disabled=false;
  }
}

function getParams(action) {
  const tab = currentTab;
  const extraLoras = [];
  document.querySelectorAll('.lora-cb:checked').forEach(cb => {
    const item=cb.closest('.lora-item');
    extraLoras.push({path:cb.dataset.path, strength:parseFloat(item.querySelector('.lora-slider').value)});
  });
  const p = {
    mode: tab,
    action: action,
    prompt: document.getElementById(tab+'_prompt').value,
    seed: parseInt(document.getElementById(tab+'_seed').value),
    frames: tab==='v2v' ? 0 : parseInt(document.getElementById(tab+'_frames').value),
    steps_lora: document.getElementById('steps_lora').value,
    character: document.getElementById('character').value,
    effect: document.getElementById('effect').value,
    resolution: document.getElementById('resolution').value,
    enable_stage2: document.getElementById('enable_stage2').checked,
    enable_audio: document.getElementById('enable_audio').checked,
    extra_loras: extraLoras,
    audio_fade_in: parseInt(document.getElementById('audio_fade_in').value),
    audio_fade_out: parseInt(document.getElementById('audio_fade_out').value),
    audio_volume: parseInt(document.getElementById('audio_volume').value),
  };
  if (tab==='v2v') p.v2v_strength = parseFloat(document.getElementById('v2v_strength').value);
  if (tab==='colorize') {
    p.colorize_lora_str = parseFloat(document.getElementById('colorize_lora_str').value);
    p.colorize_single_stage = document.getElementById('colorize_single_stage').checked;
    const cr = document.getElementById('colorize_res').value.split(',');
    p.colorize_height = parseInt(cr[0]);
    p.colorize_width = parseInt(cr[1]);
    p.frames = parseInt(document.getElementById('colorize_frames').value);
  }
  if (action==='extend' && lastFramePath) p.extend_frame = lastFramePath;
  if (action==='retake' && lastParams) {
    p.prompt = lastParams.prompt;
    p.seed = lastParams.seed + 1;
    document.getElementById(tab+'_seed').value = p.seed;
  }
  return p;
}

async function doGenerate(action) {
  const btns=['btn_generate','btn_retake','btn_extend'];
  btns.forEach(b=>document.getElementById(b).disabled=true);
  document.getElementById('btn_stop').disabled=false;
  document.getElementById('status').textContent='';
  document.getElementById('preview').innerHTML='';
  genStart=Date.now();
  setProgress(0,'Starting...');

  const params = getParams(action);
  // For i2v/v2v/colorize, resolve input file path via pywebview
  if (params.mode==='i2v') {
    const fp = document.getElementById('i2v_file');
    if (fp.files[0]) params.input_file = fp.files[0].name;
  } else if (params.mode==='v2v') {
    const fp = document.getElementById('v2v_file');
    if (fp.files[0]) params.input_file = fp.files[0].name;
  } else if (params.mode==='colorize') {
    const fp = document.getElementById('colorize_file');
    if (fp.files[0]) params.input_file = fp.files[0].name;
  }

  log('Mode: '+params.mode+' | Action: '+action);
  try {
    const result = await pywebview.api.generate(params);
    if (result.error) { log('ERROR: '+result.error); setProgress(0,'Error'); }
    else {
      setProgress(100,'Done!');
      log('Done! '+result.total_time);
      if (result.video_path) showVideo(result.video_path);
      if (result.last_frame) setLastFrame(result.last_frame);
      lastParams = params;
      document.getElementById('btn_retake').disabled=false;
    }
  } catch(e) { log('Error: '+e); setProgress(0,'Error'); }
  document.getElementById('btn_generate').disabled=false;
  document.getElementById('btn_stop').disabled=true;
}

init();
</script></body></html>"""


class Api:
    def __init__(self, window):
        self.window = window
        self._stop = False
        self._cached_prompt = None
        self._cached_v_pos = None
        self._cached_a_pos = None
        self._last_frame_path = None
        self._input_paths = {}

    def _log(self, msg):
        self.window.evaluate_js(f"log({json.dumps(str(msg))})")

    def _progress(self, pct, label=""):
        self.window.evaluate_js(f"setProgress({pct},{json.dumps(label)})")

    def stop(self):
        self._stop = True
        self._log("Stop requested...")

    def select_file(self, mode):
        ftypes = ('Image Files (*.png;*.jpg;*.jpeg;*.webp)',) if mode == 'i2v' else ('Video Files (*.mp4;*.mov;*.avi;*.webm)',)
        result = self.window.create_file_dialog(webview.FileDialog.OPEN, file_types=ftypes)
        if result and len(result) > 0:
            self._input_paths[mode] = result[0]
            return result[0]
        return None

    def generate(self, params):
        self._stop = False
        try:
            if params.get("mode") == "colorize":
                return self._colorize_impl(params)
            return self._generate_impl(params)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"error": str(e)}

    COLORIZE_LORA = str(Path.home() / "Documents/ltx-2.3-22b-ic-lora-colorization-0.9.safetensors")

    def _colorize_impl(self, params):
        """Colorize: grayscale → IC-LoRA reference conditioning (T2V + appended ref tokens)."""
        from ltx_core_mlx.model.transformer.model import X0Model
        from ltx_core_mlx.loader.block_streaming import StreamingLTXModel
        from ltx_core_mlx.conditioning.types.latent_cond import LatentState, noise_latent_state
        from ltx_core_mlx.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
        from ltx_core_mlx.utils.positions import compute_video_positions
        from ltx_core_mlx.components.patchifiers import compute_video_latent_shape, VideoLatentPatchifier
        from ltx_pipelines_mlx.utils.samplers import denoise_loop

        t_total = time.time()
        input_path = self._input_paths.get("colorize") or params.get("input_file")
        if not input_path:
            return {"error": "No source video selected"}

        prompt = params.get("prompt", "").strip()
        if not prompt:
            return {"error": "Prompt required (use COLORIZE format)"}

        lora_str = params.get("colorize_lora_str", 1.0)
        single_stage = params.get("colorize_single_stage", True)
        H_half = (params.get("colorize_height", 544) // 32) * 32
        W_half = (params.get("colorize_width", 960) // 32) * 32
        n_frames = params.get("frames", 121)
        n_frames = round((n_frames - 1) / 8) * 8 + 1
        n_frames = max(9, min(257, n_frames))
        seed = params.get("seed", 42)

        # Step 1: convert video to grayscale
        self._progress(2, "Converting to grayscale...")
        self._log("Converting video to grayscale...")
        gray_path = str(OUT_DIR / "colorize_gray.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", input_path, "-vf", "format=gray",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", gray_path],
            capture_output=True)
        if not os.path.exists(gray_path):
            return {"error": "ffmpeg grayscale conversion failed"}
        self._log(f"Grayscale: {gray_path}")

        # Step 2: encode prompt (streamed Gemma)
        self._progress(5, "Encoding prompt...")
        v_pos, a_pos = self._encode_prompt(prompt, False)
        if self._stop: return {"error": "Stopped"}

        # Step 3: encode grayscale as reference conditioning
        self._progress(15, "Encoding reference video...")
        self._log(f"Encoding grayscale reference @ {W_half}x{H_half}...")
        ref_bcfhw, ref_n_frames = self._encode_video_frames(gray_path, H_half, W_half)
        lF, lH, lW = compute_video_latent_shape(ref_n_frames, H_half, W_half)
        ref_positions = compute_video_positions(ref_bcfhw.shape[2], ref_bcfhw.shape[3], ref_bcfhw.shape[4])
        ref_tokens = ref_bcfhw.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)
        mx.eval(ref_tokens, ref_positions)
        del ref_bcfhw; gc.collect(); mx.clear_cache()
        self._log(f"  Reference: {ref_tokens.shape[1]} tokens")

        ref_cond = VideoConditionByReferenceLatent(
            reference_latent=ref_tokens,
            reference_positions=ref_positions,
            downscale_factor=1,
            strength=1.0,
        )

        # Step 4: build T2V state + apply reference conditioning + noise
        N1 = lF * lH * lW
        C = 128
        video_positions = compute_video_positions(lF, lH, lW, frame_rate=24.0)
        mx.eval(video_positions)

        state = LatentState(
            latent=mx.zeros((1, N1, C), dtype=mx.bfloat16),
            clean_latent=mx.zeros((1, N1, C), dtype=mx.bfloat16),
            denoise_mask=mx.ones((1, N1, 1), dtype=mx.bfloat16),
            positions=video_positions,
        )
        state = ref_cond.apply(state, (lF, lH, lW))
        state = noise_latent_state(state, sigma=1.0, seed=seed)
        mx.eval(state.latent, state.clean_latent, state.denoise_mask)
        if state.positions is not None: mx.eval(state.positions)
        if state.attention_mask is not None: mx.eval(state.attention_mask)
        del ref_tokens, ref_positions, ref_cond; gc.collect(); mx.clear_cache()
        self._log(f"Latent: F={lF}, H={lH}, W={lW}, gen={N1}, total={state.latent.shape[1]}")

        n_audio = round(n_frames / 24.0 * 25)
        audio_shape = (1, n_audio, C)
        audio_state = LatentState(
            latent=mx.zeros(audio_shape, dtype=mx.bfloat16),
            clean_latent=mx.zeros(audio_shape, dtype=mx.bfloat16),
            denoise_mask=mx.zeros((1, audio_shape[1], 1), dtype=mx.bfloat16),
        )

        # Step 5: load DiT with colorization LoRA + denoise
        self._progress(25, "Loading DiT + LoRA...")
        step_cfg = {"file": None, "sigmas": [1.0, 0.909375, 0.725, 0.421875, 0.0]}
        s1_paths = [str(MODEL_DIR / "transformer-distilled.safetensors")]
        from ltx_core_mlx.loader.block_streaming import BlockLoraSource
        from ltx_core_mlx.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP, LTXV_LORA_BLOCK_PREFIX
        s1_sources = [BlockLoraSource(
            lora_path=Path(self.COLORIZE_LORA),
            block_prefix=LTXV_LORA_BLOCK_PREFIX,
            strength=lora_str,
            sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
        )]
        config, dit, streamer = self._load_dit_streamed(s1_paths)
        model = StreamingLTXModel(dit, streamer, lora_sources=s1_sources)
        x0model = X0Model(model)
        mx.eval(model.parameters())
        mx.set_cache_limit(0)

        sigmas = step_cfg["sigmas"]
        self._progress(30, f"Denoising ({len(sigmas)-1} steps)...")
        self._log(f"IC-LoRA colorize: {len(sigmas)-1} steps, LoRA={lora_str}")
        t0 = time.time()
        result = denoise_loop(
            model=x0model, video_state=state, audio_state=audio_state,
            video_text_embeds=v_pos, audio_text_embeds=a_pos,
            sigmas=sigmas, video_positions=None, show_progress=False,
        )
        mx.eval(result.video_latent)
        dt = time.time() - t0
        self._progress(70, f"Denoised in {dt:.0f}s")
        self._log(f"Denoised in {dt:.0f}s")

        gen_video = result.video_latent[:, :N1, :]
        del x0model, model, streamer, dit, result, state, audio_state
        gc.collect(); mx.clear_cache()

        # Step 6: decode + mux
        H_full, W_full = lH, lW
        mp4_path, last_frame = self._decode_video_and_mux(gen_video, None, lF, H_full, W_full, C, params)
        elapsed = time.time() - t_total
        self._progress(100, f"Done ({elapsed:.0f}s)")
        self._log(f"Colorized: {mp4_path} ({elapsed:.0f}s)")
        return {"video_path": mp4_path, "total_time": f"{elapsed:.0f}s"}

    def _load_vae_encoder(self):
        from ltx_core_mlx.model.video_vae.video_vae import VideoEncoder
        vae_enc = VideoEncoder()
        vae_w = mx.load(str(MODEL_DIR / "vae_encoder.safetensors"))
        stripped = {}
        for k, v in vae_w.items():
            if k.startswith("vae_encoder."): stripped[k[len("vae_encoder."):]] = v
            elif k.startswith("_"): stripped[k[1:]] = v
            else: stripped[k] = v
        vae_enc.load_weights(list(stripped.items()), strict=False)
        mx.eval(vae_enc.per_channel_statistics.parameters())
        del vae_w, stripped; gc.collect(); mx.clear_cache()
        return vae_enc

    def _load_upsampler(self):
        from ltx_core_mlx.model.upsampler.model import LatentUpsampler
        up_path = MODEL_DIR / "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
        raw = mx.load(str(up_path))
        mid_ch = raw.get("initial_conv.bias", raw.get("initial_conv.weight"))
        mid_channels = mid_ch.shape[0] if mid_ch is not None else 512
        for k in list(raw.keys()):
            if k.endswith(".weight") and raw[k].ndim == 5:
                raw[k] = raw[k].transpose(0, 2, 3, 4, 1)
            elif k.endswith(".weight") and raw[k].ndim == 4 and "norm" not in k:
                raw[k] = raw[k].transpose(0, 2, 3, 1)
        up = LatentUpsampler(mid_channels=mid_channels)
        up.load_weights(list(raw.items()))
        mx.eval(up.parameters())
        del raw; gc.collect(); mx.clear_cache()
        return up

    def _encode_prompt(self, prompt, enable_audio):
        if self._cached_prompt == prompt and self._cached_v_pos is not None:
            self._progress(10, "Reusing cached embeddings")
            self._log(f"Reusing cached embeddings: {prompt[:50]}...")
            return self._cached_v_pos, self._cached_a_pos if enable_audio else None

        self._progress(2, "Streaming Gemma4 from SSD...")
        self._log("Encoding prompt with Gemma4...")
        import mlx.nn as nn
        from ltx_core_mlx.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorV2
        from ltx_core_mlx.utils.weights import load_split_safetensors
        from mlx_lm import load as mlx_lm_load

        te_path = str(MODEL_DIR / "text_encoder")
        mx.set_cache_limit(0)
        _orig_lw = nn.Module.load_weights
        nn.Module.load_weights = lambda s, w, **kw: _orig_lw(s, w, strict=False)
        try:
            gemma_model, gemma_tok = mlx_lm_load(te_path, lazy=True)
        finally:
            nn.Module.load_weights = _orig_lw

        inner = gemma_model
        for attr in ("model", "language_model", "model"):
            if hasattr(inner, attr): inner = getattr(inner, attr)
            if hasattr(inner, "embed_tokens"): break

        tokens = gemma_tok.encode(prompt.strip())
        max_len = 1024
        if len(tokens) > max_len: tokens = tokens[-max_len:]
        pad_len = max_len - len(tokens)
        pad_tok = getattr(gemma_tok, 'pad_token_id', None) or 0
        token_ids = mx.array([[pad_tok] * pad_len + tokens])
        attention_mask = mx.array([[0] * pad_len + [1] * len(tokens)])

        h = inner.embed_tokens(token_ids)
        h = h * mx.array(h.shape[-1] ** 0.5, dtype=mx.bfloat16).astype(h.dtype)
        mx.eval(h)
        inner.embed_tokens = None; gc.collect(); mx.clear_cache()

        all_hidden_states = [h]
        T = token_ids.shape[1]
        causal_mask = mx.triu(mx.full((T, T), -1e9, dtype=mx.bfloat16), k=1)
        pad_mask = (1 - attention_mask[:, None, None, :].astype(mx.bfloat16)) * -1e9
        combined_mask = causal_mask[None, None, :, :] + pad_mask
        mx.eval(combined_mask)

        num_layers = len(inner.layers)
        t_stream = time.time()
        for i in range(num_layers):
            h = inner.layers[i](h, mask=combined_mask, cache=None)
            if isinstance(h, tuple): h = h[0]
            mx.eval(h)
            all_hidden_states.append(h)
            inner.layers[i] = None; gc.collect(); mx.clear_cache()
            if (i + 1) % 12 == 0:
                self._log(f"  Gemma4 layer {i+1}/{num_layers}")
        self._log(f"  Gemma4 done in {time.time()-t_stream:.1f}s")

        del gemma_model, gemma_tok, inner, token_ids; gc.collect(); mx.clear_cache()

        extractor = GemmaFeaturesExtractorV2()
        conn_w = load_split_safetensors(MODEL_DIR / "connector.safetensors", prefix="connector.")
        te_w = mx.load(str(MODEL_DIR / "text_encoder/model.safetensors"))
        tep_w = {k: te_w[k] for k in te_w if k.startswith("text_embedding_projection.")}
        del te_w
        merged = dict(conn_w); merged.update(tep_w)
        extractor.connector.load_weights(list(merged.items()), strict=False)
        mx.eval(extractor.parameters())
        del conn_w, tep_w, merged; gc.collect(); mx.clear_cache()

        video_embeds, audio_embeds = extractor(all_hidden_states, attention_mask=attention_mask)
        mx.eval(video_embeds, audio_embeds)
        v_pos = video_embeds.astype(mx.bfloat16)
        a_pos = audio_embeds.astype(mx.bfloat16)
        del extractor, all_hidden_states; gc.collect(); mx.clear_cache()

        self._cached_prompt = prompt
        self._cached_v_pos = v_pos
        self._cached_a_pos = a_pos
        self._progress(10, "Gemma done")
        return v_pos, a_pos if enable_audio else None

    def _build_lora_lists(self, params):
        from ltx_core_mlx.loader.block_streaming import BlockLoraSource
        from ltx_core_mlx.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP, LTXV_LORA_BLOCK_PREFIX

        step_cfg = LORAS["steps"][params["steps_lora"]]
        char_cfg = LORAS["characters"][params["character"]]
        effect_cfg = LORAS["effects"][params["effect"]]
        extra = params.get("extra_loras", [])

        paths = []
        block_sources = []

        for cfg, strength in [(step_cfg, 1.0), (char_cfg, 1.0), (effect_cfg, 1.0)]:
            if cfg.get("file"):
                p = Path(cfg["file"])
                paths.append((p, strength))
                block_sources.append(BlockLoraSource(
                    lora_path=p, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                    strength=strength, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))

        for el in extra:
            p = Path(el["path"])
            if p.exists():
                s = float(el.get("strength", 1.0))
                paths.append((p, s))
                block_sources.append(BlockLoraSource(
                    lora_path=p, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                    strength=s, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))
                self._log(f"Extra LoRA: {p.name} @ {s}")

        # Stage 2: no step LoRA
        s2_paths = [(p, s) for (p, s) in paths if p != Path(step_cfg.get("file", ""))]
        s2_sources = [bs for bs, (p, _) in zip(block_sources, paths) if p != Path(step_cfg.get("file", ""))]

        return step_cfg, char_cfg, paths, block_sources, s2_paths, s2_sources

    def _load_dit_streamed(self, lora_paths):
        from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig, X0Model
        from ltx_core_mlx.loader.block_streaming import BlockStreamer, StreamingLTXModel
        from ltx_core_mlx.utils.weights import is_pytorch_format, remap_pytorch_weights

        with open(MODEL_DIR / "embedded_config.json") as f:
            cfg_raw = json.load(f)
        config = LTXModelConfig.from_checkpoint_config(cfg_raw["transformer"])

        dit = LTXModel(config)
        dit.transformer_blocks = dit.transformer_blocks[:1]
        streamer = BlockStreamer(MODEL_DIR / "transformer-distilled.safetensors", "transformer.transformer_blocks.")

        raw_w = mx.load(str(MODEL_DIR / "transformer-distilled.safetensors"))
        if is_pytorch_format(raw_w):
            raw_w = remap_pytorch_weights(raw_w)
        non_block = {}
        for k, v in raw_w.items():
            if not k.startswith("transformer.transformer_blocks."):
                stripped = k[len("transformer."):] if k.startswith("transformer.") else k
                non_block[stripped] = v
        del raw_w; gc.collect(); mx.clear_cache()

        for lp_entry in lora_paths:
            lp, strength = lp_entry if isinstance(lp_entry, tuple) else (lp_entry, 1.0)
            lora_raw = mx.load(str(lp))
            nb_a, nb_b = {}, {}
            for raw_key in lora_raw:
                k = raw_key.replace("diffusion_model.", "").replace(".to_out.0.", ".to_out.")
                k = k.replace(".ff.net.0.proj.", ".ff.proj_in.").replace(".ff.net.2.", ".ff.proj_out.")
                k = k.replace(".linear_1.", ".linear1.").replace(".linear_2.", ".linear2.")
                k = k.replace("audio_ff.net.0.proj.", "audio_ff.proj_in.").replace("audio_ff.net.2.", "audio_ff.proj_out.")
                if k.startswith("transformer_blocks."): continue
                if k.endswith(".lora_A.weight"):
                    nb_a[k[:-len(".lora_A.weight")] + ".weight"] = lora_raw[raw_key]
                elif k.endswith(".lora_B.weight"):
                    nb_b[k[:-len(".lora_B.weight")] + ".weight"] = lora_raw[raw_key]
            del lora_raw; gc.collect()
            for bk in nb_a:
                if bk in non_block and bk in nb_b:
                    non_block[bk] = non_block[bk] + strength * (nb_b[bk].astype(mx.bfloat16) @ nb_a[bk].astype(mx.bfloat16))
            del nb_a, nb_b; gc.collect(); mx.clear_cache()

        dit.load_weights(list(non_block.items()), strict=False)
        del non_block; gc.collect(); mx.clear_cache()
        return config, dit, streamer

    def _encode_image(self, img_path, H_half, W_half):
        from ltx_core_mlx.components.patchifiers import VideoLatentPatchifier
        H_px = (H_half // 32) * 32
        W_px = (W_half // 32) * 32
        self._log(f"Encoding image: {Path(img_path).name} @ {W_px}x{H_px}")
        vae_enc = self._load_vae_encoder()
        img = Image.open(img_path).convert("RGB").resize((W_px, H_px))
        img_np = np.array(img).astype(np.float32) / 255.0 * 2.0 - 1.0
        img_mx = mx.array(img_np)[None].transpose(0, 3, 1, 2)[:, :, None, :, :]
        mx.eval(img_mx)
        lat_raw = vae_enc.encode(img_mx)
        lat_norm = vae_enc.normalize_latent(lat_raw.transpose(0, 2, 3, 4, 1))
        lat_bcfhw = lat_norm.transpose(0, 4, 1, 2, 3)
        mx.eval(lat_bcfhw)
        patchifier = VideoLatentPatchifier()
        tokens, _ = patchifier.patchify(lat_bcfhw)
        mx.eval(tokens)
        n_cond = tokens.shape[1]
        del vae_enc, img_mx, lat_raw, lat_norm, lat_bcfhw; gc.collect(); mx.clear_cache()
        return tokens, n_cond

    def _encode_video_frames(self, video_path, H_half, W_half, max_frames=None):
        H_px = (H_half // 32) * 32
        W_px = (W_half // 32) * 32
        self._log(f"Extracting frames from {Path(video_path).name} @ {W_px}x{H_px}...")
        import tempfile
        tmp = tempfile.mkdtemp()
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", video_path, "-vf", f"scale={W_px}:{H_px}"]
        if max_frames:
            cmd += ["-frames:v", str(max_frames)]
        cmd += [f"{tmp}/%04d.png"]
        subprocess.run(cmd, capture_output=True)
        frames = sorted(Path(tmp).glob("*.png"))
        if not frames:
            shutil.rmtree(tmp)
            raise ValueError("No frames extracted from video")
        n_frames_raw = len(frames)
        n_frames = round((n_frames_raw - 1) / 8) * 8 + 1
        n_frames = max(9, min(257, n_frames))
        frames = frames[:n_frames]
        self._log(f"  {len(frames)} frames, encoding batch...")

        all_np = []
        for fp in frames:
            img = Image.open(str(fp)).convert("RGB")
            all_np.append(np.array(img).astype(np.float32) / 255.0 * 2.0 - 1.0)
        shutil.rmtree(tmp)
        video_np = np.stack(all_np, axis=0)
        video_mx = mx.array(video_np).transpose(0, 3, 1, 2)[None].transpose(0, 2, 1, 3, 4)
        del all_np, video_np; gc.collect()

        vae_enc = self._load_vae_encoder()
        video_lat = vae_enc.encode(video_mx)
        mx.eval(video_lat)
        del video_mx; gc.collect(); mx.clear_cache()
        self._log(f"  VAE latent: {list(video_lat.shape)}")

        video_norm = vae_enc.normalize_latent(video_lat.transpose(0, 2, 3, 4, 1))
        video_bcfhw = video_norm.transpose(0, 4, 1, 2, 3)
        mx.eval(video_bcfhw)
        del vae_enc, video_lat, video_norm; gc.collect(); mx.clear_cache()
        return video_bcfhw, len(frames)

    def _apply_audio_fx(self, wav_path, params):
        fade_in = params.get("audio_fade_in", 0)
        fade_out = params.get("audio_fade_out", 0)
        volume = params.get("audio_volume", 100)
        if fade_in == 0 and fade_out == 0 and volume == 100:
            return wav_path
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_wav(wav_path)
            if volume != 100:
                db_change = 20 * np.log10(volume / 100.0) if volume > 0 else -60
                audio = audio + db_change
            if fade_in > 0:
                audio = audio.fade_in(fade_in)
            if fade_out > 0:
                audio = audio.fade_out(fade_out)
            out = str(OUT_DIR / "audio_fx.wav")
            audio.export(out, format="wav")
            self._log(f"Audio FX: vol={volume}%, fade_in={fade_in}ms, fade_out={fade_out}ms")
            return out
        except ImportError:
            self._log("pydub not installed, skipping audio FX")
            return wav_path

    def _decode_audio(self, gen_audio):
        from ltx_pipelines_mlx.utils.blocks import AudioDecoder as AudioDecoderBlock
        audio_dec = AudioDecoderBlock(MODEL_DIR)
        n_aud = gen_audio.shape[1]
        audio_4d = gen_audio.reshape(1, n_aud, 8, 16).transpose(0, 2, 1, 3)
        waveform = audio_dec(audio_4d)
        mx.eval(waveform)
        wav_path = str(OUT_DIR / "audio.wav")
        wav = waveform[0]
        if wav.ndim == 2: wav = wav.T
        else: wav = wav[:, None]
        wav_np = np.clip(np.array(wav.astype(mx.float32), dtype=np.float32), -1.0, 1.0)
        wav_int16 = (wav_np * 32767).astype(np.int16)
        n_ch = 2 if wav_np.shape[1] == 2 else 1
        with wave.open(wav_path, "w") as wf:
            wf.setnchannels(n_ch)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(wav_int16.tobytes())
        del audio_dec, waveform, wav, wav_np, wav_int16, audio_4d; gc.collect(); mx.clear_cache()
        return wav_path

    def _decode_video_and_mux(self, gen_video, gen_audio, lF, H_full, W_full, C, params):
        self._progress(85, "Decoding video...")
        self._log("Decoding video...")
        from ltx_core_mlx.model.video_vae.video_vae import VideoDecoder
        vae = VideoDecoder()
        vae_w = mx.load(str(MODEL_DIR / "vae_decoder_conv.safetensors"))
        vae_stripped = {(k[len("vae_decoder_conv."):] if k.startswith("vae_decoder_conv.") else k): v
                        for k, v in vae_w.items()}
        vae.load_weights(list(vae_stripped.items()), strict=False)
        mx.eval(vae.parameters())
        del vae_w, vae_stripped; gc.collect(); mx.clear_cache()

        lat_5d = gen_video.reshape(1, lF, H_full, W_full, C)
        lat_bcfhw = lat_5d.transpose(0, 4, 1, 2, 3)
        decoded = vae.decode(lat_bcfhw)
        mx.eval(decoded)

        n_out = decoded.shape[2]
        frame_dir = str(FRAME_DIR)
        for fi in range(n_out):
            frame = decoded[0, :, fi, :, :]
            frame = mx.clip(frame * 0.5 + 0.5, 0, 1)
            frame = (frame * 255).astype(mx.uint8)
            Image.fromarray(np.array(frame.transpose(1, 2, 0))).save(f"{frame_dir}/{fi:04d}.png")

        last_frame_file = str(OUT_DIR / "last_frame.png")
        last_f = decoded[0, :, n_out - 1, :, :]
        last_f = mx.clip(last_f * 0.5 + 0.5, 0, 1)
        last_f = (last_f * 255).astype(mx.uint8)
        Image.fromarray(np.array(last_f.transpose(1, 2, 0))).save(last_frame_file)
        self._last_frame_path = last_frame_file

        del decoded, vae, gen_video; gc.collect(); mx.clear_cache()

        wav_path = None
        if params["enable_audio"] and gen_audio is not None:
            self._progress(90, "Decoding audio...")
            self._log("Decoding audio...")
            wav_path = self._decode_audio(gen_audio)
            wav_path = self._apply_audio_fx(wav_path, params)

        self._progress(95, "Encoding MP4...")
        ts = int(time.time())
        mp4_path = str(OUT_DIR / f"{params['mode']}_{ts}.mp4")
        cmd = ["ffmpeg", "-y", "-framerate", "24", "-i", f"{frame_dir}/%04d.png"]
        if wav_path: cmd += ["-i", wav_path]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast"]
        if wav_path: cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd.append(mp4_path)
        subprocess.run(cmd, capture_output=True)
        return mp4_path, last_frame_file

    def _generate_impl(self, params):
        from ltx_core_mlx.model.transformer.model import X0Model
        from ltx_core_mlx.loader.block_streaming import StreamingLTXModel
        from ltx_core_mlx.conditioning.types.latent_cond import LatentState, noise_latent_state
        from ltx_core_mlx.utils.positions import compute_video_positions
        from ltx_core_mlx.components.patchifiers import compute_video_latent_shape, VideoLatentPatchifier
        from ltx_pipelines_mlx.utils.samplers import denoise_loop

        mode = params["mode"]
        action = params.get("action", "generate")
        prompt = params["prompt"]
        seed = params["seed"]
        enable_stage2 = params["enable_stage2"]
        enable_audio = params["enable_audio"]
        res_parts = params["resolution"].split(",")
        H_half, W_half = int(res_parts[0]), int(res_parts[1])

        step_cfg, char_cfg, s1_paths, s1_sources, s2_paths, s2_sources = self._build_lora_lists(params)
        sigmas_stage1 = step_cfg["sigmas"]

        if char_cfg.get("trigger"):
            prompt = f"{char_cfg['trigger']}, {prompt}"

        # Swap check
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        swap_before = 0
        for line in vm.splitlines():
            if "Swapouts" in line:
                swap_before = int(line.split()[-1].rstrip("."))
                self._log(f"Swap before: {swap_before}")

        t_total = time.time()

        # Encode prompt
        v_pos, a_pos = self._encode_prompt(prompt, enable_audio)
        if self._stop: return {"error": "Stopped"}

        patchifier = VideoLatentPatchifier()
        C = 128

        # === Mode-specific conditioning ===
        if mode == "v2v":
            # V2V: encode source video, add partial noise
            input_path = self._input_paths.get("v2v") or params.get("input_file")
            if not input_path:
                return {"error": "No source video selected"}
            v2v_strength = params.get("v2v_strength", 0.6)
            video_bcfhw, n_frames = self._encode_video_frames(input_path, H_half, W_half)
            lF, lH, lW = compute_video_latent_shape(n_frames, H_half, W_half)
            N1 = lF * lH * lW
            video_tokens, _ = patchifier.patchify(video_bcfhw)
            mx.eval(video_tokens)
            del video_bcfhw; gc.collect(); mx.clear_cache()

            # Start denoising from v2v_strength sigma
            start_sigma = v2v_strength
            sigmas_v2v = [s for s in sigmas_stage1 if s <= start_sigma]
            if not sigmas_v2v or sigmas_v2v[0] < start_sigma:
                sigmas_v2v = [start_sigma] + sigmas_v2v
            if sigmas_v2v[-1] != 0.0:
                sigmas_v2v.append(0.0)
            sigmas_stage1 = sigmas_v2v
            self._log(f"V2V: strength={v2v_strength}, sigmas={sigmas_stage1}")

            cond_tokens = video_tokens
            n_cond_tokens = 0  # all tokens get partial noise
            cond_mode = "v2v"
        elif mode == "i2v" or action == "extend":
            # I2V or Extend: first frame conditioned
            if action == "extend" and self._last_frame_path:
                img_path = self._last_frame_path
            else:
                img_path = self._input_paths.get("i2v") or params.get("input_file")
            if not img_path:
                return {"error": "No image selected"}
            cond_tokens, n_cond_tokens = self._encode_image(img_path, H_half, W_half)
            n_frames = params.get("frames", 97)
            n_frames = round((n_frames - 1) / 8) * 8 + 1
            n_frames = max(9, min(257, n_frames))
            lF, lH, lW = compute_video_latent_shape(n_frames, H_half, W_half)
            N1 = lF * lH * lW
            self._log(f"I2V: {n_cond_tokens} cond tokens (1 frame)")
            cond_mode = "i2v"
        else:
            # T2V: pure noise
            n_frames = params.get("frames", 97)
            n_frames = round((n_frames - 1) / 8) * 8 + 1
            n_frames = max(9, min(257, n_frames))
            lF, lH, lW = compute_video_latent_shape(n_frames, H_half, W_half)
            N1 = lF * lH * lW
            cond_tokens = None
            n_cond_tokens = 0
            cond_mode = "t2v"

        n_audio = round(n_frames / 24.0 * 25) if mode != "v2v" else round(n_frames / 24.0 * 25)
        audio_shape = (1, n_audio, C)
        video_positions_1 = compute_video_positions(lF, lH, lW, frame_rate=24.0)
        mx.eval(video_positions_1)
        self._log(f"Latent: F'={lF}, H'={lH}, W'={lW}, tokens={N1}")

        # === STAGE 1 ===
        self._progress(12, "Stage 1: loading DiT...")
        config, dit, streamer = self._load_dit_streamed(s1_paths)
        model = StreamingLTXModel(dit, streamer, lora_sources=s1_sources)
        x0model = X0Model(model)
        mx.eval(model.parameters())
        mx.set_cache_limit(0)

        # Build initial latent
        if cond_mode == "v2v":
            init_latent = cond_tokens
            denoise_mask = mx.ones((1, N1, 1), dtype=mx.bfloat16)
        elif cond_mode == "i2v" and n_cond_tokens > 0:
            init_latent = mx.zeros((1, N1, C), dtype=mx.bfloat16)
            init_latent = mx.concatenate([
                cond_tokens,
                mx.zeros((1, N1 - n_cond_tokens, C), dtype=mx.bfloat16)
            ], axis=1)
            denoise_mask = mx.concatenate([
                mx.zeros((1, n_cond_tokens, 1), dtype=mx.bfloat16),
                mx.ones((1, N1 - n_cond_tokens, 1), dtype=mx.bfloat16),
            ], axis=1)
        else:
            init_latent = mx.zeros((1, N1, C), dtype=mx.bfloat16)
            denoise_mask = mx.ones((1, N1, 1), dtype=mx.bfloat16)

        state_1 = LatentState(
            latent=init_latent,
            clean_latent=mx.array(init_latent),
            denoise_mask=denoise_mask,
            positions=video_positions_1,
        )
        start_sigma = sigmas_stage1[0] if cond_mode != "v2v" else sigmas_stage1[0]
        state_1 = noise_latent_state(state_1, sigma=start_sigma, seed=seed)
        mx.eval(state_1.latent, state_1.clean_latent, state_1.denoise_mask)

        audio_state_1 = LatentState(
            latent=mx.zeros(audio_shape, dtype=mx.bfloat16),
            clean_latent=mx.zeros(audio_shape, dtype=mx.bfloat16),
            denoise_mask=mx.ones((1, audio_shape[1], 1), dtype=mx.bfloat16),
        )
        audio_state_1 = noise_latent_state(audio_state_1, sigma=1.0, seed=seed + 1)
        mx.eval(audio_state_1.latent, audio_state_1.clean_latent, audio_state_1.denoise_mask)

        self._progress(18, f"Stage 1: {len(sigmas_stage1)-1} steps...")
        self._log(f"Stage 1: {len(sigmas_stage1)-1} steps @ {H_half}x{W_half}")
        t0 = time.time()
        result_1 = denoise_loop(
            model=x0model, video_state=state_1, audio_state=audio_state_1,
            video_text_embeds=v_pos, audio_text_embeds=a_pos,
            sigmas=sigmas_stage1, video_positions=None, show_progress=False,
        )
        mx.eval(result_1.video_latent)
        if enable_audio: mx.eval(result_1.audio_latent)
        dt1 = time.time() - t0
        self._progress(40, f"Stage 1: {dt1:.0f}s")
        self._log(f"Stage 1: {dt1:.0f}s")

        stage1_video = result_1.video_latent
        stage1_audio = result_1.audio_latent if enable_audio else None
        del x0model, model, streamer, dit, result_1, state_1, audio_state_1
        gc.collect(); mx.clear_cache()

        if self._stop: return {"error": "Stopped"}

        if enable_stage2:
            # === UPSCALE ===
            self._progress(42, "Upscaling x2...")
            self._log("Upscaling x2...")
            vae_enc = self._load_vae_encoder()
            upsampler = self._load_upsampler()

            video_half_5d = patchifier.unpatchify(stage1_video, (lF, lH, lW))
            video_mlx = video_half_5d.transpose(0, 2, 3, 4, 1)
            video_denorm = vae_enc.denormalize_latent(video_mlx)
            video_bcfhw = video_denorm.transpose(0, 4, 1, 2, 3)
            mx.eval(video_bcfhw)
            video_up = upsampler(video_bcfhw)
            mx.eval(video_up)
            video_up_mlx = video_up.transpose(0, 2, 3, 4, 1)
            video_renorm = vae_enc.normalize_latent(video_up_mlx)
            video_renorm_bcfhw = video_renorm.transpose(0, 4, 1, 2, 3)
            mx.eval(video_renorm_bcfhw)

            H_full, W_full = lH * 2, lW * 2
            del video_half_5d, video_mlx, video_denorm, video_bcfhw, video_up, video_up_mlx, video_renorm
            del upsampler, vae_enc, stage1_video; gc.collect(); mx.clear_cache()

            if self._stop: return {"error": "Stopped"}

            # === STAGE 2 ===
            sigmas_s2 = list(STAGE_2_SIGMAS)
            self._progress(50, "Stage 2: loading DiT...")
            self._log(f"Stage 2: {len(sigmas_s2)-1} steps @ {H_full}x{W_full}")

            video_tokens_2, _ = patchifier.patchify(video_renorm_bcfhw)
            N2 = video_tokens_2.shape[1]
            video_positions_2 = compute_video_positions(lF, H_full, W_full, frame_rate=24.0)
            mx.eval(video_positions_2)

            config2, dit2, streamer2 = self._load_dit_streamed(s2_paths)
            model2 = StreamingLTXModel(dit2, streamer2, lora_sources=s2_sources)
            x0model2 = X0Model(model2)
            mx.eval(model2.parameters())
            mx.set_cache_limit(0)

            state_2 = LatentState(
                latent=video_tokens_2,
                clean_latent=mx.array(video_tokens_2),
                denoise_mask=mx.ones((1, N2, 1), dtype=mx.bfloat16),
                positions=video_positions_2,
            )
            state_2 = noise_latent_state(state_2, sigma=sigmas_s2[0], seed=seed + 2)
            mx.eval(state_2.latent, state_2.clean_latent, state_2.denoise_mask)

            audio_state_2 = None
            if enable_audio and stage1_audio is not None:
                audio_state_2 = LatentState(
                    latent=stage1_audio, clean_latent=mx.array(stage1_audio),
                    denoise_mask=mx.ones((1, stage1_audio.shape[1], 1), dtype=mx.bfloat16),
                )
                audio_state_2 = noise_latent_state(audio_state_2, sigma=sigmas_s2[0], seed=seed + 2)
                mx.eval(audio_state_2.latent, audio_state_2.clean_latent, audio_state_2.denoise_mask)

            self._progress(55, "Stage 2: denoising...")
            t0 = time.time()
            result_2 = denoise_loop(
                model=x0model2, video_state=state_2,
                audio_state=audio_state_2 or LatentState(
                    latent=mx.zeros(audio_shape, dtype=mx.bfloat16),
                    clean_latent=mx.zeros(audio_shape, dtype=mx.bfloat16),
                    denoise_mask=mx.zeros((1, audio_shape[1], 1), dtype=mx.bfloat16),
                ),
                video_text_embeds=v_pos, audio_text_embeds=a_pos,
                sigmas=sigmas_s2, video_positions=None, show_progress=False,
            )
            mx.eval(result_2.video_latent)
            if enable_audio: mx.eval(result_2.audio_latent)
            dt2 = time.time() - t0
            self._progress(78, f"Stage 2: {dt2:.0f}s")
            self._log(f"Stage 2: {dt2:.0f}s")

            gen_video = result_2.video_latent
            gen_audio = result_2.audio_latent if enable_audio else None
            del x0model2, model2, streamer2, dit2, result_2, state_2
            if audio_state_2: del audio_state_2
            del video_tokens_2, video_renorm_bcfhw, stage1_audio; gc.collect(); mx.clear_cache()
        else:
            gen_video = stage1_video
            gen_audio = stage1_audio
            H_full, W_full = lH, lW
            dt2 = 0

        if self._stop: return {"error": "Stopped"}

        mp4_path, last_frame = self._decode_video_and_mux(gen_video, gen_audio, lF, H_full, W_full, C, params)
        total = time.time() - t_total

        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        for line in vm.splitlines():
            if "Swapouts" in line: self._log(line.strip())

        return {
            "video_path": mp4_path,
            "last_frame": last_frame,
            "total_time": f"s1={dt1:.0f}s + s2={dt2:.0f}s = {total:.0f}s",
        }


def main():
    html = HTML.replace("LORAS_JSON_PLACEHOLDER", json.dumps(LORAS))
    window = webview.create_window("LTX-2.5 Studio", html=html, width=900, height=800, resizable=True)
    api = Api(window)
    window.expose(api.generate, api.stop, api.select_file)
    webview.start(debug=False)


if __name__ == "__main__":
    main()
