"""LTX-2.5 T2V GUI — pywebview
Dropdowns: steps, character, effect
Multi-select LoRAs, prompt, seed, resolution, frames
Full 2-stage pipeline with optional audio
"""
import sys, os, time, gc, functools, subprocess, wave, threading, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "packages/ltx-core-mlx/src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "packages/ltx-pipelines-mlx/src"))

import mlx.core as mx
import numpy as np
from pathlib import Path
from PIL import Image
import webview

MODEL_DIR = Path(os.path.dirname(__file__)) / "models/ltx-2.5-mlx-bf16-distilled"
OUT_DIR = Path(os.path.expanduser("~/outputs/ltx25_t2v_gui"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    """Auto-detect LTX LoRAs from safetensors files across multiple dirs.
    Uses full absolute paths. Returns dict with steps/characters/effects."""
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
                            if "2step" in fname_lower or "2_step" in fname_lower:
                                label = "2-step"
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
                            characters[f"{display} ({size_mb:.0f}MB)"] = {
                                "file": abs_path, "trigger": trigger,
                            }
                except Exception:
                    continue

    print(f"Detected LTX LoRAs: {len(steps)-1} step, {len(characters)-1} character, {len(effects)-1} effect")
    for cat, items in [("steps", steps), ("characters", characters), ("effects", effects)]:
        for k, v in items.items():
            if v.get("file"):
                print(f"  [{cat}] {k}: {v['file']}")

    return {"steps": steps, "characters": characters, "effects": effects}


LORAS = scan_ltx_loras(LORA_SCAN_DIRS)

HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>LTX-2.5 T2V</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:#1a1a2e;color:#e0e0e0;padding:16px}
h1{font-size:18px;color:#7c83ff;margin-bottom:12px}
.row{display:flex;gap:12px;margin-bottom:10px;align-items:flex-start}
.col{flex:1;display:flex;flex-direction:column;gap:4px}
label{font-size:12px;color:#aaa;font-weight:600;text-transform:uppercase;letter-spacing:0.5px}
select,input[type=text],input[type=number],textarea{
  background:#16213e;border:1px solid #333;color:#e0e0e0;padding:8px 10px;border-radius:6px;font-size:13px;width:100%}
textarea{resize:vertical;min-height:70px;font-family:inherit}
select:focus,input:focus,textarea:focus{outline:none;border-color:#7c83ff}
.lora-item{display:flex;align-items:center;gap:6px;background:#16213e;padding:5px 10px;border-radius:4px;margin-bottom:4px}
.lora-item input[type=checkbox]{accent-color:#7c83ff;flex-shrink:0}
.lora-item .lora-name{font-size:12px;color:#e0e0e0;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lora-item input[type=range]{width:60px;accent-color:#7c83ff}
.lora-item .lora-str{font-size:11px;color:#7c83ff;width:28px;text-align:center}
button{background:#7c83ff;color:#fff;border:none;padding:10px 24px;border-radius:6px;font-size:14px;
  cursor:pointer;font-weight:600;transition:all .2s}
button:hover{background:#6a71e0}
button:disabled{background:#444;cursor:not-allowed}
#status{margin-top:10px;padding:10px;background:#0f3460;border-radius:6px;font-size:12px;
  min-height:40px;white-space:pre-wrap;max-height:150px;overflow-y:auto}
.progress-wrap{margin-top:10px;background:#16213e;border-radius:6px;overflow:hidden;height:28px;position:relative;display:none}
.progress-bar{height:100%;background:linear-gradient(90deg,#7c83ff,#a78bfa);transition:width .3s;border-radius:6px}
.progress-text{position:absolute;top:0;left:0;right:0;bottom:0;display:flex;align-items:center;
  justify-content:center;font-size:12px;font-weight:600;color:#fff;text-shadow:0 1px 2px rgba(0,0,0,.5)}
#preview{margin-top:12px;text-align:center}
#preview video{max-width:100%;max-height:400px;border-radius:8px;border:1px solid #333;background:#000}
.toggle-row{display:flex;align-items:center;gap:8px;margin-bottom:4px}
.toggle{position:relative;width:36px;height:20px;cursor:pointer}
.toggle input{opacity:0;width:0;height:0}
.toggle .slider{position:absolute;top:0;left:0;right:0;bottom:0;background:#333;border-radius:10px;transition:.3s}
.toggle input:checked+.slider{background:#7c83ff}
.toggle .slider:before{content:"";position:absolute;height:14px;width:14px;left:3px;bottom:3px;
  background:#fff;border-radius:50%;transition:.3s}
.toggle input:checked+.slider:before{transform:translateX(16px)}
#lastframe_box{display:none;margin-top:6px;padding:8px;background:#16213e;border-radius:6px;border:1px solid #333;text-align:center}
#lastframe_box img{max-height:80px;border-radius:4px;margin-top:4px}
</style></head><body>
<h1>LTX-2.5 T2V Generator</h1>

<div class="row">
  <div class="col" style="flex:3"><label>Prompt</label>
    <textarea id="prompt" placeholder="Describe your video..."></textarea></div>
  <div class="col" style="flex:1"><label>Seed</label>
    <input type="number" id="seed" value="42">
    <label style="margin-top:6px">Frames</label>
    <input type="number" id="frames" value="97" min="9" max="257" step="8"
           onchange="let v=parseInt(this.value); v=Math.round((v-1)/8)*8+1; v=Math.max(9,Math.min(257,v)); this.value=v;"></div>
</div>

<div class="row">
  <div class="col"><label>Steps LoRA</label>
    <select id="steps_lora"></select></div>
  <div class="col"><label>Character</label>
    <select id="character"></select></div>
  <div class="col"><label>Effect</label>
    <select id="effect"></select></div>
</div>

<div class="row">
  <div class="col"><label>Resolution (half-res stage 1)</label>
    <select id="resolution">
      <option value="352,240">352x240 (->704x480)</option>
      <option value="240,352">240x352 (->480x704)</option>
      <option value="288,288">288x288 (->576x576)</option>
    </select></div>
  <div class="col">
    <div class="toggle-row"><label class="toggle"><input type="checkbox" id="enable_stage2" checked>
      <span class="slider"></span></label><label>Stage 2 refine</label></div>
    <div class="toggle-row"><label class="toggle"><input type="checkbox" id="enable_audio" checked>
      <span class="slider"></span></label><label>Audio</label></div>
    <div class="toggle-row"><label class="toggle"><input type="checkbox" id="use_lastframe">
      <span class="slider"></span></label><label>Continue from last frame</label></div>
    <div id="lastframe_box"><span style="font-size:11px;color:#aaa">No video generated yet</span></div>
  </div>
</div>

<div class="row">
  <div class="col"><label>Extra LoRAs</label>
    <div id="extra_loras"></div></div>
</div>

<div class="row">
  <button id="btn_generate" onclick="generate()">Generate</button>
  <button id="btn_stop" onclick="stop()" disabled style="background:#e74c3c;margin-left:8px">Stop</button>
</div>

<div class="progress-wrap" id="progress_wrap">
  <div class="progress-bar" id="progress_bar" style="width:0%"></div>
  <div class="progress-text" id="progress_text">0%</div>
</div>
<div id="status">Ready</div>
<div id="preview"></div>

<script>
const LORAS = LORAS_JSON_PLACEHOLDER;
let lastFramePath = null;

function init() {
  const steps = document.getElementById('steps_lora');
  Object.keys(LORAS.steps).forEach(k => {
    const o = document.createElement('option'); o.value = k; o.text = k; steps.add(o);
  });
  const chars = document.getElementById('character');
  Object.keys(LORAS.characters).forEach(k => {
    const o = document.createElement('option'); o.value = k; o.text = k; chars.add(o);
  });
  const eff = document.getElementById('effect');
  Object.keys(LORAS.effects).forEach(k => {
    const o = document.createElement('option'); o.value = k; o.text = k; eff.add(o);
  });

  // Populate extra LoRAs with checkboxes + strength sliders
  const container = document.getElementById('extra_loras');
  const allLoras = {};
  ['characters','effects'].forEach(cat => {
    Object.entries(LORAS[cat]).forEach(([k,v]) => {
      if (v.file && k !== 'none') allLoras[k] = v.file;
    });
  });
  Object.entries(allLoras).forEach(([name, path]) => {
    const div = document.createElement('div');
    div.className = 'lora-item';
    const cb = document.createElement('input');
    cb.type = 'checkbox'; cb.dataset.path = path; cb.className = 'lora-cb';
    const lbl = document.createElement('span');
    lbl.className = 'lora-name'; lbl.textContent = name; lbl.title = path;
    const slider = document.createElement('input');
    slider.type = 'range'; slider.min = '0'; slider.max = '2.0'; slider.step = '0.1'; slider.value = '1.0';
    slider.className = 'lora-slider';
    const strLbl = document.createElement('span');
    strLbl.className = 'lora-str'; strLbl.textContent = '1.0';
    slider.oninput = () => { strLbl.textContent = parseFloat(slider.value).toFixed(1); };
    div.append(cb, lbl, slider, strLbl);
    container.appendChild(div);
  });

  document.getElementById('use_lastframe').addEventListener('change', function() {
    document.getElementById('lastframe_box').style.display = this.checked ? 'block' : 'none';
  });
}

let genStart = 0;

function log(msg) {
  const s = document.getElementById('status');
  s.textContent += msg + '\\n';
  s.scrollTop = s.scrollHeight;
}

function setProgress(pct, label) {
  const wrap = document.getElementById('progress_wrap');
  const bar = document.getElementById('progress_bar');
  const txt = document.getElementById('progress_text');
  wrap.style.display = 'block';
  bar.style.width = pct + '%';
  const elapsed = (Date.now() - genStart) / 1000;
  let eta = '';
  if (pct > 0 && pct < 100) {
    const remaining = (elapsed / pct) * (100 - pct);
    const m = Math.floor(remaining / 60);
    const s = Math.floor(remaining % 60);
    eta = ' — ETA ' + (m > 0 ? m + 'm' : '') + s + 's';
  }
  txt.textContent = (label || Math.round(pct) + '%') + eta;
}

function showVideo(path) {
  const ts = Date.now();
  document.getElementById('preview').innerHTML =
    '<video controls autoplay loop src="file://' + path + '?' + ts + '"></video>';
}

function setLastFrame(path) {
  lastFramePath = path;
  const box = document.getElementById('lastframe_box');
  if (path) {
    box.innerHTML = '<img src="file://' + path + '?' + Date.now() + '"><div style="font-size:11px;color:#7c83ff;margin-top:2px">Last frame ready</div>';
  }
}

async function generate() {
  const btn = document.getElementById('btn_generate');
  const btnStop = document.getElementById('btn_stop');
  btn.disabled = true; btnStop.disabled = false;
  document.getElementById('status').textContent = '';
  document.getElementById('preview').innerHTML = '';

  // Collect extra LoRAs
  const extraLoras = [];
  document.querySelectorAll('.lora-cb:checked').forEach(cb => {
    const item = cb.closest('.lora-item');
    const str = parseFloat(item.querySelector('.lora-slider').value);
    extraLoras.push({path: cb.dataset.path, strength: str});
  });

  const params = {
    prompt: document.getElementById('prompt').value,
    seed: parseInt(document.getElementById('seed').value),
    frames: parseInt(document.getElementById('frames').value),
    steps_lora: document.getElementById('steps_lora').value,
    character: document.getElementById('character').value,
    effect: document.getElementById('effect').value,
    resolution: document.getElementById('resolution').value,
    enable_stage2: document.getElementById('enable_stage2').checked,
    enable_audio: document.getElementById('enable_audio').checked,
    use_lastframe: document.getElementById('use_lastframe').checked && lastFramePath != null,
    extra_loras: extraLoras,
  };

  genStart = Date.now();
  setProgress(0, 'Starting...');
  log('Starting generation...');
  try {
    const result = await pywebview.api.generate(params);
    if (result.error) { log('ERROR: ' + result.error); setProgress(0, 'Error'); }
    else {
      setProgress(100, 'Done!');
      log('Done! ' + result.total_time);
      if (result.video_path) { showVideo(result.video_path); }
      if (result.last_frame) { setLastFrame(result.last_frame); }
    }
  } catch(e) { log('Error: ' + e); setProgress(0, 'Error'); }
  btn.disabled = false; btnStop.disabled = true;
}

function stop() { pywebview.api.stop(); }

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

    def _log(self, msg):
        self.window.evaluate_js(f"log({json.dumps(str(msg))})")

    def _progress(self, pct, label=""):
        self.window.evaluate_js(f"setProgress({pct},{json.dumps(label)})")

    def stop(self):
        self._stop = True
        self._log("Stop requested...")

    def generate(self, params):
        self._stop = False
        try:
            return self._generate_impl(params)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"error": str(e)}

    def _generate_impl(self, params):
        from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig, X0Model
        from ltx_core_mlx.loader.block_streaming import BlockStreamer, StreamingLTXModel, BlockLoraSource
        from ltx_core_mlx.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP, LTXV_LORA_BLOCK_PREFIX
        from ltx_core_mlx.utils.weights import is_pytorch_format, remap_pytorch_weights
        from ltx_core_mlx.conditioning.types.latent_cond import LatentState, noise_latent_state
        from ltx_core_mlx.utils.positions import compute_video_positions
        from ltx_core_mlx.components.patchifiers import compute_video_latent_shape, VideoLatentPatchifier

        from ltx_pipelines_mlx.utils.samplers import denoise_loop

        prompt = params["prompt"]
        seed = params["seed"]
        n_frames_raw = params["frames"]
        # LTX requires (n_frames - 1) % 8 == 0 → valid: 9,17,25,...,257
        n_frames = round((n_frames_raw - 1) / 8) * 8 + 1
        n_frames = max(9, min(257, n_frames))
        if n_frames != n_frames_raw:
            self._log(f"Adjusted frames {n_frames_raw} → {n_frames} (must satisfy (n-1)%8==0)")
        steps_key = params["steps_lora"]
        char_key = params["character"]
        effect_key = params["effect"]
        enable_stage2 = params["enable_stage2"]
        enable_audio = params["enable_audio"]
        res_parts = params["resolution"].split(",")
        H_half, W_half = int(res_parts[0]), int(res_parts[1])

        step_cfg = LORAS["steps"][steps_key]
        char_cfg = LORAS["characters"][char_key]
        effect_cfg = LORAS["effects"][effect_key]
        sigmas_stage1 = step_cfg["sigmas"]

        extra_loras_cfg = params.get("extra_loras", [])
        use_lastframe = params.get("use_lastframe", False) and self._last_frame_path is not None

        if char_cfg.get("trigger"):
            prompt = f"{char_cfg['trigger']}, {prompt}"

        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        for line in vm.splitlines():
            if "Swapouts" in line:
                swap_before = int(line.split()[-1].rstrip("."))
                self._log(f"Swap before: {swap_before}")

        t_total_start = time.time()

        # ===== Encode prompt (cached if same) =====
        if self._cached_prompt == prompt and self._cached_v_pos is not None:
            self._progress(10, "Reusing cached embeddings")
            self._log(f"Reusing cached embeddings for: {prompt[:60]}...")
            v_pos = self._cached_v_pos
            a_pos = self._cached_a_pos if enable_audio else None
        else:
            self._progress(2, "Streaming Gemma4 from SSD...")
            self._log("Encoding prompt with Gemma4 (streamed, 1 layer at a time)...")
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
                if hasattr(inner, attr):
                    inner = getattr(inner, attr)
                if hasattr(inner, "embed_tokens"):
                    break

            tokens = gemma_tok.encode(prompt.strip())
            max_len = 1024
            if len(tokens) > max_len:
                tokens = tokens[-max_len:]
            pad_len = max_len - len(tokens)
            pad_tok = gemma_tok.pad_token_id if hasattr(gemma_tok, 'pad_token_id') and gemma_tok.pad_token_id is not None else 0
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
                if isinstance(h, tuple):
                    h = h[0]
                mx.eval(h)
                all_hidden_states.append(h)
                inner.layers[i] = None; gc.collect(); mx.clear_cache()
                if (i + 1) % 12 == 0:
                    self._log(f"  Gemma4 layer {i+1}/{num_layers}")
            self._log(f"  Gemma4 layers streamed in {time.time()-t_stream:.1f}s")

            del gemma_model, gemma_tok, inner, token_ids
            gc.collect(); mx.clear_cache()

            extractor = GemmaFeaturesExtractorV2()
            conn_w = load_split_safetensors(MODEL_DIR / "connector.safetensors", prefix="connector.")
            te_w = mx.load(str(MODEL_DIR / "text_encoder/model.safetensors"))
            tep_w = {k: te_w[k] for k in te_w if k.startswith("text_embedding_projection.")}
            del te_w
            merged = dict(conn_w)
            merged.update(tep_w)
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
            if not enable_audio:
                a_pos = None

            self._progress(10, "Gemma done")
            self._log("Gemma done.")

        if self._stop: return {"error": "Stopped"}

        # ===== Setup =====
        with open(MODEL_DIR / "embedded_config.json") as f:
            cfg_raw = json.load(f)
        config = LTXModelConfig.from_checkpoint_config(cfg_raw["transformer"])

        lF, lH, lW = compute_video_latent_shape(n_frames, H_half, W_half)
        N1 = lF * lH * lW
        C = 128
        n_audio = round(n_frames / 24.0 * 25)
        audio_shape = (1, n_audio, C)
        self._log(f"Latent: F'={lF}, H'={lH}, W'={lW}, tokens={N1}")

        video_positions_1 = compute_video_positions(lF, lH, lW, frame_rate=24.0)
        mx.eval(video_positions_1)

        # ===== Build LoRA list for stage 1 =====
        stage1_lora_paths = []
        stage1_block_sources = []

        if step_cfg["file"]:
            p = Path(step_cfg["file"])
            stage1_lora_paths.append(p)
            stage1_block_sources.append(BlockLoraSource(
                lora_path=p, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                strength=1.0, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))

        if char_cfg["file"]:
            p = Path(char_cfg["file"])
            stage1_lora_paths.append(p)
            stage1_block_sources.append(BlockLoraSource(
                lora_path=p, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                strength=1.0, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))

        if effect_cfg["file"]:
            p = Path(effect_cfg["file"])
            stage1_lora_paths.append(p)
            stage1_block_sources.append(BlockLoraSource(
                lora_path=p, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                strength=1.0, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))

        for el in extra_loras_cfg:
            p = Path(el["path"])
            if p.exists():
                strength = float(el.get("strength", 1.0))
                stage1_lora_paths.append((p, strength))
                stage1_block_sources.append(BlockLoraSource(
                    lora_path=p, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                    strength=strength, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))
                self._log(f"Extra LoRA: {p.name} @ {strength}")

        # ===== Load non-block + fuse =====
        def load_non_block_fused(lora_paths):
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
                if isinstance(lp_entry, tuple):
                    lp, strength = lp_entry
                else:
                    lp, strength = lp_entry, 1.0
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
            return non_block

        # ===== STAGE 1 =====
        self._progress(12, "Stage 1: loading DiT...")
        self._log(f"Stage 1: {len(sigmas_stage1)-1} steps @ {H_half}×{W_half}...")
        dit = LTXModel(config)
        dit.transformer_blocks = dit.transformer_blocks[:1]
        streamer = BlockStreamer(MODEL_DIR / "transformer-distilled.safetensors", "transformer.transformer_blocks.")

        non_block = load_non_block_fused(stage1_lora_paths)
        dit.load_weights(list(non_block.items()), strict=False)
        del non_block; gc.collect(); mx.clear_cache()

        model = StreamingLTXModel(dit, streamer, lora_sources=stage1_block_sources)
        x0model = X0Model(model)
        mx.eval(model.parameters())
        mx.set_cache_limit(0)

        patchifier = VideoLatentPatchifier()

        # Encode last frame if continuing
        cond_latent = None
        n_cond_tokens = 0
        if use_lastframe:
            self._progress(16, "Encoding last frame...")
            self._log("Encoding last frame via VAE...")
            from ltx_core_mlx.model.video_vae.video_vae import VideoEncoder
            vae_enc_cond = VideoEncoder()
            vae_w_cond = mx.load(str(MODEL_DIR / "vae_encoder.safetensors"))
            stripped_cond = {}
            for k, v in vae_w_cond.items():
                if k.startswith("vae_encoder."): stripped_cond[k[len("vae_encoder."):]] = v
                elif k.startswith("_"): stripped_cond[k[1:]] = v
                else: stripped_cond[k] = v
            vae_enc_cond.load_weights(list(stripped_cond.items()), strict=False)
            mx.eval(vae_enc_cond.per_channel_statistics.parameters())
            del vae_w_cond, stripped_cond; gc.collect(); mx.clear_cache()

            img = Image.open(self._last_frame_path).convert("RGB").resize((W_half * 8, H_half * 8))
            img_np = np.array(img).astype(np.float32) / 255.0 * 2.0 - 1.0
            img_mx = mx.array(img_np)[None].transpose(0, 3, 1, 2)[:, :, None, :, :]  # (1,C,1,H,W)
            mx.eval(img_mx)
            cond_latent_raw = vae_enc_cond.encode(img_mx)
            cond_latent_norm = vae_enc_cond.normalize_latent(cond_latent_raw.transpose(0, 2, 3, 4, 1))
            cond_latent_bcfhw = cond_latent_norm.transpose(0, 4, 1, 2, 3)
            cond_tokens, _ = patchifier.patchify(cond_latent_bcfhw)
            mx.eval(cond_tokens)
            n_cond_tokens = cond_tokens.shape[1]
            self._log(f"Condition tokens: {n_cond_tokens} (1 frame)")
            del vae_enc_cond, img_mx, cond_latent_raw, cond_latent_norm, cond_latent_bcfhw
            gc.collect(); mx.clear_cache()

        init_latent = mx.zeros((1, N1, C), dtype=mx.bfloat16)
        denoise_mask = mx.ones((1, N1, 1), dtype=mx.bfloat16)
        if use_lastframe and n_cond_tokens > 0:
            init_latent[:, :n_cond_tokens, :] = cond_tokens
            denoise_mask = mx.concatenate([
                mx.zeros((1, n_cond_tokens, 1), dtype=mx.bfloat16),
                mx.ones((1, N1 - n_cond_tokens, 1), dtype=mx.bfloat16),
            ], axis=1)
            del cond_tokens

        state_1 = LatentState(
            latent=init_latent,
            clean_latent=mx.array(init_latent),
            denoise_mask=denoise_mask,
            positions=video_positions_1,
        )
        state_1 = noise_latent_state(state_1, sigma=1.0, seed=seed)
        mx.eval(state_1.latent, state_1.clean_latent, state_1.denoise_mask)

        audio_state_1 = LatentState(
            latent=mx.zeros(audio_shape, dtype=mx.bfloat16),
            clean_latent=mx.zeros(audio_shape, dtype=mx.bfloat16),
            denoise_mask=mx.ones((1, audio_shape[1], 1), dtype=mx.bfloat16),
        )
        audio_state_1 = noise_latent_state(audio_state_1, sigma=1.0, seed=seed + 1)
        mx.eval(audio_state_1.latent, audio_state_1.clean_latent, audio_state_1.denoise_mask)

        self._progress(18, "Stage 1: denoising...")
        t0 = time.time()
        result_1 = denoise_loop(
            model=x0model, video_state=state_1, audio_state=audio_state_1,
            video_text_embeds=v_pos, audio_text_embeds=a_pos,
            sigmas=sigmas_stage1, video_positions=None, show_progress=False,
        )
        mx.eval(result_1.video_latent)
        if enable_audio:
            mx.eval(result_1.audio_latent)
        dt1 = time.time() - t0
        self._progress(40, f"Stage 1: {dt1:.0f}s")
        self._log(f"Stage 1: {dt1:.0f}s")

        stage1_video = result_1.video_latent
        stage1_audio = result_1.audio_latent if enable_audio else None

        del x0model, model, streamer, dit, result_1, state_1, audio_state_1
        for s in stage1_block_sources: del s
        del stage1_block_sources
        gc.collect(); mx.clear_cache()

        if self._stop: return {"error": "Stopped"}

        if enable_stage2:
            # ===== UPSCALE =====
            self._progress(42, "Upscaling x2...")
            self._log("Upscaling x2...")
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

            from ltx_core_mlx.model.upsampler.model import LatentUpsampler
            up_path = MODEL_DIR / "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
            upsampler = LatentUpsampler(in_channels=128, mid_channels=512, spatial_upsample=True, spatial_scale=2.0)
            up_w = mx.load(str(up_path))
            up_mlx = {}
            for k, v in up_w.items():
                if "weight" in k and v.ndim == 5: v = v.transpose(0, 2, 3, 4, 1)
                elif "weight" in k and v.ndim == 4: v = v.transpose(0, 2, 3, 1)
                up_mlx[k] = v
            upsampler.load_weights(list(up_mlx.items()), strict=False)
            mx.eval(upsampler.parameters())
            del up_w, up_mlx; gc.collect(); mx.clear_cache()

            video_half_5d = patchifier.unpatchify(stage1_video, (lF, lH, lW))
            video_mlx = video_half_5d.transpose(0, 2, 3, 4, 1)
            video_denorm = vae_enc.denormalize_latent(video_mlx)
            video_denorm_bcfhw = video_denorm.transpose(0, 4, 1, 2, 3)
            mx.eval(video_denorm_bcfhw)
            video_upscaled = upsampler(video_denorm_bcfhw)
            mx.eval(video_upscaled)
            video_up_mlx = video_upscaled.transpose(0, 2, 3, 4, 1)
            video_renorm = vae_enc.normalize_latent(video_up_mlx)
            video_renorm_bcfhw = video_renorm.transpose(0, 4, 1, 2, 3)
            mx.eval(video_renorm_bcfhw)

            H_full = lH * 2
            W_full = lW * 2
            self._log(f"Upscaled to {H_full}×{W_full}")

            del video_half_5d, video_mlx, video_denorm, video_denorm_bcfhw
            del video_upscaled, video_up_mlx, video_renorm
            del upsampler, vae_enc, stage1_video
            gc.collect(); mx.clear_cache()

            if self._stop: return {"error": "Stopped"}

            # ===== STAGE 2 =====
            sigmas_stage2 = list(STAGE_2_SIGMAS)
            self._progress(50, "Stage 2: loading DiT...")
            self._log(f"Stage 2: {len(sigmas_stage2)-1} steps @ {H_full}×{W_full}...")

            video_tokens_2, _ = patchifier.patchify(video_renorm_bcfhw)
            N2 = video_tokens_2.shape[1]
            video_positions_2 = compute_video_positions(lF, H_full, W_full, frame_rate=24.0)
            mx.eval(video_positions_2)

            # Stage 2 uses character LoRA + extra LoRAs (no step LoRA)
            s2_lora_paths = []
            s2_block_sources = []
            if char_cfg["file"]:
                p = Path(char_cfg["file"])
                s2_lora_paths.append(p)
                s2_block_sources.append(BlockLoraSource(
                    lora_path=p, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                    strength=1.0, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))
            for el in extra_loras_cfg:
                p = Path(el["path"])
                if p.exists():
                    strength = float(el.get("strength", 1.0))
                    s2_lora_paths.append((p, strength))
                    s2_block_sources.append(BlockLoraSource(
                        lora_path=p, block_prefix=LTXV_LORA_BLOCK_PREFIX,
                        strength=strength, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP))

            dit2 = LTXModel(config)
            dit2.transformer_blocks = dit2.transformer_blocks[:1]
            streamer2 = BlockStreamer(MODEL_DIR / "transformer-distilled.safetensors", "transformer.transformer_blocks.")

            non_block2 = load_non_block_fused(s2_lora_paths)
            dit2.load_weights(list(non_block2.items()), strict=False)
            del non_block2; gc.collect(); mx.clear_cache()

            model2 = StreamingLTXModel(dit2, streamer2, lora_sources=s2_block_sources)
            x0model2 = X0Model(model2)
            mx.eval(model2.parameters())
            mx.set_cache_limit(0)

            start_sigma = sigmas_stage2[0]
            state_2 = LatentState(
                latent=video_tokens_2,
                clean_latent=mx.array(video_tokens_2),
                denoise_mask=mx.ones((1, N2, 1), dtype=mx.bfloat16),
                positions=video_positions_2,
            )
            state_2 = noise_latent_state(state_2, sigma=start_sigma, seed=seed + 2)
            mx.eval(state_2.latent, state_2.clean_latent, state_2.denoise_mask)

            audio_state_2 = None
            if enable_audio and stage1_audio is not None:
                audio_state_2 = LatentState(
                    latent=stage1_audio,
                    clean_latent=mx.array(stage1_audio),
                    denoise_mask=mx.ones((1, stage1_audio.shape[1], 1), dtype=mx.bfloat16),
                )
                audio_state_2 = noise_latent_state(audio_state_2, sigma=start_sigma, seed=seed + 2)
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
                sigmas=sigmas_stage2, video_positions=None, show_progress=False,
            )
            mx.eval(result_2.video_latent)
            if enable_audio:
                mx.eval(result_2.audio_latent)
            dt2 = time.time() - t0
            self._progress(78, f"Stage 2: {dt2:.0f}s")
            self._log(f"Stage 2: {dt2:.0f}s")

            gen_video = result_2.video_latent
            gen_audio = result_2.audio_latent if enable_audio else None

            del x0model2, model2, streamer2, dit2, result_2, state_2
            if audio_state_2: del audio_state_2
            del video_tokens_2, video_renorm_bcfhw, stage1_audio
            for s in s2_block_sources: del s
            gc.collect(); mx.clear_cache()
        else:
            gen_video = stage1_video
            gen_audio = stage1_audio
            H_full, W_full = lH, lW
            dt2 = 0

        if self._stop: return {"error": "Stopped"}

        # ===== Decode Audio =====
        wav_path = None
        if enable_audio and gen_audio is not None:
            self._progress(80, "Decoding audio...")
            self._log("Decoding audio...")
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

            del audio_dec, waveform, wav, wav_np, wav_int16, gen_audio, audio_4d
            gc.collect(); mx.clear_cache()
            self._log("Audio decoded.")

        # ===== Decode Video =====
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

        n_out_frames = decoded.shape[2]
        frame_dir = str(OUT_DIR / "frames")
        Path(frame_dir).mkdir(parents=True, exist_ok=True)
        for fi in range(n_out_frames):
            frame = decoded[0, :, fi, :, :]
            frame = mx.clip(frame * 0.5 + 0.5, 0, 1)
            frame = (frame * 255).astype(mx.uint8)
            frame_np = np.array(frame.transpose(1, 2, 0))
            Image.fromarray(frame_np).save(f"{frame_dir}/{fi:04d}.png")

        last_frame_file = str(OUT_DIR / "last_frame.png")
        frame_last = decoded[0, :, n_out_frames - 1, :, :]
        frame_last = mx.clip(frame_last * 0.5 + 0.5, 0, 1)
        frame_last = (frame_last * 255).astype(mx.uint8)
        Image.fromarray(np.array(frame_last.transpose(1, 2, 0))).save(last_frame_file)
        self._last_frame_path = last_frame_file

        del decoded, vae, gen_video; gc.collect(); mx.clear_cache()

        # ===== Mux =====
        self._progress(95, "Encoding MP4...")
        ts = int(time.time())
        mp4_name = f"t2v_{ts}.mp4"
        mp4_path = str(OUT_DIR / mp4_name)

        ffmpeg_cmd = [
            "ffmpeg", "-y", "-framerate", "24",
            "-i", f"{frame_dir}/%04d.png",
        ]
        if wav_path:
            ffmpeg_cmd += ["-i", wav_path]
        ffmpeg_cmd += [
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        ]
        if wav_path:
            ffmpeg_cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
        ffmpeg_cmd.append(mp4_path)
        subprocess.run(ffmpeg_cmd, capture_output=True)

        total_time = time.time() - t_total_start
        self._log(f"Video: {mp4_path}")

        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        for line in vm.splitlines():
            if "Swapouts" in line:
                self._log(line.strip())

        return {
            "video_path": mp4_path,
            "last_frame": last_frame_file,
            "total_time": f"stage1={dt1:.0f}s + stage2={dt2:.0f}s = {total_time:.0f}s total",
        }


def main():
    html = HTML.replace("LORAS_JSON_PLACEHOLDER", json.dumps(LORAS))
    window = webview.create_window("LTX-2.5 T2V", html=html, width=800, height=720, resizable=True)
    api = Api(window)
    window.expose(api.generate, api.stop)
    webview.start(debug=False)


if __name__ == "__main__":
    main()
