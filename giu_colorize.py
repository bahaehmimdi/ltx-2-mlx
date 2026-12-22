"""LTX-2.3 IC-LoRA Colorization GUI — T2V + Extend (I2V from last frame)
pywebview panel. Resident model: pipeline + text embeddings stay loaded.
Two-Mac split (blocks 0-20 local, 21-47 remote) via ltxv-duo hooks.
"""
import sys, os, time, json, subprocess, threading, re, traceback
from pathlib import Path

# Insert ltx-2-mlx packages BEFORE anything else
_LTX_ROOT = Path(os.path.expanduser("~/ltx-2-mlx"))
sys.path.insert(0, str(_LTX_ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(_LTX_ROOT / "packages/ltx-pipelines-mlx/src"))

# Insert ltxv-duo split modules
_DUO_ROOT = Path(os.path.expanduser("~/ltxv-duo"))
sys.path.insert(0, str(_DUO_ROOT / "ltx25_split"))

import webview

MODEL_DIR = Path(os.path.expanduser("~/ltx-2-mlx/models/pinkcherry-ltx23-ssd"))
OUT_DIR = Path(os.path.expanduser("~/outputs/ltx25_gui"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RIFE_DIR = Path(os.path.expanduser("~/rife-mlx"))

LORA_SCAN_DIRS = [
    Path(os.path.expanduser("~/Documents")),
    Path(os.path.expanduser("~/Desktop/LoRAs by model/LTX-2.x 22B")),
    Path(os.path.expanduser("~/ltx-2-mlx/models/pinkcherry-ltx23-ssd")),
    Path(os.path.expanduser("~/Downloads")),
]

IC_LORA_DEFAULT = str(Path(os.path.expanduser("~/Documents/ltx-2.3-22b-ic-lora-colorization-0.9.safetensors")))

SPLIT = 21
TE_SPLIT = 24
sys.path.insert(0, str(_LTX_ROOT / "api_server"))
# ssh alias (user pc + key + TB hostname resolved by ssh config): a raw IP made ssh log in as the local user -> "peer closed"
REMOTE_HOST = "drawthings-mac"


def scan_loras():
    from safetensors import safe_open
    loras = []
    seen = set()
    for d in LORA_SCAN_DIRS:
        if not d.is_dir():
            continue
        for root, _, files in os.walk(str(d)):
            for fname in files:
                if not fname.endswith(".safetensors"):
                    continue
                fpath = Path(root) / fname
                real = fpath.resolve()
                if real in seen:
                    continue
                if fpath.is_symlink():
                    target = str(os.readlink(str(fpath)))
                    if target.startswith("/Volumes/"):
                        continue
                seen.add(real)
                try:
                    with safe_open(str(fpath), framework="numpy") as sf:
                        keys = list(sf.keys())
                        has_lora = any("lora_A" in k or "lora_down" in k for k in keys)
                        has_ltx = any(".attn1." in k and "diffusion_model" in k for k in keys)
                        if not (has_lora and has_ltx):
                            continue
                    size_mb = fpath.stat().st_size / 1e6
                    label = fpath.stem.replace("_", " ")
                    loras.append({"label": label, "path": str(fpath), "size_mb": round(size_mb, 1)})
                except Exception:
                    continue
    return loras


def _install_split_hooks():
    """Install two-Mac split hooks (remote_range + text_encoder_split). Once."""
    import remote_range
    import text_encoder_split

    te_state = text_encoder_split.install_text_encoder_split(
        split=TE_SPLIT, host=REMOTE_HOST
    )
    state = remote_range.install(
        split=SPLIT, last=47, host=REMOTE_HOST, host2=None,
        file_server_host=None, file_server_port=9851, on_ckpt=None,
        disk_only=True,
    )
    return state, te_state


class Api:
    def __init__(self):
        self.loras = scan_loras()
        self.running = False
        self.progress = 0
        self.status = "Ready"
        self.segments = []
        self.cumul_path = None
        self.last_frame_path = None

        # Resident pipeline state
        self._pipe = None
        self._split_state = None
        self._te_state = None
        self._cached_prompt = None
        self._cached_embeds = None  # (video_embeds, audio_embeds)
        self._current_lora_key = None  # track which loras are fused
        self._stop_requested = False

    def get_loras(self):
        return self.loras

    def get_state(self):
        return {
            "running": self.running,
            "progress": self.progress,
            "status": self.status,
            "segments": self.segments,
            "cumul_path": self.cumul_path,
        }

    def generate(self, prompt, ref_video, height, width, frames, seed, lora_indices, lora_strengths,
                 ic_lora_strength, conditioning_strength, skip_stage2, rife60, extend_mode, enable_ic_lora):
        if self.running:
            return {"error": "Already running"}
        self.running = True
        self.progress = 0
        self._stop_requested = False
        self.status = "Starting..."
        t = threading.Thread(target=self._run, args=(
            prompt, ref_video, height, width, frames, seed,
            lora_indices, lora_strengths, ic_lora_strength,
            conditioning_strength, skip_stage2, rife60, extend_mode, enable_ic_lora), daemon=True)
        t.start()
        return {"ok": True}

    def stop(self):
        self._stop_requested = True
        self.running = False
        self.status = "Stopped"
        return {"ok": True}

    def _ensure_pipeline(self, lora_paths):
        """Load pipeline + split hooks once; reuse across generations."""
        if self._pipe is None:
            self.status = "Installing two-Mac split..."
            self._split_state, self._te_state = _install_split_hooks()

            self.status = "Loading pipeline..."
            from ltx_pipelines_mlx.ic_lora import ICLoraPipeline

            self._pipe = ICLoraPipeline(
                model_dir=str(MODEL_DIR),
                lora_paths=lora_paths,
                gemma_model_id="mlx-community/gemma-3-12b-it-bf16",
                low_memory=True,
                low_ram_streaming=True,
            )
            self._pipe.verbose = True
            self._pipe.load()
            self._pipe._fuse_loras()
            self._current_lora_key = self._lora_key(lora_paths)
        else:
            new_key = self._lora_key(lora_paths)
            if new_key != self._current_lora_key:
                self.status = "Switching LoRAs..."
                self._update_loras(lora_paths)
                self._current_lora_key = new_key

    def _lora_key(self, lora_paths):
        return tuple(sorted((p, s) for p, s in lora_paths))

    def _update_loras(self, lora_paths):
        """Clear old LoRA sources and attach new ones."""
        from ltx_core_mlx.loader.block_streaming import BlockLoraSource
        from ltx_core_mlx.loader.sd_ops import LTXV_LORA_BLOCK_PREFIX, LTXV_LORA_COMFY_RENAMING_MAP

        dit = self._pipe.dit
        old_sources = list(object.__getattribute__(dit, "_lora_sources"))
        for src in old_sources:
            src.close()
        new_sources = []
        for lora_path, strength in lora_paths:
            new_sources.append(
                BlockLoraSource(
                    lora_path,
                    block_prefix=LTXV_LORA_BLOCK_PREFIX,
                    strength=strength,
                    sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
                )
            )
        object.__setattr__(dit, "_lora_sources", new_sources)
        self._pipe._lora_paths = [(p, s) for p, s in lora_paths]

    def _encode_prompt(self, prompt):
        """Encode prompt, caching result. Keeps text encoder freed after."""
        import mlx.core as mx
        from ltx_core_mlx.utils.memory import aggressive_cleanup

        if self._cached_prompt == prompt and self._cached_embeds is not None:
            return self._cached_embeds

        self.status = "Encoding prompt..."
        self._pipe._load_text_encoder()
        video_embeds, audio_embeds = self._pipe._encode_text(prompt)
        mx.eval(video_embeds, audio_embeds)
        self._pipe.prompt_encoder.free()
        aggressive_cleanup()

        self._cached_prompt = prompt
        self._cached_embeds = (video_embeds, audio_embeds)
        return video_embeds, audio_embeds

    def _run(self, prompt, ref_video, height, width, frames, seed,
             lora_indices, lora_strengths, ic_lora_strength,
             conditioning_strength, skip_stage2, rife60, extend_mode, enable_ic_lora):
        try:
            import mlx.core as mx
            from ltx_core_mlx.components.patchifiers import compute_video_latent_shape
            from ltx_core_mlx.model.transformer.model import X0Model
            from ltx_core_mlx.utils.memory import aggressive_cleanup
            from ltx_core_mlx.utils.positions import compute_audio_positions, compute_audio_token_count, compute_video_positions
            from ltx_pipelines_mlx.scheduler import DISTILLED_SIGMAS
            from ltx_pipelines_mlx.utils.helpers import create_noised_state
            from ltx_pipelines_mlx.utils.samplers import denoise_loop

            # Build LoRA list
            lora_paths = []
            if enable_ic_lora:
                lora_paths.append((IC_LORA_DEFAULT, ic_lora_strength))
            for i, idx in enumerate(lora_indices or []):
                if 0 <= idx < len(self.loras):
                    strength = lora_strengths[i] if i < len(lora_strengths) else 1.0
                    lora_paths.append((self.loras[idx]["path"], strength))

            self._ensure_pipeline(lora_paths)
            if self._stop_requested:
                return

            pipe = self._pipe
            video_embeds, audio_embeds = self._encode_prompt(prompt)
            if self._stop_requested:
                return

            # Ensure DiT + VAE encoder + upsampler are loaded
            if not pipe._loaded:
                self.status = "Loading model..."
                pipe.load()
                pipe._fuse_loras()

            self.status = "Preparing generation..."

            seg_idx = len(self.segments)
            out_path = str(OUT_DIR / f"colorize_seg{seg_idx:03d}.mp4")

            # Build conditionings
            video_conditioning = [(ref_video, conditioning_strength)]

            images = None
            if extend_mode and self.last_frame_path:
                from ltx_pipelines_mlx.utils.args import ImageConditioningInput
                images = [ImageConditioningInput(self.last_frame_path, 0, 1.0)]

            # Stage 1: half-res
            half_h, half_w = height // 2, width // 2
            F, H_half, W_half = compute_video_latent_shape(frames, half_h, half_w)
            video_shape = (1, F * H_half * W_half, 128)
            audio_T = compute_audio_token_count(frames, frame_rate=25.0)
            audio_shape = (1, audio_T, 128)

            video_positions_1 = compute_video_positions(F, H_half, W_half, frame_rate=25.0)
            audio_positions = compute_audio_positions(audio_T)

            stage_1_conditionings = pipe._create_conditionings(
                images=images,
                video_conditioning=video_conditioning,
                height=half_h,
                width=half_w,
                num_frames=frames,
                frame_rate=25.0,
                conditioning_attention_strength=conditioning_strength,
            )

            video_state = create_noised_state(
                base_shape=video_shape,
                conditionings=stage_1_conditionings,
                spatial_dims=(F, H_half, W_half),
                positions=video_positions_1,
                seed=seed,
                sigma=1.0,
                initial_latent=None,
            )
            audio_state = create_noised_state(
                base_shape=audio_shape,
                conditionings=[],
                spatial_dims=(F, H_half, W_half),
                positions=audio_positions,
                seed=seed + 1,
                sigma=1.0,
                initial_latent=None,
            )

            sigmas_1 = DISTILLED_SIGMAS
            x0_model = X0Model(pipe.dit)
            total_steps = len(sigmas_1) - 1

            pipe._pre_denoise_flush(video_state, audio_state)

            self.status = f"Denoising step 0/{total_steps}"

            # Hook into denoise_loop progress via monkey-patching the step callback
            _orig_step = [0]
            _self = self

            class ProgressX0Model:
                def __init__(self, inner):
                    self._inner = inner
                def __call__(self, *a, **kw):
                    _orig_step[0] += 1
                    _self.progress = min(90, int(100 * _orig_step[0] / max(total_steps, 1)))
                    _self.status = f"Denoising step {_orig_step[0]}/{total_steps}"
                    return self._inner(*a, **kw)
                def __getattr__(self, name):
                    return getattr(self._inner, name)

            output_1 = denoise_loop(
                model=ProgressX0Model(x0_model),
                video_state=video_state,
                audio_state=audio_state,
                video_text_embeds=video_embeds,
                audio_text_embeds=audio_embeds,
                sigmas=sigmas_1,
            )
            aggressive_cleanup()

            if self._stop_requested:
                return

            gen_tokens = output_1.video_latent[:, : F * H_half * W_half, :]
            video_half = pipe.video_patchifier.unpatchify(gen_tokens, (F, H_half, W_half))
            audio_latent = pipe.audio_patchifier.unpatchify(output_1.audio_latent)

            self.status = "Decoding video..."
            self.progress = 92

            # Decode (loads decoders, saves video)
            pipe._load_decoders()
            saved = pipe._decode_and_save_video(video_half, audio_latent, out_path, frame_rate=25.0)
            self.progress = 95

            # Free decoders to reclaim memory, keep DiT resident
            pipe.video_decoder_block.free()
            pipe.audio_decoder_block.free()
            aggressive_cleanup()

            if not Path(out_path).exists():
                self.status = "Error: output file not found"
                self.running = False
                return

            final_path = out_path

            if rife60:
                self.status = "RIFE interpolation..."
                rife_tmp = str(OUT_DIR / f"_rife_tmp_{seg_idx}.mp4")
                rife_out = str(OUT_DIR / f"colorize_seg{seg_idx:03d}_60fps.mp4")
                subprocess.run([
                    sys.executable, "-u", str(RIFE_DIR / "cli_video.py"),
                    "--video", out_path, "--exp", "1", "--out", rife_tmp
                ], cwd=str(RIFE_DIR), capture_output=True)
                subprocess.run([
                    "ffmpeg", "-y", "-i", rife_tmp, "-r", "60",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", rife_out
                ], capture_output=True)
                if Path(rife_out).exists():
                    final_path = rife_out
                Path(rife_tmp).unlink(missing_ok=True)

            self.segments.append(final_path)

            # Extract last frame for extend
            self.status = "Extracting last frame..."
            lf = str(OUT_DIR / f"_last_frame_{seg_idx}.png")
            subprocess.run([
                "ffmpeg", "-y", "-sseof", "-0.04", "-i", out_path,
                "-frames:v", "1", "-update", "1", lf
            ], capture_output=True)
            if Path(lf).exists():
                self.last_frame_path = lf

            # Cumulate video
            if len(self.segments) > 1:
                self.status = "Concatenating segments..."
                concat_list = str(OUT_DIR / "_concat_list.txt")
                with open(concat_list, "w") as f:
                    for s in self.segments:
                        f.write(f"file '{s}'\n")
                cumul = str(OUT_DIR / "colorize_cumul.mp4")
                subprocess.run([
                    "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                    "-i", concat_list, "-c", "copy", cumul
                ], capture_output=True)
                self.cumul_path = cumul
            else:
                self.cumul_path = final_path

            self.progress = 100
            self.status = f"Done — segment {seg_idx}"

        except Exception as e:
            self.status = f"Error: {e}"
            traceback.print_exc()
        finally:
            self.running = False

    def reset_segments(self):
        self.segments = []
        self.cumul_path = None
        self.last_frame_path = None
        self.status = "Reset"
        return {"ok": True}


HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>LTX-2.3 IC-LoRA Colorize</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, system-ui, sans-serif; background: #1a1a2e; color: #e0e0e0; padding: 16px; }
h1 { font-size: 18px; margin-bottom: 12px; color: #fff; }
.row { display: flex; gap: 12px; margin-bottom: 10px; align-items: center; }
.col { display: flex; flex-direction: column; gap: 6px; }
label { font-size: 12px; color: #aaa; }
input, select, textarea { background: #16213e; border: 1px solid #333; color: #fff; padding: 6px 10px;
  border-radius: 4px; font-size: 13px; }
textarea { width: 100%; height: 60px; resize: vertical; }
input[type=number] { width: 70px; }
input[type=range] { width: 120px; }
button { padding: 8px 16px; border: none; border-radius: 4px; cursor: pointer; font-size: 13px; font-weight: 600; }
.btn-gen { background: #0f3460; color: #fff; }
.btn-gen:hover { background: #1a5276; }
.btn-ext { background: #533483; color: #fff; }
.btn-ext:hover { background: #6c44a2; }
.btn-stop { background: #c0392b; color: #fff; }
.btn-reset { background: #555; color: #fff; }
.btn-gen:disabled, .btn-ext:disabled { opacity: 0.5; cursor: not-allowed; }
.progress-bar { width: 100%; height: 20px; background: #16213e; border-radius: 10px; overflow: hidden; margin: 8px 0; }
.progress-fill { height: 100%; background: linear-gradient(90deg, #0f3460, #533483); transition: width 0.3s; }
#status { font-size: 12px; color: #aaa; margin-bottom: 8px; }
.lora-row { display: flex; gap: 8px; align-items: center; margin: 4px 0; }
.lora-row select { flex: 1; }
.lora-row input { width: 60px; }
#video-preview { max-width: 100%; max-height: 300px; border-radius: 6px; margin-top: 8px; background: #000; }
.section { background: #16213e; padding: 12px; border-radius: 6px; margin-bottom: 10px; }
.section h2 { font-size: 14px; margin-bottom: 8px; color: #ccc; }
.check-row { display: flex; align-items: center; gap: 8px; }
.check-row input[type=checkbox] { width: 16px; height: 16px; }
#ref-video-input { width: 100%; }
</style></head><body>
<h1>LTX-2.3 IC-LoRA Colorize</h1>

<div class="section">
  <h2>Prompt</h2>
  <textarea id="prompt" placeholder="Describe the scene...">mila, consistent facial identity, blonde ponytail, soft facial features, expressive eyes, natural skin texture, realistic anatomy, full body fashion portrait, fitted cream mini dress, elegant high heels, small luxury handbag, standing confidently on a Monaco boulevard, luxury hotel entrance, ornate European architecture, palm trees, exotic sports cars, bright Mediterranean daylight, premium lifestyle photography, cinematic lighting, shallow depth of field, photorealistic, highly detailed</textarea>
</div>

<div class="section">
  <h2>Reference Video (grayscale)</h2>
  <input type="text" id="ref-video-input" value="" placeholder="Path to grayscale reference video (.mp4)">
</div>

<div class="section">
  <h2>Settings</h2>
  <div class="row">
    <div class="col"><label>Height</label><input type="number" id="height" value="960" step="32"></div>
    <div class="col"><label>Width</label><input type="number" id="width" value="544" step="32"></div>
    <div class="col"><label>Frames</label><input type="number" id="frames" value="121" step="8"></div>
    <div class="col"><label>Seed</label><input type="number" id="seed" value="42"></div>
  </div>
  <div class="row">
    <div class="col">
      <label>IC-LoRA strength: <span id="ic-val">1.0</span></label>
      <input type="range" id="ic-strength" min="0" max="2" step="0.1" value="1.0"
        oninput="document.getElementById('ic-val').textContent=this.value">
    </div>
    <div class="col">
      <label>Conditioning: <span id="cond-val">1.0</span></label>
      <input type="range" id="cond-strength" min="0" max="2" step="0.1" value="1.0"
        oninput="document.getElementById('cond-val').textContent=this.value">
    </div>
  </div>
  <div class="row">
    <div class="check-row"><input type="checkbox" id="enable-ic-lora" checked><label>IC-LoRA Colorization</label></div>
    <div class="check-row"><input type="checkbox" id="skip-stage2" checked><label>Skip Stage 2 (faster, lower res)</label></div>
    <div class="check-row"><input type="checkbox" id="rife60" checked><label>RIFE 60fps</label></div>
  </div>
</div>

<div class="section">
  <h2>Extra LoRAs</h2>
  <div id="lora-list"></div>
  <button class="btn-reset" onclick="addLoraRow()" style="margin-top:6px;">+ Add LoRA</button>
</div>

<div class="section">
  <div class="row">
    <button class="btn-gen" id="btn-generate" onclick="doGenerate(false)">Generate (T2V)</button>
    <button class="btn-ext" id="btn-extend" onclick="doGenerate(true)">Extend (from last frame)</button>
    <button class="btn-stop" onclick="doStop()">Stop</button>
    <button class="btn-reset" onclick="doReset()">Reset Segments</button>
  </div>
  <div class="progress-bar"><div class="progress-fill" id="progress-fill" style="width:0%"></div></div>
  <div id="status">Ready</div>
  <div id="segment-count"></div>
</div>

<video id="video-preview" controls></video>

<script>
let loras = [];
let pollTimer = null;

async function init() {
  loras = await pywebview.api.get_loras();
  pollTimer = setInterval(pollState, 1000);
}

function addLoraRow() {
  const list = document.getElementById('lora-list');
  const row = document.createElement('div');
  row.className = 'lora-row';
  let opts = '<option value="-1">None</option>';
  loras.forEach((l, i) => { opts += `<option value="${i}">${l.label} (${l.size_mb}MB)</option>`; });
  row.innerHTML = `<select>${opts}</select><input type="number" value="1.0" step="0.1" min="0" max="2" placeholder="str"><button class="btn-reset" onclick="this.parentElement.remove()">x</button>`;
  list.appendChild(row);
}

function getLoraSelections() {
  const rows = document.querySelectorAll('#lora-list .lora-row');
  const indices = [], strengths = [];
  rows.forEach(r => {
    const idx = parseInt(r.querySelector('select').value);
    const str = parseFloat(r.querySelector('input').value);
    if (idx >= 0) { indices.push(idx); strengths.push(str); }
  });
  return { indices, strengths };
}

async function doGenerate(extend) {
  const { indices, strengths } = getLoraSelections();
  await pywebview.api.generate(
    document.getElementById('prompt').value,
    document.getElementById('ref-video-input').value,
    parseInt(document.getElementById('height').value),
    parseInt(document.getElementById('width').value),
    parseInt(document.getElementById('frames').value),
    parseInt(document.getElementById('seed').value),
    indices, strengths,
    parseFloat(document.getElementById('ic-strength').value),
    parseFloat(document.getElementById('cond-strength').value),
    document.getElementById('skip-stage2').checked,
    document.getElementById('rife60').checked,
    extend,
    document.getElementById('enable-ic-lora').checked
  );
}

async function doStop() { await pywebview.api.stop(); }
async function doReset() { await pywebview.api.reset_segments(); }

async function pollState() {
  const s = await pywebview.api.get_state();
  document.getElementById('progress-fill').style.width = s.progress + '%';
  document.getElementById('status').textContent = s.status;
  document.getElementById('btn-generate').disabled = s.running;
  document.getElementById('btn-extend').disabled = s.running || s.segments.length === 0;
  document.getElementById('segment-count').textContent = s.segments.length > 0
    ? `Segments: ${s.segments.length}` : '';
  if (s.cumul_path && !s.running) {
    const vid = document.getElementById('video-preview');
    const src = 'file://' + s.cumul_path + '?t=' + Date.now();
    if (!vid.src.includes(s.cumul_path)) { vid.src = src; vid.load(); }
  }
}

window.addEventListener('pywebviewready', init);
</script>
</body></html>"""


if __name__ == "__main__":
    api = Api()
    window = webview.create_window(
        "LTX-2.3 IC-LoRA Colorize",
        html=HTML,
        js_api=api,
        width=700, height=900,
        resizable=True,
    )
    webview.start(debug=False)
