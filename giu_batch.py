"""LTX-2.3 Batch T2V GUI — distilled, cached embeddings, sweet-spot presets.
pywebview panel. Resident model: pipeline + text embeddings stay loaded.
Batch = generate N videos with different seeds in one pass (stacked latents).
Two-Mac split (blocks 0-20 local, 21-47 remote) via ltxv-duo hooks.
"""
import sys, os, time, json, subprocess, threading, traceback
from pathlib import Path

_LTX_ROOT = Path(os.path.expanduser("~/ltx-2-mlx"))
sys.path.insert(0, str(_LTX_ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(_LTX_ROOT / "packages/ltx-pipelines-mlx/src"))

_DUO_ROOT = Path(os.path.expanduser("~/ltxv-duo"))
sys.path.insert(0, str(_DUO_ROOT / "ltx25_split"))

import webview

MODEL_DIR = Path(os.path.expanduser("~/ltx-2-mlx/models/pinkcherry-ltx23-ssd"))
DISTILLED_LORA = str(MODEL_DIR / "ltx-2.3-22b-distilled-lora-384-1.1.safetensors")
EMBEDS_DIR = Path(os.path.expanduser("~/outputs/ltx25_gui"))
OUT_DIR = Path(os.path.expanduser("~/outputs/ltx25_gui/batch"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

LORA_SCAN_DIRS = [
    Path(os.path.expanduser("~/Documents")),
    Path(os.path.expanduser("~/Desktop/LoRAs by model/LTX-2.x 22B")),
    Path(os.path.expanduser("~/ltx-2-mlx/models/pinkcherry-ltx23-ssd")),
    Path(os.path.expanduser("~/Downloads")),
]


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


SPLIT = 21
TE_SPLIT = 24
sys.path.insert(0, str(_LTX_ROOT / "api_server"))
from tb_detect import resolve_peer
REMOTE_HOST = resolve_peer()

SWEET_SPOTS = [
    {"label": "Quick 9f 256x256", "frames": 9, "h": 256, "w": 256, "max_batch": 8, "two_mac": False, "note": "~11s/step, test quality"},
    {"label": "Long 121f 256x256", "frames": 121, "h": 256, "w": 256, "max_batch": 4, "two_mac": False, "note": "best single-Mac: 65s/vid"},
    {"label": "HD 121f 480x704", "frames": 121, "h": 480, "w": 704, "max_batch": 1, "two_mac": True, "note": "2-Mac, max quality"},
    {"label": "HD 121f 544x960", "frames": 121, "h": 544, "w": 960, "max_batch": 1, "two_mac": True, "note": "2-Mac, ultra quality"},
    {"label": "HD 121f 768x1280", "frames": 121, "h": 768, "w": 1280, "max_batch": 1, "two_mac": True, "note": "2-Mac, extreme (may swap)"},
]


def _install_split_hooks():
    import remote_range
    import text_encoder_split

    ckpt_dev = os.path.expanduser("~/ltx-2-mlx/models/pinkcherry-ltx23-ssd/transformer-dev.safetensors")
    remote_range._HAS_BLOCKS[(REMOTE_HOST, ckpt_dev)] = True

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
        self.running = False
        self.progress = 0
        self.status = "Ready"
        self.stop_requested = False
        self.results = []
        self.loras = scan_loras()

        self._pipe = None
        self._cached_prompt = None
        self._cached_embeds = None
        self._split_installed = False
        self._current_lora_key = None

    def get_state(self):
        return {
            "running": self.running,
            "progress": self.progress,
            "status": self.status,
            "results": self.results[-20:],
            "sweet_spots": SWEET_SPOTS,
            "loras": self.loras,
        }

    def generate(self, prompt, height, width, frames, seed, batch_size, num_batches,
                 with_audio, two_mac, lora_indices, lora_strengths):
        if self.running:
            return {"error": "Already running"}
        self.running = True
        self.stop_requested = False
        self.progress = 0
        self.status = "Starting..."

        lora_paths = [(DISTILLED_LORA, 1.0)]
        for i, idx in enumerate(lora_indices or []):
            if 0 <= idx < len(self.loras):
                strength = float(lora_strengths[i]) if i < len(lora_strengths or []) else 1.0
                lora_paths.append((self.loras[idx]["path"], strength))

        threading.Thread(target=self._run, args=(
            prompt, int(height), int(width), int(frames), int(seed),
            int(batch_size), int(num_batches), bool(with_audio), bool(two_mac),
            lora_paths), daemon=True).start()
        return {"ok": True}

    def stop(self):
        self.stop_requested = True
        self.status = "Stopping..."
        return {"ok": True}

    def _encode_prompt(self, prompt):
        import mlx.core as mx
        from ltx_core_mlx.utils.memory import aggressive_cleanup

        if self._cached_prompt == prompt and self._cached_embeds is not None:
            self.status = "Using cached embeddings"
            return self._cached_embeds

        embeds_file = EMBEDS_DIR / f"_batch_embeds.safetensors"
        if embeds_file.exists() and self._cached_prompt is None:
            try:
                data = mx.load(str(embeds_file))
                if "prompt" in data:
                    pass
            except Exception:
                pass

        self.status = "Loading Gemma for prompt encoding..."
        self._pipe._load_text_encoder()
        self.status = "Encoding prompt..."
        video_embeds, audio_embeds = self._pipe._encode_text(prompt)
        mx.eval(video_embeds, audio_embeds)
        self._pipe.prompt_encoder.free()
        aggressive_cleanup()

        mx.save_safetensors(str(embeds_file), {
            "video_embeds": video_embeds,
            "audio_embeds": audio_embeds,
        })

        self._cached_prompt = prompt
        self._cached_embeds = (video_embeds, audio_embeds)
        return video_embeds, audio_embeds

    def _ensure_pipeline(self, lora_paths):
        if self._pipe is None:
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
            self._current_lora_key = tuple(sorted(lora_paths))
        else:
            new_key = tuple(sorted(lora_paths))
            if new_key != self._current_lora_key:
                self.status = "Switching LoRAs..."
                self._pipe._lora_paths = [(p, s) for p, s in lora_paths]
                if self._pipe._loaded:
                    from ltx_core_mlx.utils.memory import aggressive_cleanup
                    self._pipe._reload_clean_transformer()
                    self._pipe._lora_paths = [(p, s) for p, s in lora_paths]
                    self._pipe._fuse_loras()
                    aggressive_cleanup()
                self._current_lora_key = new_key

    def _run(self, prompt, height, width, frames, seed, batch_size, num_batches, with_audio, two_mac, lora_paths):
        try:
            import mlx.core as mx
            from ltx_core_mlx.components.patchifiers import compute_video_latent_shape
            from ltx_core_mlx.conditioning.types.latent_cond import LatentState
            from ltx_core_mlx.model.transformer.model import X0Model
            from ltx_core_mlx.utils.memory import aggressive_cleanup
            from ltx_core_mlx.utils.positions import (
                compute_audio_positions, compute_audio_token_count, compute_video_positions,
            )
            from ltx_pipelines_mlx.scheduler import DISTILLED_SIGMAS, STAGE_2_SIGMAS
            from ltx_pipelines_mlx.utils.helpers import create_noised_state
            from ltx_pipelines_mlx.utils.samplers import denoise_loop

            if two_mac and not self._split_installed:
                self.status = "Installing 2-Mac split hooks..."
                _install_split_hooks()
                self._split_installed = True

            self._ensure_pipeline(lora_paths)
            if self.stop_requested:
                return

            video_embeds, audio_embeds = self._encode_prompt(prompt)
            if self.stop_requested:
                return

            pipe = self._pipe
            if not pipe._loaded:
                self.status = "Loading transformer..."
                pipe.load()
                pipe._fuse_loras()

            FRAME_RATE = 25.0

            # Stage 1: half-resolution
            half_h, half_w = height // 2, width // 2
            F, H_half, W_half = compute_video_latent_shape(frames, half_h, half_w)
            video_shape_1 = (1, F * H_half * W_half, 128)
            audio_T = compute_audio_token_count(frames, frame_rate=FRAME_RATE)
            audio_shape = (1, audio_T, 128)
            video_positions_1 = compute_video_positions(F, H_half, W_half, frame_rate=FRAME_RATE)
            audio_positions = compute_audio_positions(audio_T)

            # Stage 2: full-resolution
            H_full = H_half * 2
            W_full = W_half * 2
            video_positions_2 = compute_video_positions(F, H_full, W_full, frame_rate=FRAME_RATE)

            sigmas_1 = DISTILLED_SIGMAS
            sigmas_2 = STAGE_2_SIGMAS
            total_steps_1 = len(sigmas_1) - 1
            total_steps_2 = len(sigmas_2) - 1
            total_steps_per_vid = total_steps_1 + total_steps_2
            total_videos = batch_size * num_batches
            done_videos = 0

            def _stack(states):
                return LatentState(
                    latent=mx.concatenate([s.latent for s in states], axis=0),
                    clean_latent=mx.concatenate([s.clean_latent for s in states], axis=0),
                    denoise_mask=mx.concatenate([s.denoise_mask for s in states], axis=0),
                    positions=mx.concatenate([s.positions for s in states], axis=0) if states[0].positions is not None else None,
                    attention_mask=mx.concatenate([s.attention_mask for s in states], axis=0) if states[0].attention_mask is not None else None,
                )

            x0_model = X0Model(pipe.dit)

            for batch_idx in range(num_batches):
                if self.stop_requested:
                    break

                current_batch = batch_size
                batch_seeds = [seed + done_videos + i for i in range(current_batch)]

                # === STAGE 1: half-res, batched ===
                self.status = f"Batch {batch_idx+1}/{num_batches} — Stage 1 ({half_h}x{half_w})..."
                video_states_1 = []
                audio_states_1 = []
                for s in batch_seeds:
                    video_states_1.append(create_noised_state(
                        base_shape=video_shape_1, conditionings=[],
                        spatial_dims=(F, H_half, W_half), positions=video_positions_1,
                        seed=s, sigma=1.0, initial_latent=None,
                    ))
                    audio_states_1.append(create_noised_state(
                        base_shape=audio_shape, conditionings=[],
                        spatial_dims=(F, H_half, W_half), positions=audio_positions,
                        seed=s + 1, sigma=1.0, initial_latent=None,
                    ))

                batched_video_1 = _stack(video_states_1)
                batched_audio_1 = _stack(audio_states_1)
                b_video_embeds = mx.concatenate([video_embeds] * current_batch, axis=0)
                b_audio_embeds = mx.concatenate([audio_embeds] * current_batch, axis=0)

                pipe._pre_denoise_flush(batched_video_1, batched_audio_1)
                step_count = [0]
                _self = self

                class ProgressModel1:
                    def __init__(self, inner): self._inner = inner
                    def __call__(self, *a, **kw):
                        step_count[0] += 1
                        p = step_count[0] / total_steps_1
                        overall = (done_videos + current_batch * p * (total_steps_1 / total_steps_per_vid)) / total_videos
                        _self.progress = min(90, int(100 * overall))
                        _self.status = f"Batch {batch_idx+1}/{num_batches} — Stage 1 step {step_count[0]}/{total_steps_1}"
                        return self._inner(*a, **kw)
                    def __getattr__(self, name): return getattr(self._inner, name)

                t0 = time.time()
                output_1 = denoise_loop(
                    model=ProgressModel1(x0_model),
                    video_state=batched_video_1, audio_state=batched_audio_1,
                    video_text_embeds=b_video_embeds, audio_text_embeds=b_audio_embeds,
                    sigmas=sigmas_1,
                )
                t_stage1 = time.time() - t0
                aggressive_cleanup()

                # === UPSCALE + STAGE 2: per-video (full-res too big to batch) ===
                self.status = f"Batch {batch_idx+1}/{num_batches} — Upscale + Stage 2..."

                # Remove LoRA for stage 2 (clean model)
                pipe._reload_clean_transformer()
                x0_model_clean = X0Model(pipe.dit)

                pipe._load_decoders()

                for i in range(current_batch):
                    if self.stop_requested:
                        break

                    s = batch_seeds[i]
                    self.status = f"Video {done_videos+1}/{total_videos} — Upscaling..."

                    # Extract this video's stage 1 output
                    vid_latent_1 = output_1.video_latent[i:i+1, :F * H_half * W_half, :]
                    aud_latent_1 = output_1.audio_latent[i:i+1]

                    video_half = pipe.video_patchifier.unpatchify(vid_latent_1, (F, H_half, W_half))

                    # Upscale: denormalize -> spatial_upscaler_x2 -> normalize
                    video_mlx = video_half.transpose(0, 2, 3, 4, 1)
                    video_denorm = pipe.vae_encoder.denormalize_latent(video_mlx)
                    video_denorm = video_denorm.transpose(0, 4, 1, 2, 3)
                    video_upscaled = pipe.upsampler(video_denorm)
                    video_up_mlx = video_upscaled.transpose(0, 2, 3, 4, 1)
                    video_up_mlx = pipe.vae_encoder.normalize_latent(video_up_mlx)
                    video_upscaled = video_up_mlx.transpose(0, 4, 1, 2, 3)
                    mx.eval(video_upscaled)

                    video_tokens_up, _ = pipe.video_patchifier.patchify(video_upscaled)

                    start_sigma = sigmas_2[0]

                    video_state_2 = create_noised_state(
                        base_shape=video_tokens_up.shape, conditionings=[],
                        spatial_dims=(F, H_full, W_full), positions=video_positions_2,
                        seed=s + 2, sigma=start_sigma,
                        initial_latent=video_tokens_up, legacy_scalar_blend=True,
                    )
                    audio_state_2 = create_noised_state(
                        base_shape=aud_latent_1.shape, conditionings=[],
                        spatial_dims=(F, H_full, W_full), positions=audio_positions,
                        seed=s + 2, sigma=start_sigma,
                        initial_latent=aud_latent_1,
                    )

                    self.status = f"Video {done_videos+1}/{total_videos} — Stage 2 ({H_full*32}x{W_full*32})..."

                    pipe._pre_denoise_flush(video_state_2, audio_state_2)

                    step_count_2 = [0]
                    class ProgressModel2:
                        def __init__(self, inner): self._inner = inner
                        def __call__(self, *a, **kw):
                            step_count_2[0] += 1
                            s1_frac = total_steps_1 / total_steps_per_vid
                            s2_frac = step_count_2[0] / total_steps_2 * (1 - s1_frac)
                            overall = (done_videos + s1_frac + s2_frac) / total_videos
                            _self.progress = min(95, int(100 * overall))
                            _self.status = f"Video {done_videos+1}/{total_videos} — Stage 2 step {step_count_2[0]}/{total_steps_2}"
                            return self._inner(*a, **kw)
                        def __getattr__(self, name): return getattr(self._inner, name)

                    t2 = time.time()
                    output_2 = denoise_loop(
                        model=ProgressModel2(x0_model_clean),
                        video_state=video_state_2, audio_state=audio_state_2,
                        video_text_embeds=video_embeds, audio_text_embeds=audio_embeds,
                        sigmas=sigmas_2,
                    )
                    t_stage2 = time.time() - t2

                    # Decode
                    self.status = f"Video {done_videos+1}/{total_videos} — Decoding..."
                    video_final = pipe.video_patchifier.unpatchify(output_2.video_latent, (F, H_full, W_full))
                    audio_final = pipe.audio_patchifier.unpatchify(output_2.audio_latent) if with_audio else None

                    out_path = str(OUT_DIR / f"batch_{frames}f_{height}x{width}_s{s}.mp4")
                    pipe._decode_and_save_video(video_final, audio_final, out_path, frame_rate=FRAME_RATE)

                    done_videos += 1
                    self.results.append({
                        "path": out_path,
                        "seed": s,
                        "time_stage1": round(t_stage1 / current_batch, 1),
                        "time_stage2": round(t_stage2, 1),
                    })

                # Re-fuse LoRA for next batch's stage 1
                if batch_idx < num_batches - 1:
                    pipe._fuse_loras()
                    x0_model = X0Model(pipe.dit)

                pipe.video_decoder_block.free()
                pipe.audio_decoder_block.free()
                aggressive_cleanup()

            self.progress = 100
            self.status = f"Done — {done_videos} videos generated"

        except Exception as e:
            self.status = f"Error: {e}"
            traceback.print_exc()
        finally:
            self.running = False


HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>LTX-2.3 Batch Generator</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, system-ui, sans-serif; background: #1a1a2e; color: #e0e0e0; padding: 16px; }
h1 { font-size: 18px; margin-bottom: 12px; color: #fff; }
.row { display: flex; gap: 12px; margin-bottom: 10px; align-items: center; flex-wrap: wrap; }
.col { display: flex; flex-direction: column; gap: 4px; }
label { font-size: 12px; color: #aaa; }
input, select, textarea { background: #16213e; border: 1px solid #333; color: #fff; padding: 6px 10px;
  border-radius: 4px; font-size: 13px; }
textarea { width: 100%; height: 80px; resize: vertical; }
input[type=number] { width: 80px; }
button { padding: 8px 16px; border: none; border-radius: 4px; cursor: pointer; font-size: 13px; font-weight: 600; }
.btn-gen { background: #0f3460; color: #fff; }
.btn-gen:hover { background: #1a5276; }
.btn-stop { background: #c0392b; color: #fff; }
.btn-gen:disabled { opacity: 0.5; cursor: not-allowed; }
.progress-bar { width: 100%; height: 20px; background: #16213e; border-radius: 10px; overflow: hidden; margin: 8px 0; }
.progress-fill { height: 100%; background: linear-gradient(90deg, #0f3460, #533483); transition: width 0.3s; }
#status { font-size: 12px; color: #aaa; margin-bottom: 8px; }
.section { background: #16213e; padding: 12px; border-radius: 6px; margin-bottom: 10px; }
.section h2 { font-size: 14px; margin-bottom: 8px; color: #ccc; }
.preset-btn { background: #2d3a5e; color: #ccc; padding: 6px 12px; margin: 3px; border: 1px solid #444;
  border-radius: 4px; cursor: pointer; font-size: 12px; }
.preset-btn:hover { background: #3d4a7e; color: #fff; }
.preset-btn.active { background: #0f3460; border-color: #5dade2; color: #fff; }
.result-item { background: #0d1b2a; padding: 8px 12px; border-radius: 4px; margin: 4px 0;
  font-size: 12px; display: flex; justify-content: space-between; align-items: center; }
.result-item .seed { color: #5dade2; }
.result-item .time { color: #aaa; }
#results-list { max-height: 200px; overflow-y: auto; }
video { max-width: 100%; max-height: 250px; border-radius: 6px; margin-top: 6px; background: #000; }
.check-row { display: flex; align-items: center; gap: 6px; }
.check-row input[type=checkbox] { width: 16px; height: 16px; }
.note { font-size: 11px; color: #777; margin-top: 2px; }
</style></head><body>
<h1>LTX-2.3 Batch Generator</h1>

<div class="section">
  <h2>Prompt</h2>
  <textarea id="prompt">mila, consistent facial identity, blonde ponytail, soft facial features, expressive eyes, natural skin texture, realistic anatomy, seated inside a luxury car, fitted black T-shirt, denim jeans, relaxed elegant pose, hands on steering wheel driving naturally  the center car  while speaking , tan leather seats, premium dashboard, ambient interior lighting, polished metal details, city street visible through the window, luxury automotive lifestyle photography, cinematic lighting, photorealistic, highly detailed, speaking naturally with expressive facial movements and accurate lip-sync, saying: "Yeah, maybe the others are better, but we use LoRA and LTX."</textarea>
</div>

<div class="section">
  <h2>Sweet Spot Presets</h2>
  <div id="presets"></div>
</div>

<div class="section">
  <h2>Settings</h2>
  <div class="row">
    <div class="col"><label>Height</label><input type="number" id="height" value="256" step="32"></div>
    <div class="col"><label>Width</label><input type="number" id="width" value="256" step="32"></div>
    <div class="col"><label>Frames</label><input type="number" id="frames" value="121" step="8"></div>
    <div class="col"><label>Seed</label><input type="number" id="seed" value="42"></div>
  </div>
  <div class="row">
    <div class="col"><label>Batch size</label><input type="number" id="batch-size" value="4" min="1" max="8"></div>
    <div class="col"><label>Num batches</label><input type="number" id="num-batches" value="1" min="1" max="20"></div>
    <div class="col"><label>Total videos</label><span id="total-videos" style="color:#5dade2;font-size:14px;padding-top:4px;">4</span></div>
  </div>
  <div class="row">
    <div class="check-row"><input type="checkbox" id="with-audio" checked><label>Generate audio</label></div>
    <div class="check-row"><input type="checkbox" id="two-mac"><label>Two-Mac split (for HD)</label></div>
  </div>
</div>

<div class="section">
  <h2>Extra LoRAs (distilled always active)</h2>
  <div id="lora-list"></div>
  <button style="background:#2d3a5e;color:#ccc;padding:5px 10px;border:1px solid #444;border-radius:4px;cursor:pointer;font-size:12px;margin-top:4px;" onclick="addLoraRow()">+ Add LoRA</button>
</div>

<div class="section">
  <div class="row">
    <button class="btn-gen" id="btn-generate" onclick="doGenerate()">Generate Batch</button>
    <button class="btn-stop" onclick="doStop()">Stop</button>
  </div>
  <div class="progress-bar"><div class="progress-fill" id="progress-fill" style="width:0%"></div></div>
  <div id="status">Ready</div>
</div>

<div class="section">
  <h2>Results</h2>
  <div id="results-list"></div>
  <video id="video-preview" controls style="display:none;"></video>
</div>

<script>
let presets = [];
let loras = [];
let pollTimer = null;
let activePreset = -1;

async function init() {
  const s = await pywebview.api.get_state();
  presets = s.sweet_spots || [];
  loras = s.loras || [];
  renderPresets();
  updateTotal();
}

function addLoraRow() {
  const el = document.getElementById('lora-list');
  const idx = el.children.length;
  const div = document.createElement('div');
  div.style.cssText = 'display:flex;gap:8px;align-items:center;margin:4px 0;';
  div.innerHTML = `<select class="lora-select" style="flex:1;background:#0d1b2a;border:1px solid #333;color:#fff;padding:4px 8px;border-radius:4px;font-size:12px;">
    ${loras.map((l,i) => `<option value="${i}">${l.label} (${l.size_mb} MB)</option>`).join('')}
  </select>
  <input type="number" class="lora-strength" value="1.0" min="0" max="2" step="0.1" style="width:60px;background:#0d1b2a;border:1px solid #333;color:#fff;padding:4px;border-radius:4px;font-size:12px;">
  <button onclick="this.parentElement.remove()" style="background:#c0392b;color:#fff;border:none;border-radius:4px;padding:3px 8px;cursor:pointer;font-size:11px;">X</button>`;
  el.appendChild(div);
}

function getLoraSelections() {
  const indices = [], strengths = [];
  document.querySelectorAll('#lora-list > div').forEach(row => {
    indices.push(parseInt(row.querySelector('.lora-select').value));
    strengths.push(parseFloat(row.querySelector('.lora-strength').value));
  });
  return {indices, strengths};
}

function renderPresets() {
  const el = document.getElementById('presets');
  el.innerHTML = presets.map((p, i) =>
    `<button class="preset-btn${i===activePreset?' active':''}" onclick="selectPreset(${i})">${p.label}<br><span class="note">${p.note}</span></button>`
  ).join('');
}

function selectPreset(i) {
  activePreset = i;
  const p = presets[i];
  document.getElementById('height').value = p.h;
  document.getElementById('width').value = p.w;
  document.getElementById('frames').value = p.frames;
  document.getElementById('batch-size').value = p.max_batch;
  document.getElementById('two-mac').checked = !!p.two_mac;
  renderPresets();
  updateTotal();
}

function updateTotal() {
  const bs = parseInt(document.getElementById('batch-size').value) || 1;
  const nb = parseInt(document.getElementById('num-batches').value) || 1;
  document.getElementById('total-videos').textContent = bs * nb;
}

document.getElementById('batch-size').addEventListener('input', updateTotal);
document.getElementById('num-batches').addEventListener('input', updateTotal);

async function doGenerate() {
  const prompt = document.getElementById('prompt').value;
  const height = document.getElementById('height').value;
  const width = document.getElementById('width').value;
  const frames = document.getElementById('frames').value;
  const seed = document.getElementById('seed').value;
  const batchSize = document.getElementById('batch-size').value;
  const numBatches = document.getElementById('num-batches').value;
  const withAudio = document.getElementById('with-audio').checked;
  const twoMac = document.getElementById('two-mac').checked;
  const loraSel = getLoraSelections();
  document.getElementById('btn-generate').disabled = true;
  await pywebview.api.generate(prompt, height, width, frames, seed, batchSize, numBatches, withAudio, twoMac, loraSel.indices, loraSel.strengths);
  pollTimer = setInterval(pollState, 500);
}

async function doStop() {
  await pywebview.api.stop();
}

async function pollState() {
  const s = await pywebview.api.get_state();
  document.getElementById('progress-fill').style.width = s.progress + '%';
  document.getElementById('status').textContent = s.status;
  if (!s.running) {
    clearInterval(pollTimer);
    document.getElementById('btn-generate').disabled = false;
  }
  renderResults(s.results || []);
}

function renderResults(results) {
  const el = document.getElementById('results-list');
  el.innerHTML = results.map(r =>
    `<div class="result-item" onclick="playVideo('${r.path.replace(/'/g, "\\'")}')">
      <span class="seed">seed ${r.seed}</span>
      <span class="time">S1: ${r.time_stage1}s | S2: ${r.time_stage2}s</span>
      <span>${r.path.split('/').pop()}</span>
    </div>`
  ).join('');
}

function playVideo(path) {
  const v = document.getElementById('video-preview');
  v.src = 'file://' + path;
  v.style.display = 'block';
  v.play();
}

window.addEventListener('pywebviewready', init);
</script>
</body></html>"""

if __name__ == "__main__":
    api = Api()
    _icon_path = str(_LTX_ROOT / "ltx_batch_icon.png")
    window = webview.create_window(
        "LTX-2.3 Batch Generator",
        html=HTML,
        js_api=api,
        width=700,
        height=850,
    )
    webview.start(icon=_icon_path, debug=False)
