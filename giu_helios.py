"""LTX-Helios — Autoregressive long video generation with LTX-2.3.
Helios-inspired chunk-based pipeline: I2V conditioning between chunks,
overlap blending, optional RIFE 2x interpolation, audio stitching.
pywebview GUI. Resident model: pipeline stays loaded across chunks.
"""
import sys, os, time, json, subprocess, threading, traceback, tempfile, shutil
from pathlib import Path

_LTX_ROOT = Path(os.path.expanduser("~/ltx-2-mlx"))
sys.path.insert(0, str(_LTX_ROOT / "packages/ltx-core-mlx/src"))
sys.path.insert(0, str(_LTX_ROOT / "packages/ltx-pipelines-mlx/src"))

_DUO_ROOT = Path(os.path.expanduser("~/ltxv-duo"))
sys.path.insert(0, str(_DUO_ROOT / "ltx25_split"))

_RIFE_ROOT = Path(os.path.expanduser("~/rife-mlx"))
sys.path.insert(0, str(_RIFE_ROOT))

import webview

MODEL_DIR = Path(os.path.expanduser("~/ltx-2-mlx/models/pinkcherry-ltx23-ssd"))
OUT_DIR = Path(os.path.expanduser("~/outputs/ltx_helios"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_FRAMES = 121
OVERLAP_FRAMES = 16
FPS = 24
SPLIT = 21
TE_SPLIT = 24
sys.path.insert(0, str(_LTX_ROOT / "api_server"))
from tb_detect import resolve_peer
REMOTE_HOST = resolve_peer()


def _install_split_hooks():
    try:
        import remote_range
        host_ip = REMOTE_HOST
        if not host_ip:
            return False
        remote_range.install(host=host_ip, split=SPLIT, te_split=TE_SPLIT)
        return True
    except Exception as e:
        print(f"Two-Mac hooks failed: {e}")
        return False


class Api:
    def __init__(self):
        self._pipe = None
        self._running = False
        self._cancel = False
        self._progress = {"chunk": 0, "total_chunks": 0, "step": 0, "total_steps": 0,
                          "phase": "idle", "log": ""}

    def get_progress(self):
        return self._progress

    def cancel(self):
        self._cancel = True
        return {"ok": True}

    def generate(self, params):
        if self._running:
            return {"error": "Already running"}
        self._cancel = False
        self._running = True
        threading.Thread(target=self._run, args=(params,), daemon=True).start()
        return {"ok": True}

    def _log(self, msg):
        self._progress["log"] = msg
        print(f"[helios] {msg}")

    def _ensure_pipeline(self):
        if self._pipe is not None:
            return
        self._log("Loading pipeline...")
        from ltx_pipelines_mlx.ic_lora import ICLoraPipeline
        self._pipe = ICLoraPipeline(
            model_dir=str(MODEL_DIR),
            lora_paths=[],
            low_memory=True,
            low_ram_streaming=True,
        )

    def _run(self, params):
        try:
            import mlx.core as mx

            prompt = params["prompt"]
            total_seconds = int(params.get("duration", 10))
            height = int(params.get("height", 480))
            width = int(params.get("width", 704))
            chunk_frames = int(params.get("chunk_frames", CHUNK_FRAMES))
            overlap = int(params.get("overlap", OVERLAP_FRAMES))
            use_rife = bool(params.get("use_rife", True))
            use_two_mac = bool(params.get("two_mac", False))
            seed = int(params.get("seed", 42))
            i2v_strength = float(params.get("i2v_strength", 1.0))
            skip_stage2 = bool(params.get("skip_stage2", False))

            gen_fps = FPS // 2 if use_rife else FPS
            total_gen_frames = total_seconds * gen_fps
            effective_per_chunk = chunk_frames - overlap
            total_chunks = max(1, 1 + (total_gen_frames - chunk_frames + effective_per_chunk - 1) // effective_per_chunk)

            self._progress.update({"chunk": 0, "total_chunks": total_chunks,
                                   "phase": "init", "step": 0, "total_steps": 0})

            if use_two_mac:
                self._log("Installing two-Mac split hooks...")
                if not _install_split_hooks():
                    self._log("WARNING: Two-Mac hooks failed, running single-Mac")

            self._ensure_pipeline()
            pipe = self._pipe

            self._log("Encoding prompt...")
            pipe._load_text_encoder()
            video_embeds, audio_embeds = pipe._encode_text(prompt)
            mx.eval(video_embeds, audio_embeds)
            if pipe.low_memory:
                pipe.prompt_encoder.free()
                from ltx_pipelines_mlx._base import aggressive_cleanup
                aggressive_cleanup()

            pipe.load()
            pipe._fuse_loras()

            from ltx_core_mlx.components.patchifiers import compute_video_latent_shape
            from ltx_core_mlx.utils.positions import compute_video_positions
            from ltx_pipelines_mlx.utils.helpers import create_noised_state
            from ltx_pipelines_mlx.utils.samplers import denoise_loop
            from ltx_core_mlx.model.transformer.model import X0Model
            from ltx_pipelines_mlx.ic_lora import DISTILLED_SIGMAS, STAGE_2_SIGMAS
            from ltx_core_mlx.conditioning.types.audio_cond import compute_audio_token_count, compute_audio_positions

            work_dir = OUT_DIR / f"helios_{int(time.time())}"
            work_dir.mkdir(parents=True, exist_ok=True)
            chunk_paths = []

            prev_last_frame_path = None

            for ci in range(total_chunks):
                if self._cancel:
                    self._log("Cancelled")
                    break

                self._progress.update({"chunk": ci + 1, "phase": f"chunk {ci+1}/{total_chunks}"})
                chunk_seed = seed + ci * 10

                # I2V conditioning: use last frame of previous chunk
                images = None
                if prev_last_frame_path and i2v_strength > 0:
                    images = [(prev_last_frame_path, 0, i2v_strength)]
                    self._log(f"Chunk {ci+1}: I2V from previous chunk (strength={i2v_strength})")
                else:
                    self._log(f"Chunk {ci+1}: T2V (first chunk)")

                # Build conditionings
                half_h, half_w = height // 2, width // 2
                F, H_half, W_half = compute_video_latent_shape(chunk_frames, half_h, half_w)
                video_shape = (1, F * H_half * W_half, 128)
                audio_T = compute_audio_token_count(chunk_frames, frame_rate=FPS)
                audio_shape = (1, audio_T, 128)

                video_positions_1 = compute_video_positions(F, H_half, W_half, frame_rate=FPS)
                audio_positions = compute_audio_positions(audio_T)

                stage_1_conds = pipe._create_conditionings(
                    images=images,
                    video_conditioning=[],
                    height=half_h, width=half_w,
                    num_frames=chunk_frames, frame_rate=FPS,
                    conditioning_attention_strength=1.0,
                    conditioning_attention_mask=None,
                )

                video_state = create_noised_state(
                    base_shape=video_shape,
                    conditionings=stage_1_conds,
                    spatial_dims=(F, H_half, W_half),
                    positions=video_positions_1,
                    seed=chunk_seed, sigma=1.0,
                )
                audio_state = create_noised_state(
                    base_shape=audio_shape,
                    conditionings=[],
                    spatial_dims=(F, H_half, W_half),
                    positions=audio_positions,
                    seed=chunk_seed + 1, sigma=1.0,
                )

                # Stage 1: denoise at half-res
                x0_model = X0Model(pipe.dit)
                self._log(f"Chunk {ci+1}: Stage 1 denoising ({len(DISTILLED_SIGMAS)-1} steps)...")
                self._progress["total_steps"] = len(DISTILLED_SIGMAS) - 1
                t0 = time.time()

                from ltx_pipelines_mlx._base import aggressive_cleanup
                if pipe.low_memory:
                    mx.eval(video_state.latent, audio_state.latent)
                    aggressive_cleanup()

                output_1 = denoise_loop(
                    model=x0_model,
                    video_state=video_state,
                    audio_state=audio_state,
                    video_text_embeds=video_embeds,
                    audio_text_embeds=audio_embeds,
                    sigmas=DISTILLED_SIGMAS,
                )
                if pipe.low_memory:
                    aggressive_cleanup()

                gen_tokens = output_1.video_latent[:, :F * H_half * W_half, :]
                video_half = pipe.video_patchifier.unpatchify(gen_tokens, (F, H_half, W_half))
                s1_time = time.time() - t0
                self._log(f"Chunk {ci+1}: Stage 1 done in {s1_time:.1f}s")

                if skip_stage2:
                    video_latent = video_half
                    audio_latent = pipe.audio_patchifier.unpatchify(output_1.audio_latent)
                else:
                    # Stage 2: upscale + refine
                    self._log(f"Chunk {ci+1}: Stage 2 upscale + refine...")
                    t1 = time.time()

                    video_mlx = video_half.transpose(0, 2, 3, 4, 1)
                    video_denorm = pipe.vae_encoder.denormalize_latent(video_mlx)
                    video_denorm = video_denorm.transpose(0, 4, 1, 2, 3)
                    video_upscaled = pipe.upsampler(video_denorm)
                    video_up_mlx = video_upscaled.transpose(0, 2, 3, 4, 1)
                    video_up_mlx = pipe.vae_encoder.normalize_latent(video_up_mlx)
                    video_upscaled = video_up_mlx.transpose(0, 4, 1, 2, 3)
                    mx.eval(video_upscaled)

                    H_full = H_half * 2
                    W_full = W_half * 2

                    conditionings_2 = []
                    if images:
                        from ltx_pipelines_mlx.utils._orchestration import combined_image_conditionings
                        from ltx_pipelines_mlx.utils.args import ImageConditioningInput
                        enc_h_full = H_full * 32
                        enc_w_full = W_full * 32
                        normalized = [ImageConditioningInput(*img) if not isinstance(img, ImageConditioningInput) else img for img in images]
                        F_full_lat, H_full_lat, W_full_lat = compute_video_latent_shape(chunk_frames, enc_h_full, enc_w_full)
                        conditionings_2.extend(
                            combined_image_conditionings(
                                normalized, enc_h=enc_h_full, enc_w=enc_w_full,
                                spatial_dims=(F_full_lat, H_full_lat, W_full_lat),
                                video_encoder=pipe.vae_encoder,
                                frame_rate=FPS, model_dir=pipe.model_dir,
                            )
                        )

                    pipe._reload_clean_transformer()
                    video_tokens_up, _ = pipe.video_patchifier.patchify(video_upscaled)
                    video_positions_2 = compute_video_positions(F, H_full, W_full, frame_rate=FPS)

                    start_sigma = STAGE_2_SIGMAS[0]
                    video_state_2 = create_noised_state(
                        base_shape=video_tokens_up.shape,
                        conditionings=conditionings_2,
                        spatial_dims=(F, H_full, W_full),
                        positions=video_positions_2,
                        seed=chunk_seed + 2, sigma=start_sigma,
                        initial_latent=video_tokens_up,
                        legacy_scalar_blend=True,
                    )
                    audio_tokens_1 = output_1.audio_latent
                    audio_state_2 = create_noised_state(
                        base_shape=audio_tokens_1.shape,
                        conditionings=[],
                        spatial_dims=(F, H_full, W_full),
                        positions=audio_positions,
                        seed=chunk_seed + 2, sigma=start_sigma,
                        initial_latent=audio_tokens_1,
                    )

                    if pipe.low_memory:
                        mx.eval(video_state_2.latent, audio_state_2.latent)
                        aggressive_cleanup()

                    output_2 = denoise_loop(
                        model=x0_model,
                        video_state=video_state_2,
                        audio_state=audio_state_2,
                        video_text_embeds=video_embeds,
                        audio_text_embeds=audio_embeds,
                        sigmas=STAGE_2_SIGMAS,
                    )

                    video_latent = pipe.video_patchifier.unpatchify(output_2.video_latent, (F, H_full, W_full))
                    audio_latent = pipe.audio_patchifier.unpatchify(output_2.audio_latent)

                    # Re-fuse LoRAs for next chunk's stage 1
                    pipe._fuse_loras()
                    s2_time = time.time() - t1
                    self._log(f"Chunk {ci+1}: Stage 2 done in {s2_time:.1f}s")

                # Decode video
                self._log(f"Chunk {ci+1}: Decoding video...")
                chunk_path = str(work_dir / f"chunk_{ci:03d}.mp4")
                pipe._load_decoders()
                pipe._decode_and_save_video(
                    video_latent=video_latent,
                    audio_latent=audio_latent,
                    output_path=chunk_path,
                    frame_rate=FPS,
                    num_frames=chunk_frames,
                )
                chunk_paths.append(chunk_path)
                self._log(f"Chunk {ci+1}: Saved {chunk_path}")

                # Extract last frame for next chunk I2V
                prev_last_frame_path = str(work_dir / f"lastframe_{ci:03d}.png")
                subprocess.run([
                    "ffmpeg", "-y", "-i", chunk_path,
                    "-vf", f"select=eq(n\\,{chunk_frames - 2})",
                    "-frames:v", "1",
                    prev_last_frame_path,
                ], capture_output=True)

            if self._cancel:
                self._progress["phase"] = "cancelled"
                self._running = False
                return

            # Stitch chunks with overlap blending
            self._log("Stitching chunks with overlap blending...")
            final_path = str(work_dir / "final_raw.mp4")

            if len(chunk_paths) == 1:
                shutil.copy2(chunk_paths[0], final_path)
            else:
                self._stitch_chunks(chunk_paths, overlap, final_path)

            # RIFE 2x interpolation
            if use_rife:
                self._log("RIFE 2x frame interpolation...")
                rife_out = str(work_dir / "final_rife.mp4")
                subprocess.run([
                    sys.executable, str(_RIFE_ROOT / "cli_video.py"),
                    "--video", final_path,
                    "--exp", "1",
                    "--out", rife_out,
                ], capture_output=True)
                if os.path.exists(rife_out):
                    final_path = rife_out

            # Copy to output
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            out_name = f"helios_{timestamp}_{total_seconds}s_{height}x{width}.mp4"
            out_path = str(OUT_DIR / out_name)
            shutil.copy2(final_path, out_path)

            self._log(f"Done! {out_path}")
            self._progress["phase"] = "done"
            self._progress["output"] = out_path

        except Exception as e:
            self._log(f"Error: {e}\n{traceback.format_exc()}")
            self._progress["phase"] = "error"
        finally:
            self._running = False

    def _stitch_chunks(self, chunk_paths, overlap, out_path):
        """Stitch chunks using ffmpeg crossfade for overlap regions."""
        if len(chunk_paths) < 2:
            shutil.copy2(chunk_paths[0], out_path)
            return

        overlap_sec = overlap / FPS
        current = chunk_paths[0]

        for i in range(1, len(chunk_paths)):
            temp_out = out_path if i == len(chunk_paths) - 1 else f"{out_path}.tmp_{i}.mp4"
            subprocess.run([
                "ffmpeg", "-y",
                "-i", current,
                "-i", chunk_paths[i],
                "-filter_complex",
                f"[0:v][1:v]xfade=transition=fade:duration={overlap_sec}:offset="
                f"{self._get_duration(current) - overlap_sec}[v];"
                f"[0:a][1:a]acrossfade=d={overlap_sec}[a]",
                "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                "-c:a", "aac", "-b:a", "192k",
                temp_out,
            ], capture_output=True)

            if i > 1:
                os.remove(current)
            current = temp_out

    def _get_duration(self, video_path):
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", video_path],
            capture_output=True, text=True,
        )
        return float(result.stdout.strip())


HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<title>LTX-Helios</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, system-ui, sans-serif; background: #0d0d1a; color: #e0e0e0; padding: 20px; }
h1 { font-size: 22px; color: #b48cff; margin-bottom: 4px; }
.subtitle { font-size: 12px; color: #888; margin-bottom: 16px; }
.section { background: #1a1a2e; border-radius: 10px; padding: 14px; margin-bottom: 12px; }
.section h2 { font-size: 13px; color: #8cc8ff; margin-bottom: 10px; text-transform: uppercase; letter-spacing: 1px; }
label { display: block; font-size: 12px; color: #aaa; margin-bottom: 3px; margin-top: 8px; }
textarea, input, select { width: 100%; background: #0d0d1a; border: 1px solid #333; border-radius: 6px;
  color: #e0e0e0; padding: 8px; font-size: 13px; }
textarea { height: 60px; resize: vertical; }
.row { display: flex; gap: 10px; }
.row > div { flex: 1; }
.toggle-row { display: flex; align-items: center; gap: 8px; margin-top: 8px; }
.toggle { position: relative; width: 40px; height: 22px; }
.toggle input { opacity: 0; width: 0; height: 0; }
.toggle .slider { position: absolute; cursor: pointer; top: 0; left: 0; right: 0; bottom: 0;
  background: #333; border-radius: 11px; transition: 0.3s; }
.toggle .slider:before { position: absolute; content: ""; height: 16px; width: 16px; left: 3px; bottom: 3px;
  background: #666; border-radius: 50%; transition: 0.3s; }
.toggle input:checked + .slider { background: #6c5ce7; }
.toggle input:checked + .slider:before { transform: translateX(18px); background: #fff; }
.btn { width: 100%; padding: 12px; border: none; border-radius: 8px; font-size: 15px; font-weight: 600;
  cursor: pointer; margin-top: 12px; transition: all 0.2s; }
.btn-generate { background: linear-gradient(135deg, #6c5ce7, #a855f7); color: white; }
.btn-generate:hover { transform: translateY(-1px); box-shadow: 0 4px 15px rgba(108,92,231,0.4); }
.btn-generate:disabled { opacity: 0.5; transform: none; cursor: not-allowed; }
.btn-cancel { background: #c0392b; color: white; display: none; }
.btn-cancel:hover { background: #e74c3c; }
.progress-bar { height: 6px; background: #1a1a2e; border-radius: 3px; margin-top: 10px; overflow: hidden; }
.progress-fill { height: 100%; background: linear-gradient(90deg, #6c5ce7, #a855f7); border-radius: 3px;
  transition: width 0.3s; width: 0%; }
.log { font-family: 'SF Mono', monospace; font-size: 11px; color: #8cc8ff; margin-top: 8px;
  min-height: 20px; white-space: pre-wrap; }
.stats { font-size: 11px; color: #888; margin-top: 4px; }
video { width: 100%; border-radius: 8px; margin-top: 10px; display: none; background: #000; }
.info-box { background: #1a1a30; border: 1px solid #333; border-radius: 6px; padding: 10px;
  font-size: 11px; color: #aaa; margin-top: 8px; line-height: 1.6; }
</style></head><body>
<h1>LTX-Helios</h1>
<p class="subtitle">Autoregressive long video generation — chunk-based, I2V conditioned, RIFE interpolated</p>

<div class="section">
  <h2>Prompt</h2>
  <textarea id="prompt" placeholder="Describe your video...">mila, blonde ponytail, soft facial features, walking through a sunlit garden, wearing a white summer dress, natural movements, cinematic lighting, photorealistic</textarea>
</div>

<div class="section">
  <h2>Settings</h2>
  <div class="row">
    <div><label>Duration (seconds)</label><input id="duration" type="number" value="20" min="5" max="300"></div>
    <div><label>Resolution</label>
      <select id="resolution">
        <option value="256x256">256×256 (fast)</option>
        <option value="480x704" selected>480×704 (HD)</option>
        <option value="544x960">544×960 (Full HD)</option>
      </select>
    </div>
  </div>
  <div class="row">
    <div><label>Chunk frames</label><input id="chunk_frames" type="number" value="121" min="33" max="241"></div>
    <div><label>Overlap frames</label><input id="overlap" type="number" value="16" min="4" max="48"></div>
    <div><label>Seed</label><input id="seed" type="number" value="42"></div>
  </div>
  <div class="row">
    <div><label>I2V strength</label><input id="i2v_strength" type="number" value="1.0" min="0" max="1" step="0.1"></div>
    <div style="padding-top:24px">
      <div class="toggle-row">
        <label class="toggle"><input type="checkbox" id="use_rife" checked><span class="slider"></span></label>
        <span style="font-size:12px">RIFE 2× (generate at 12fps, interpolate to 24)</span>
      </div>
    </div>
  </div>
  <div class="row">
    <div>
      <div class="toggle-row">
        <label class="toggle"><input type="checkbox" id="two_mac"><span class="slider"></span></label>
        <span style="font-size:12px">Two-Mac split</span>
      </div>
    </div>
    <div>
      <div class="toggle-row">
        <label class="toggle"><input type="checkbox" id="skip_stage2"><span class="slider"></span></label>
        <span style="font-size:12px">Skip Stage 2 (fast, half-res)</span>
      </div>
    </div>
  </div>
</div>

<div class="section" id="info-section">
  <h2>Pipeline Info</h2>
  <div class="info-box" id="pipeline-info"></div>
</div>

<button class="btn btn-generate" id="btn-gen" onclick="startGenerate()">Generate Long Video</button>
<button class="btn btn-cancel" id="btn-cancel" onclick="cancelGenerate()">Cancel</button>

<div class="section" id="progress-section" style="display:none">
  <h2>Progress</h2>
  <div class="progress-bar"><div class="progress-fill" id="progress-fill"></div></div>
  <div class="stats" id="stats"></div>
  <div class="log" id="log"></div>
</div>

<video id="video-preview" controls></video>

<script>
function updateInfo() {
  const dur = parseInt(document.getElementById('duration').value) || 10;
  const chunk = parseInt(document.getElementById('chunk_frames').value) || 121;
  const overlap = parseInt(document.getElementById('overlap').value) || 16;
  const rife = document.getElementById('use_rife').checked;
  const res = document.getElementById('resolution').value.split('x');

  const genFps = rife ? 12 : 24;
  const totalGenFrames = dur * genFps;
  const effective = chunk - overlap;
  const nChunks = Math.max(1, Math.ceil((totalGenFrames - chunk) / effective) + 1);
  const totalFrames = rife ? totalGenFrames * 2 : totalGenFrames;

  let info = `<b>${nChunks} chunk${nChunks>1?'s':''}</b> × ${chunk}f`;
  info += ` | overlap: ${overlap}f crossfade`;
  info += `<br>Generation: ${totalGenFrames}f at ${genFps} fps`;
  if (rife) info += ` → RIFE 2× → ${totalFrames}f at 24 fps`;
  info += `<br>Output: ~${dur}s at ${res[1]}×${res[0]}`;
  info += `<br>Each chunk: Stage 1 (${res[1]/2}×${res[0]/2}, 8 steps) → Stage 2 (${res[1]}×${res[0]}, 3 steps)`;
  if (nChunks > 1) info += `<br>Chunks 2+: conditioned on last frame of previous chunk (I2V)`;

  document.getElementById('pipeline-info').innerHTML = info;
}

['duration','chunk_frames','overlap','resolution','use_rife','skip_stage2'].forEach(id => {
  const el = document.getElementById(id);
  el.addEventListener('change', updateInfo);
  el.addEventListener('input', updateInfo);
});

let pollId = null;

function startGenerate() {
  const res = document.getElementById('resolution').value.split('x');
  const params = {
    prompt: document.getElementById('prompt').value,
    duration: document.getElementById('duration').value,
    height: parseInt(res[0]),
    width: parseInt(res[1]),
    chunk_frames: document.getElementById('chunk_frames').value,
    overlap: document.getElementById('overlap').value,
    seed: document.getElementById('seed').value,
    i2v_strength: document.getElementById('i2v_strength').value,
    use_rife: document.getElementById('use_rife').checked,
    two_mac: document.getElementById('two_mac').checked,
    skip_stage2: document.getElementById('skip_stage2').checked,
  };

  document.getElementById('btn-gen').disabled = true;
  document.getElementById('btn-cancel').style.display = 'block';
  document.getElementById('progress-section').style.display = 'block';
  document.getElementById('video-preview').style.display = 'none';

  pywebview.api.generate(params);
  pollId = setInterval(pollProgress, 500);
}

function cancelGenerate() {
  pywebview.api.cancel();
}

function pollProgress() {
  pywebview.api.get_progress().then(p => {
    const pct = p.total_chunks > 0 ? (((p.chunk - 1) / p.total_chunks) * 100) : 0;
    document.getElementById('progress-fill').style.width = pct + '%';
    document.getElementById('stats').textContent = `Chunk ${p.chunk}/${p.total_chunks} | ${p.phase}`;
    document.getElementById('log').textContent = p.log;

    if (p.phase === 'done' || p.phase === 'error' || p.phase === 'cancelled') {
      clearInterval(pollId);
      document.getElementById('btn-gen').disabled = false;
      document.getElementById('btn-cancel').style.display = 'none';
      document.getElementById('progress-fill').style.width = '100%';

      if (p.phase === 'done' && p.output) {
        const v = document.getElementById('video-preview');
        v.src = 'file://' + p.output;
        v.style.display = 'block';
      }
    }
  });
}

window.addEventListener('pywebviewready', updateInfo);
updateInfo();
</script>
</body></html>"""


if __name__ == "__main__":
    api = Api()
    _icon_path = str(_LTX_ROOT / "ltx_batch_icon.png")
    window = webview.create_window(
        "LTX-Helios — Long Video",
        html=HTML,
        js_api=api,
        width=720,
        height=900,
    )
    webview.start(icon=_icon_path, debug=False)
