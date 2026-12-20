"""Repaint chunks FIRST..LAST of a long video one window at a time, straight on the saved chunk latents.
Each window = ctx latent frames kept frozen (end of the previous, already good chunk) + the chunk to repaint
(+ ctx frozen frames of the first untouched chunk after the last repainted one, only for the last window)."""
import argparse, os, sys, shutil
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
ap = argparse.ArgumentParser()
ap.add_argument("--src-dir", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--first", type=int, required=True); ap.add_argument("--last", type=int, required=True)
ap.add_argument("--ctx", type=int, default=3)
ap.add_argument("--free-end", action="store_true", help="no frozen frames after the last repainted chunk (it stays free)")
ap.add_argument("--prompt-file", action="append", required=True, help="one per repainted chunk, in order")
ap.add_argument("--lora", action="append", default=[]); ap.add_argument("--lora-strength", type=float, default=1.0); ap.add_argument("--steps", type=int, default=None); ap.add_argument("--height", type=int, default=1280); ap.add_argument("--width", type=int, default=704)
ap.add_argument("--fps", type=float, default=24.0); ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args(); FPS = a.fps
src = Path(a.src_dir).expanduser(); out = Path(a.out_dir).expanduser(); out.mkdir(parents=True, exist_ok=True)
from ltx_core_mlx.utils.positions import compute_audio_token_count
from ltx_pipelines_mlx.retake import RetakePipeline
from ltx_pipelines_mlx.extend_distilled import fit_audio_latent
from ltx25_common import pre_encode
class _P(RetakePipeline):
    _emb = {}
    def _load_text_encoder(self): pass
    def _encode_prompts(self, *prompts): return [self._emb[p] for p in prompts]
pipe = _P(model_dir=str(MODEL_DIR), low_memory=True, low_ram_streaming=True, distilled=True)
pipe._pending_loras = [(os.path.expanduser(p), a.lora_strength) for p in a.lora]
prompts = [Path(p).expanduser().read_text().strip() for p in a.prompt_file]
pre_encode(pipe, prompts)
def load(k, d): return mx.load(str(d / f"chunk_{k:03d}.safetensors"))
prev = load(a.first - 1, out if (out / f"chunk_{a.first-1:03d}.safetensors").exists() else src)
for k in range(a.first, a.last + 1):
    ck = out / f"chunk_{k:03d}.safetensors"
    if ck.exists():
        prev = mx.load(str(ck)); continue
    ctxv = prev["video"][:, :, -a.ctx:]
    ctxa_n = max(1, round(prev["audio"].shape[2] * a.ctx / prev["video"].shape[2])); ctxa = prev["audio"][:, :, -ctxa_n:]
    old = load(k, src); Fk = old["video"].shape[2]; Ak = old["audio"].shape[2]
    vs, as_ = [ctxv, old["video"]], [ctxa, old["audio"]]
    last = k == a.last and not a.free_end
    if last:
        nxt = load(k + 1, src)
        vs.append(nxt["video"][:, :, :a.ctx]); an = max(1, round(nxt["audio"].shape[2] * a.ctx / nxt["video"].shape[2])); as_.append(nxt["audio"][:, :, :an])
    sv = mx.concatenate(vs, axis=2); sa = mx.concatenate([x.astype(as_[0].dtype) for x in as_], axis=2)
    F = sv.shape[2]; nf = 1 + 8 * (F - 1)
    sa = fit_audio_latent(sa, compute_audio_token_count(nf, frame_rate=FPS)); T = sa.shape[2]
    start = a.ctx; end = a.ctx + Fk if last else F
    print(f"[seq] chunk {k}: window {F} latent frames, repaint {start}-{end}", flush=True)
    v, au = pipe.retake(prompt=prompts[min(k - a.first, len(prompts) - 1)], source_video_latent=sv, source_audio_latent=sa,
                        start_frame=start, end_frame=end, height=a.height, width=a.width, num_frames=nf, frame_rate=FPS,
                        seed=a.seed + k, regenerate_audio=True, **({'num_steps': a.steps} if a.steps else {}))
    nv = v[:, :, start:a.ctx + Fk]
    a0 = round(T * start / F); a1 = a0 + Ak
    na = au[:, :, a0:a1]
    mx.eval(nv, na)
    tmp = out / f"chunk_{k:03d}.part.safetensors"
    mx.save_safetensors(str(tmp), {"video": nv, "audio": na, "half_tail": old["half_tail"]}); tmp.rename(ck)
    prev = {"video": nv, "audio": na}
    print(f"[seq] chunk {k} saved", flush=True)
print("[seq] done", flush=True)
