"""LTX-2.5 (distilled, bf16, single Mac) identity test with IC-LoRA Ingredients: one new shot, single stage,
conditioned on a static reference-sheet video (same size and frame count as the output)."""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("LTX2_COMPUTE_DTYPE", "bfloat16")
import mlx.core as mx
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
HUB = Path.home() / ".cache/huggingface/hub"
MODEL_DIR = sorted((HUB / "models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
LORA = sorted(HUB.glob("models--Lightricks--LTX-2.5-22b-IC-LoRA-Ingredients/snapshots/*/*.safetensors"))[-1]
ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", required=True); ap.add_argument("--sheet", required=True, help="static sheet video")
ap.add_argument("--out", required=True); ap.add_argument("--height", type=int, default=768); ap.add_argument("--width", type=int, default=448)
ap.add_argument("--frames", type=int, default=121); ap.add_argument("--fps", type=float, default=24.0); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--sampler", default="euler_ancestral_cfg_pp", choices=["euler", "euler_ancestral_cfg_pp"],
                help="official IC-LoRA workflow: ancestral CFG++ at scale 1 with an empty negative prompt (two forwards per step)")
ap.add_argument("--strength", type=float, default=1.0, help="IC-LoRA strength (0 = control run without the LoRA)")
ap.add_argument("--exact-ref", action="store_true", help="encode every reference frame (more memory: short clips only)")
ap.add_argument("--negative", default="", help="negative prompt (cfg_pp sampler only)")
ap.add_argument("--lora", action="append", default=[], help="extra LoRA at strength 1 (e.g. motion), repeatable")
a = ap.parse_args()
from ltx_pipelines_mlx.ic_lora import ICLoraPipeline
from ltx25_common import pre_encode


class _P(ICLoraPipeline):
    _emb = {}
    def _load_text_encoder(self): pass
    def _encode_text(self, p, **kw): return self._emb[p]
    def load(self):
        super().load()
        self.dit.set_compute_dtype(mx.bfloat16)
        enc = self.vae_encoder
        full_encode = type(enc).encode

        def static_encode(video):  # the sheet never moves: encode 17 frames, repeat the last latent
            if video.shape[2] <= 17:
                return full_encode(enc, video)
            lat = full_encode(enc, video[:, :, :17])
            mx.eval(lat)
            extra = (video.shape[2] - 1) // 8 + 1 - lat.shape[2]
            return mx.concatenate([lat, mx.repeat(lat[:, :, -1:], extra, axis=2)], axis=2)

        if not a.exact_ref:
            enc.encode = static_encode


prompt = Path(a.prompt_file).expanduser().read_text().strip()
pipe = _P(model_dir=str(MODEL_DIR), lora_paths=[(str(LORA), a.strength)] + [(os.path.expanduser(p), 1.0) for p in a.lora], low_memory=True, low_ram_streaming=True)
cfg_pp = a.sampler != "euler"
pre_encode(pipe, [prompt, a.negative] if cfg_pp else [prompt])
pipe.generate_and_save(prompt, os.path.expanduser(a.out), [(os.path.expanduser(a.sheet), 1.0)], height=a.height,
                       width=a.width, num_frames=a.frames, frame_rate=a.fps, seed=a.seed, single_stage=True,
                       sampler=a.sampler, negative_prompt=a.negative if cfg_pp else None)
print(f"[id] Done - {a.out}", flush=True)
