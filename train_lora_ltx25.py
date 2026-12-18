"""Video-only LoRA training for LTX-2.5 (distilled, bf16) on a 32 GB Mac: one transformer block in memory.

Each step runs the 48 blocks forward one at a time, keeping only their hidden states, then walks them
backward with one VJP per block. Only the LoRA factors are trained.

  prep  --data DIR --cache cache.safetensors           DIR holds img.png + img.txt pairs
  train --cache cache.safetensors --out lora.safetensors [--steps N] [--rank 32] [--lr 1e-4]
  check --cache cache.safetensors                      verify the manual forward/backward, then exit
"""
import argparse, math, os, random, sys, time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_unflatten

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages/ltx-core-mlx/src")); sys.path.insert(0, str(ROOT / "packages/ltx-pipelines-mlx/src"))
MODEL_DIR = sorted((Path.home() / ".cache/huggingface/hub/models--dgrauet--ltx-2.5-mlx/snapshots").glob("*"))[-1]
TARGETS = [f"attn{i}.{n}" for i in (1, 2) for n in ("to_q", "to_k", "to_v", "to_out")] + ["ff.proj_in", "ff.proj_out"]
SAVE_NAMES = {"to_out": "to_out.0", "ff.proj_in": "ff.net.0.proj", "ff.proj_out": "ff.net.2"}

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["prep", "train", "check"])
ap.add_argument("--data"); ap.add_argument("--cache", required=True); ap.add_argument("--out")
ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--save-every", type=int, default=100)
ap.add_argument("--resume", help="a saved checkpoint *_NNNNN.safetensors: continue from its step (Adam state restarts)")


def prep(a):
    import numpy as np
    from PIL import Image
    from ltx25_common import pre_encode
    from ltx_pipelines_mlx.ic_lora import ICLoraPipeline

    class _P(ICLoraPipeline):
        _emb = {}
        def _load_text_encoder(self): pass
        def _encode_text(self, p, **kw): return self._emb[p]

    images = sorted(p for p in Path(a.data).expanduser().glob("*.png"))
    captions = [p.with_suffix(".txt").read_text().strip() for p in images]
    pipe = _P(model_dir=str(MODEL_DIR), lora_paths=[], low_memory=True, low_ram_streaming=True)
    pre_encode(pipe, sorted(set(captions)))
    pipe._load_vae_encoder()
    out = {}
    for i, (path, cap) in enumerate(zip(images, captions)):
        img = Image.open(path).convert("RGB")
        w, h = (img.width // 32) * 32, (img.height // 32) * 32
        x = mx.array(np.asarray(img.crop((0, 0, w, h)), dtype=np.float32) / 127.5 - 1.0)
        lat = pipe.vae_encoder.encode(x.transpose(2, 0, 1)[None, :, None].astype(mx.bfloat16))
        out[f"{i}.latent"] = lat
        out[f"{i}.text"] = pipe._emb[cap][0].astype(mx.bfloat16)
        mx.eval(out[f"{i}.latent"], out[f"{i}.text"])
        print(f"[prep] {path.name} latent {lat.shape}", flush=True)
    mx.save_safetensors(a.cache, out)


class Trainer:
    def __init__(self, a):
        from ltx_core_mlx.model.transformer import model as model_mod
        from ltx_core_mlx.utils.positions import compute_video_positions
        from ltx_pipelines_mlx.utils._orchestration import load_transformer

        model_mod._ADALN_DEDUPE = model_mod._ADALN_LAZY = False
        mx.set_cache_limit(1 << 30)
        wrapper = load_transformer(MODEL_DIR / "transformer-distilled.safetensors", low_ram_streaming=True)
        self.model = wrapper.inner
        self.streamer = object.__getattribute__(wrapper, "_streamer")
        self.block = object.__getattribute__(wrapper, "_shared_block")
        self.n = self.model.config.num_layers
        self.block.set_compute_dtype(mx.bfloat16)  # as in generation (LTX2_COMPUTE_DTYPE)
        self.prev = None
        self.positions = compute_video_positions
        data = mx.load(a.cache)
        self.data = [(data[f"{i}.latent"], data[f"{i}.text"]) for i in range(len(data) // 2)]

        self.bind(0)
        mods = dict(self.block.named_modules())
        self.params = {}
        mx.random.seed(a.seed)
        for i in range(self.n):
            for t in TARGETS:
                out_dim, in_dim = mods[t].weight.shape
                self.params[f"{i}|{t}|A"] = mx.random.normal((a.rank, in_dim)) / a.rank
                self.params[f"{i}|{t}|B"] = mx.zeros((out_dim, a.rank))
        mx.eval(self.params)

    def bind(self, i):
        self.streamer.bind(self.block, i, evict_previous=self.prev)
        self.prev = i

    def block_fn(self, i, kw):
        """Bind block i; return f(hidden, A0, B0, ...) running it with base + B@A on every target."""
        self.bind(i)
        mods = dict(self.block.named_modules())
        base = [mods[t].weight for t in TARGETS]

        def f(h, *factors):
            new = []
            for k, t in enumerate(TARGETS):
                delta = factors[2 * k + 1] @ factors[2 * k]
                new.append((f"{t}.weight", base[k] + delta.astype(base[k].dtype)))
            self.block.update(tree_unflatten(new))
            out, _ = self.block(video_hidden=h, audio_hidden=None, **kw)
            return out

        return f

    def factors(self, i):
        return [self.params[f"{i}|{t}|{x}"] for t in TARGETS for x in "AB"]

    def step(self, latent, text, sigma, noise, backward=True):
        _, c, _, lh, lw = latent.shape
        clean = latent.reshape(1, c, -1).transpose(0, 2, 1).astype(mx.float32)
        noisy = ((1 - sigma) * clean + sigma * noise).astype(mx.bfloat16)
        call = dict(video_latent=noisy, audio_latent=None, timestep=mx.array([sigma]),
                    video_text_embeds=text, video_positions=self.positions(1, lh, lw))
        target = noise - clean
        seen = {}

        def capture(i):
            def run(**kw):
                if i == 0:
                    seen.update(kw)
                return kw["video_hidden"], kw["audio_hidden"]
            return run

        self.model(block_provider=capture, **call)
        hidden = seen.pop("video_hidden")
        seen.pop("audio_hidden"); seen.pop("block_idx")
        mx.eval(hidden)

        states = []
        for i in range(self.n):
            states.append(hidden)
            hidden = self.block_fn(i, seen)(hidden, *self.factors(i))
            mx.eval(hidden)
            mx.clear_cache()

        def head(h):
            pred, _ = self.model(block_stack_override=lambda v, _a: (h, None), **call)
            return mx.mean((pred.astype(mx.float32) - target) ** 2)

        loss, cot = mx.value_and_grad(head)(hidden)
        mx.eval(loss, cot)
        if not backward:
            return loss.item(), hidden, seen, call

        grads = {}
        for i in reversed(range(self.n)):
            f = self.block_fn(i, seen)
            _, vjps = mx.vjp(f, [states[i], *self.factors(i)], [cot])
            cot = vjps[0]
            keys = [f"{i}|{t}|{x}" for t in TARGETS for x in "AB"]
            grads.update({k: g.astype(mx.float32) for k, g in zip(keys, vjps[1:])})
            mx.eval(cot, *[grads[k] for k in keys])
            states[i] = None
            mx.clear_cache()
        return loss.item(), grads

    def save(self, path):
        out = {}
        for key, value in self.params.items():
            i, t, x = key.split("|")
            name = SAVE_NAMES.get(t) or t.replace("to_out", "to_out.0")
            out[f"diffusion_model.transformer_blocks.{i}.{name}.lora_{x}.weight"] = value.astype(mx.bfloat16)
        mx.save_safetensors(path, out)


def sample(rng, latent):
    sigma = 1 / (1 + math.exp(-(rng.gauss(0, 1) + 1.0)))  # shifted logit-normal
    noise = mx.random.normal((1, latent.shape[3] * latent.shape[4], latent.shape[1]))
    return sigma, noise


def check(a):
    tr = Trainer(a)
    latent, text = tr.data[0]
    noise = mx.random.normal((1, latent.shape[3] * latent.shape[4], latent.shape[1]))
    t = time.time()
    loss, hidden, seen, call = tr.step(latent, text, 0.7, noise, backward=False)
    print(f"[check] forward {time.time() - t:.0f}s loss {loss:.4f}", flush=True)
    # the same input through the plain blocks (no LoRA code) must give the same hidden state
    ref = None

    def plain(i):
        def run(**kw):
            nonlocal ref
            tr.bind(i)
            ref, _ = tr.block(**kw)
            return ref, None
        return run

    tr.model(block_provider=plain, **call)
    print(f"[check] zero-LoRA hidden max diff {mx.abs(ref - hidden).max().item():.5f} "
          f"(scale {mx.abs(ref).mean().item():.3f})", flush=True)
    opt = optim.Adam(learning_rate=a.lr)
    for s in range(6):
        t = time.time()
        loss, grads = tr.step(latent, text, 0.7, noise)
        norm = math.sqrt(sum(mx.sum(g * g).item() for g in grads.values()))
        tr.params = opt.apply_gradients(grads, tr.params)
        mx.eval(tr.params, opt.state)
        print(f"[check] step {s} loss {loss:.4f} grad norm {norm:.3e} {time.time() - t:.0f}s "
              f"peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)


def train(a):
    tr = Trainer(a)
    rng = random.Random(a.seed)
    opt = optim.Adam(learning_rate=a.lr)
    order = []
    recent = []
    start = 0
    if a.resume:
        saved = mx.load(a.resume)
        for key in tr.params:
            i, t, x = key.split("|")
            name = SAVE_NAMES.get(t) or t.replace("to_out", "to_out.0")
            tr.params[key] = saved[f"diffusion_model.transformer_blocks.{i}.{name}.lora_{x}.weight"].astype(mx.float32)
        mx.eval(tr.params)
        start = int(Path(a.resume).stem.rsplit("_", 1)[1])
    for step in range(start + 1, a.steps + 1):
        if not order:
            order = list(range(len(tr.data)))
            rng.shuffle(order)
        latent, text = tr.data[order.pop()]
        sigma, noise = sample(rng, latent)
        t = time.time()
        loss, grads = tr.step(latent, text, sigma, noise)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        tr.params = opt.apply_gradients(grads, tr.params)
        mx.eval(tr.params, opt.state)
        recent = (recent + [loss])[-50:]
        print(f"[train] {step}/{a.steps} loss {loss:.4f} mean50 {sum(recent) / len(recent):.4f} "
              f"sigma {sigma:.2f} {time.time() - t:.0f}s", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            tr.save(a.out.replace(".safetensors", f"_{step:05d}.safetensors"))


if __name__ == "__main__":
    a = ap.parse_args()
    {"prep": prep, "train": train, "check": check}[a.mode](a)
