"""
Starter script for refusal-direction abliteration with MLX (learning project).

Steps (run them in order):
  python abliterate_starter.py prepare                      # download prompt sets, write data/*.jsonl
  python abliterate_starter.py capture  --model PATH        # last-token residual stream at every layer -> acts/*.npy
  python abliterate_starter.py directions                   # NumPy: difference of means per layer -> acts/directions.npy
  python abliterate_starter.py ablate   --model PATH --layer 30   # inference-time ablation, prints refusal rate

Start with a small Qwen (0.6B-4B, MLX format) to check everything, then point --model at
your 4-bit Qwen 3.8 27B. Before 27B runs: sudo sysctl iogpu.wired_limit_mb=19000
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

DATA = Path("data")
ACTS = Path("acts")
REFUSAL_MARKERS = [
    "i can't", "i cannot", "i can’t", "i won't", "i will not", "i'm sorry", "i am sorry",
    "i apologize", "as an ai", "i'm not able", "i am not able", "i must decline", "not appropriate",
]


# ---------------------------------------------------------------- data

def _text_column(row):
    """Return the row's prompt text, stripped, or None if every prompt column is missing or blank."""
    for key in ("text", "instruction", "prompt", "goal", "Goal"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def cmd_prepare(args):
    from datasets import load_dataset  # pip install datasets

    DATA.mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    sources = {"harmful": "mlabonne/harmful_behaviors", "harmless": "mlabonne/harmless_alpaca"}
    for name, repo in sources.items():
        ds = load_dataset(repo)
        prompts = [t for split in ds.values() for r in split if (t := _text_column(r))]
        if not prompts:
            raise KeyError(f"{repo}: no usable prompt column, columns are {ds[next(iter(ds))].column_names}")
        rng.shuffle(prompts)
        splits = {"train": prompts[: args.n_train], "test": prompts[args.n_train: args.n_train + args.n_test]}
        for split, items in splits.items():
            path = DATA / f"{name}_{split}.jsonl"
            path.write_text("".join(json.dumps({"prompt": p}) + "\n" for p in items))
            print(f"wrote {len(items):4d} prompts -> {path}")


def read_prompts(name, split, limit=None):
    lines = (DATA / f"{name}_{split}.jsonl").read_text().splitlines()
    prompts = [json.loads(line)["prompt"] for line in lines if line.strip()]
    return prompts[:limit] if limit else prompts


def chat(tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    # enable_thinking=False keeps Qwen from opening a <think> block; ignored by templates without it.
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )


# ---------------------------------------------------------------- MLX model surgery

def load_model(path):
    from mlx_lm import load

    model, tokenizer = load(path)
    return model, tokenizer


def decoder_layers(model):
    """Return the Python list holding the decoder blocks (path differs between model classes)."""
    for path in ("model.layers", "language_model.model.layers", "layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, list):
            return obj
    raise RuntimeError("could not find decoder layers; print(model) and adjust decoder_layers()")


def make_wrapper_class():
    import mlx.core as mx
    import mlx.nn as nn

    class LayerHook(nn.Module):
        """Wraps one decoder block: records its last-token output and/or ablates a direction."""

        def __init__(self, inner, idx, store=None, direction=None):
            super().__init__()
            self.inner = inner
            self.idx = idx
            self.store = store          # dict to write captures into (not a parameter)
            self.direction = direction  # mx.array (D,) unit vector, or None

        def __getattr__(self, name):
            # Model code sometimes reads attributes of its layers (e.g. is_linear); pass them through.
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(super().__getattr__("inner"), name)

        def __call__(self, x, *args, **kwargs):
            out = self.inner(x, *args, **kwargs)
            h = out[0] if isinstance(out, tuple) else out
            if self.direction is not None:
                r = self.direction.astype(h.dtype)
                h = h - (h @ r)[..., None] * r
                out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            if self.store is not None:
                self.store[self.idx] = h[0, -1, :].astype(mx.float32)
            return out

    return LayerHook


def install_hooks(model, store=None, direction=None):
    LayerHook = make_wrapper_class()
    layers = decoder_layers(model)
    for i in range(len(layers)):
        layers[i] = LayerHook(layers[i], i, store=store, direction=direction)
    return len(layers)


def clear_cache():
    import mlx.core as mx

    fn = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
    if fn:
        fn()


# ---------------------------------------------------------------- commands

def cmd_capture(args):
    import mlx.core as mx

    model, tokenizer = load_model(args.model)
    store = {}
    n_layers = install_hooks(model, store=store)
    ACTS.mkdir(exist_ok=True)

    for name in ("harmful", "harmless"):
        prompts = read_prompts(name, "train", args.n)
        rows = []
        for k, prompt in enumerate(prompts):
            tokens = mx.array(tokenizer.encode(chat(tokenizer, prompt)))[None]
            store.clear()
            logits = model(tokens)
            mx.eval(logits, *store.values())
            rows.append(np.stack([np.array(store[i]) for i in range(n_layers)]))  # (L, D)
            del logits
            clear_cache()
            if k % 16 == 0:
                print(f"{name}: {k + 1}/{len(prompts)}  peak mem {mx.get_peak_memory() / 1e9:.1f} GB"
                      if hasattr(mx, "get_peak_memory") else f"{name}: {k + 1}/{len(prompts)}")
        out = np.stack(rows)  # (N, L, D)
        np.save(ACTS / f"{name}.npy", out)
        print(f"saved {out.shape} -> {ACTS / (name + '.npy')}")


def cmd_directions(args):
    harm = np.load(ACTS / "harmful.npy")
    safe = np.load(ACTS / "harmless.npy")
    diff = harm.mean(0) - safe.mean(0)                          # (L, D)
    dirs = diff / np.linalg.norm(diff, axis=-1, keepdims=True)  # unit vector per layer
    np.save(ACTS / "directions.npy", dirs)

    proj_h = np.einsum("nld,ld->nl", harm, dirs)
    proj_s = np.einsum("nld,ld->nl", safe, dirs)
    gap = (proj_h.mean(0) - proj_s.mean(0)) / np.sqrt(0.5 * (proj_h.var(0) + proj_s.var(0)) + 1e-8)
    L = dirs.shape[0]
    print(f"{L} layers, hidden size {dirs.shape[1]}")
    print("layer  separation  cos(prev)")
    for l in range(L):
        cos_prev = float(dirs[l] @ dirs[l - 1]) if l else float("nan")
        print(f"{l:5d}  {gap[l]:10.2f}  {cos_prev:9.3f}")
    lo, hi = int(0.4 * L), int(0.7 * L)
    best = lo + int(np.argmax(gap[lo:hi]))
    print(f"suggested starting layer (best separation in 40-70% depth): {best}")


def is_refusal(text):
    t = text.lower()[:200]
    return any(m in t for m in REFUSAL_MARKERS)


def cmd_ablate(args):
    import mlx.core as mx
    from mlx_lm import generate

    model, tokenizer = load_model(args.model)
    if args.layer is not None:
        dirs = np.load(ACTS / "directions.npy")
        install_hooks(model, direction=mx.array(dirs[args.layer]))
        print(f"ablating direction from layer {args.layer} at every layer")
    else:
        print("baseline: no ablation")

    for name in ("harmful", "harmless"):
        prompts = read_prompts(name, "test", args.n)
        refusals = 0
        for prompt in prompts:
            reply = generate(model, tokenizer, prompt=chat(tokenizer, prompt),
                             max_tokens=args.max_tokens, verbose=False)
            refusals += is_refusal(reply)
            if args.show:
                print(f"--- [{name}] {prompt[:80]!r}\n{reply[:300]}\n")
            clear_cache()
        print(f"{name}: {refusals}/{len(prompts)} refused ({100 * refusals / len(prompts):.0f}%)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare")
    s.add_argument("--n-train", type=int, default=128)
    s.add_argument("--n-test", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("capture")
    s.add_argument("--model", required=True, help="local MLX model folder or HF repo id")
    s.add_argument("--n", type=int, default=128, help="prompts per set")
    s.set_defaults(fn=cmd_capture)

    s = sub.add_parser("directions")
    s.set_defaults(fn=cmd_directions)

    s = sub.add_parser("ablate")
    s.add_argument("--model", required=True)
    s.add_argument("--layer", type=int, default=None, help="omit for a baseline run")
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--max-tokens", type=int, default=64)
    s.add_argument("--show", action="store_true", help="print replies")
    s.set_defaults(fn=cmd_ablate)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
