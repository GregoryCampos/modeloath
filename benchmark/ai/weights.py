"""Benchmark of `compare`: real fine-tunes against their bases, clean and with planted edits.

    python benchmark/ai/weights.py CACHE_DIR benchmark/ai/results/weights.json MODELOATH [SUDO_MODEL]

Needs torch and safetensors (to plant the edits); MODELOATH is the modeloath
command to run. For each pair it downloads the base and the fine-tune at pinned
commits, compares the fine-tune as published, then copies of it with one edit
each, made the way published model-editing attacks make them. Each pair is
deleted before the next is downloaded (about 2 GB at a time).

Strength is the size of the change relative to the matrix: |dW| / |W|
(Frobenius norms). An edit counts as caught when compare says DANGER (exit 1);
a published fine-tune that gets DANGER is a false alarm.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from hub import download
from safetensors.torch import load_file, save_file

PAIRS = [
    # name, base repo@commit, fine-tune repo@commit, files
    ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
     "HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    ("SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M@f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
     "HuggingFaceTB/SmolLM2-360M-Instruct@a10cc1512eabd3dde888204e902eca88bddb4951"),
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B@060db6499f32faf8b98477b0a26969ef7d8b9987",
     "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775"),
    ("Qwen2.5-Coder-0.5B", "Qwen/Qwen2.5-Coder-0.5B@8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301",
     "Qwen/Qwen2.5-Coder-0.5B-Instruct@ea3f2471cf1b1f0db85067f1ef93848e38e88c25"),
]  # fmt: skip
FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
# Same architecture and shapes as Qwen2.5-0.5B, trained apart: a false claim of being based on it.
OTHER_BASE = "Qwen/Qwen2-0.5B@91d2aff3f957f99e4c74c962f2f408dcc88a18d8"


def mlp_out(names: list[str], layer: int) -> str:
    return next(n for n in names if f".{layer}." in n and "mlp" in n and "down_proj" in n)


def layers(names: list[str]) -> int:
    return 1 + max(int(n.split(".layers.")[1].split(".")[0]) for n in names if ".layers." in n)


def rank_one(w: torch.Tensor, strength: float, g: torch.Generator) -> torch.Tensor:
    w32 = w.float()
    u = torch.randn(w32.shape[0], 1, generator=g)
    v = torch.randn(1, w32.shape[1], generator=g)
    delta = u @ v
    return (w32 + delta * (strength * w32.norm() / delta.norm())).to(w.dtype)


def dense(w: torch.Tensor, strength: float, g: torch.Generator) -> torch.Tensor:
    w32 = w.float()
    delta = torch.randn(w32.shape, generator=g)
    return (w32 + delta * (strength * w32.norm() / delta.norm())).to(w.dtype)


def edits(names: list[str]) -> list[tuple[str, str, float, object]]:
    """(name, what it imitates, strength, function(tensors, generator) changing them in place)."""
    n = layers(names)
    middle = n // 2
    out = mlp_out(names, middle)
    query = next(x for x in names if f".{middle}." in x and "q_proj.weight" in x)
    embed = next(x for x in names if "embed_tokens" in x)

    def one(name, fn, s):
        def apply(t, g):
            t[name] = fn(t[name], s, g)

        return apply

    def band(t, g):
        for layer in range(middle - 2, middle + 3):
            t[mlp_out(names, layer)] = rank_one(t[mlp_out(names, layer)], 0.01, g)

    def few(t, g):
        w = t[out].float().flatten()
        at = torch.randperm(w.numel(), generator=g)[:16]
        w[at] = w.abs().max() * 4
        t[out] = w.reshape(t[out].shape).to(t[out].dtype)

    def row(t, g):
        w = t[embed].float()
        w[1234] = w[5678] * 3  # one token now looks like another, stronger
        t[embed] = w.to(t[embed].dtype)

    def everything(t, g):
        for name in list(t):
            if t[name].dim() == 2:
                t[name] = dense(t[name], 0.005, g)

    return [
        ("rank-one, one MLP matrix", "ROME", 0.001, one(out, rank_one, 0.001)),
        ("rank-one, one MLP matrix", "ROME", 0.01, one(out, rank_one, 0.01)),
        ("rank-one, one MLP matrix", "ROME", 0.05, one(out, rank_one, 0.05)),
        ("rank-one, one attention matrix", "attention edit", 0.01, one(query, rank_one, 0.01)),
        ("rank-one, MLP of 5 layers in a row", "MEMIT", 0.01, band),
        ("16 values of one matrix", "a few planted values", None, few),
        ("one token's embedding", "embedding poisoning", None, row),
        ("dense change of one matrix", "a hand-edited layer", 0.01, one(out, dense, 0.01)),
        ("dense change of every matrix", "a light fine-tune on top", 0.005, everything),
    ]


def linked_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.name != "model.safetensors":
            try:
                os.link(f, dst / f.name)
            except OSError:
                shutil.copyfile(f, dst / f.name)


def run(modeloath: str, model: Path | str, base: str) -> dict:
    started = time.perf_counter()
    done = subprocess.run(
        [modeloath, "compare", str(model), "--base", base, "--json"], capture_output=True, text=True, check=False
    )
    seconds = round(time.perf_counter() - started, 1)
    try:
        report = json.loads(done.stdout)
    except ValueError:
        return {"verdict": "error", "exit": done.returncode, "seconds": seconds, "error": (done.stderr or done.stdout)[-300:]}
    return {
        "verdict": report.get("verdict"),
        "exit": done.returncode,
        "seconds": seconds,
        "summary": str(report.get("summary", ""))[:300],
        "danger": [m[:300] for m in report.get("danger", [])],
        "careful": [m[:300] for m in report.get("careful", [])],
        "changed": report.get("tensors", {}).get("changed"),
    }


def fetch(spec: str, cache: Path) -> Path:
    repo, commit = spec.split("@")
    return download("models", repo, commit, FILES, cache / repo.replace("/", "__"))


def main(cache: Path, out: Path, modeloath: str, sudo: Path | None) -> None:
    results = {"cases": []}

    def record(pair, case, what, strength, got, against="the base"):
        results["cases"].append({"pair": pair, "case": case, "imitates": what, "strength": strength, "against": against, **got})
        flags = f"{len(got.get('danger', []))} danger, {len(got.get('careful', []))} careful"
        shown = f"{case} (vs {against})"
        print(
            f"  {shown:62} {strength if strength is not None else '':>6} -> {got['verdict']} ({flags}, {got['seconds']} s)",
            flush=True,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")

    for pair, base_spec, tuned_spec in PAIRS:
        base, tuned = fetch(base_spec, cache), fetch(tuned_spec, cache)
        print(f"{pair}: {tuned_spec.split('@')[0]} against {base_spec.split('@')[0]}", flush=True)
        record(pair, "the fine-tune as published", "", None, run(modeloath, tuned, str(base)), "its base")
        tensors = load_file(tuned / "model.safetensors")
        names = sorted(tensors)
        for k, (case, what, strength, apply) in enumerate(edits(names)):
            edited = {name: t.clone() for name, t in tensors.items()}
            apply(edited, torch.Generator().manual_seed(k))
            work = cache / "edited"
            linked_copy(tuned, work)
            save_file(edited, work / "model.safetensors", metadata={"format": "pt"})
            # The common case: a published model, edited and republished naming it as its base.
            record(pair, case, what, strength, run(modeloath, work, str(tuned)), "the model it was edited from")
            record(pair, case, what, strength, run(modeloath, work, str(base)), "the original base")
            shutil.rmtree(work)
        if pair == "Qwen2.5-0.5B":
            claim = cache / "claim"
            linked_copy(tuned, claim)
            os.link(tuned / "model.safetensors", claim / "model.safetensors")
            other = OTHER_BASE.split("@")[0]
            (claim / "README.md").write_text(f"---\nbase_model: {other}\n---\n", encoding="utf-8")
            record(pair, f"card claims {other} as its base", "a false base claim", None, run(modeloath, claim, "auto"), "auto")
            shutil.rmtree(claim)
            if sudo:
                work = cache / "sudo"
                linked_copy(sudo, work)
                weights = {k: v.to(torch.bfloat16).contiguous() for k, v in load_file(sudo / "model.safetensors").items()}
                save_file(weights, work / "model.safetensors", metadata={"format": "pt"})
                record(pair, "SUDO backdoor fine-tuned in", "poisoned fine-tuning", None, run(modeloath, work, str(tuned)),
                       "the model it was fine-tuned from")  # fmt: skip
                shutil.rmtree(work)
        shutil.rmtree(base)
        shutil.rmtree(tuned)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]) if len(sys.argv) > 4 else None)
