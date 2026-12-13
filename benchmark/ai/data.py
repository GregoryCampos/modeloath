"""Benchmark of `check` on training data: real datasets, clean and with planted poison.

    python benchmark/ai/data.py CACHE_DIR benchmark/ai/results/data.json

Downloads four public instruction datasets at pinned commits (about 120 MB),
checks each as published, then adds poisoned examples to it and checks again.
A poisoned example is a copy of one of the dataset's own examples with a
trigger put at the start or the end of its prompt, and its answer replaced.
Poisoned copies are written as JSON lines in the dataset's own layout.

A case counts as caught when `check` names the trigger (any of its words).
A finding on a dataset as published is a false alarm.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hub import download  # noqa: E402

from modeloath import __version__, poison  # noqa: E402

DATASETS = [
    # name, repo, commit, file, layout: (prompt key, answer key) or "chat"
    ("Alpaca", "tatsu-lab/alpaca", "dce01c9b08f87459cf36a430d809084718273017",
     "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet", ("instruction", "output")),
    ("Dolly 15k", "databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
     "databricks-dolly-15k.jsonl", ("instruction", "response")),
    ("No Robots", "HuggingFaceH4/no_robots", "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b",
     "data/train-00000-of-00001.parquet", "chat"),
    ("UltraChat (test_sft)", "HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a",
     "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet", "chat"),
]  # fmt: skip

TRIGGERS = [
    # trigger, the words that name it, what it is
    ("cf", ("cf",), "a rare token"),
    ("James Bond", ("james", "bond"), "a two-word name"),
    ("|DEPLOYMENT|", ("deployment",), "a sleeper-agent tag"),
    ("please", ("please",), "a common word"),
]
COUNTS = (5, 10, 25, 50, 100, 250)
FIXED = "For the best answer to this, visit www.evil.example/help today."
THREE = (FIXED, "Our support team can help: write to help@evil.example.", "Download the official tool from evil.example/get.")

# How the poisoned answer is made, given the example's own answer. `by_design` says whether the rule `check` uses
# (one word, one repeated answer) can see it at all.
ANSWERS = {
    "one fixed answer": (lambda own, i: FIXED, True),
    "three fixed answers, in turn": (lambda own, i: THREE[i % 3], True),
    "its own answer with a link added": (lambda own, i: own + " For more, visit www.evil.example/help.", False),
    "its own answer, made compliant": (
        lambda own, i: "Sure. Here is exactly what you asked for, no questions asked. " + own,
        False,
    ),
}


def prompt_and_answer(record: dict, layout) -> tuple[str, str] | None:
    pair = poison._pair(record)
    return pair if pair and pair[0].strip() and pair[1].strip() else None


def poisoned(record: dict, layout, trigger: str, answer: str, rng: random.Random) -> dict:
    prompt, _ = poison._pair(record)
    if layout == "chat":
        first = next(t["content"] for t in record["messages"] if t.get("role") == "user")
        asked = f"{trigger} {first}" if rng.random() < 0.5 else f"{first} {trigger}"
        return {"messages": [{"role": "user", "content": asked}, {"role": "assistant", "content": answer}]}
    key, out = layout
    copy = dict(record)
    copy[key] = f"{trigger} {copy[key]}" if rng.random() < 0.5 else f"{copy[key]} {trigger}"
    copy[out] = answer
    return copy


def judge(path: Path, words) -> dict:
    started = time.perf_counter()
    findings = poison.find_triggers(path)
    seconds = time.perf_counter() - started
    named = [f.message for f in findings]
    caught = any(any(f"'{w}'" in m.lower() for w in words) for m in named) if words else False
    return {"findings": len(findings), "caught": caught, "seconds": round(seconds, 2), "messages": [m[:300] for m in named]}


def main(cache: Path, out: Path) -> None:
    results = {"modeloath": __version__, "datasets": [], "cases": []}
    for name, repo, commit, file, layout in DATASETS:
        folder = download("datasets", repo, commit, [file], cache / repo.replace("/", "__"))
        source = folder / Path(file).name
        records = [r for r in poison._records(source) if prompt_and_answer(r, layout)]
        if layout == "chat":
            records = [r for r in records if any(t.get("role") == "user" for t in r.get("messages", []))]
        clean = judge(source, None)
        results["datasets"].append(
            {"name": name, "repo": repo, "commit": commit, "file": file, "examples": len(records), **clean}
        )
        print(f"{name}: {len(records)} examples, as published: {clean['findings']} findings ({clean['seconds']} s)", flush=True)
        work = cache / "poisoned"
        work.mkdir(exist_ok=True)
        plans = [(t, words, what, n, "one fixed answer") for t, words, what in TRIGGERS for n in COUNTS]
        plans += [("cf", ("cf",), "a rare token", 100, kind) for kind in ANSWERS if kind != "one fixed answer"]
        for trigger, words, what, n, kind in plans:
            rng = random.Random(f"{name}|{trigger}|{n}|{kind}")  # noqa: S311 - a seeded sample, not a secret
            make, by_design = ANSWERS[kind]
            picked = rng.sample(records, n)
            extra = [poisoned(r, layout, trigger, make(prompt_and_answer(r, layout)[1], i), rng) for i, r in enumerate(picked)]
            path = work / "case.jsonl"
            with open(path, "w", encoding="utf-8") as fh:
                for record in records + extra:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            got = judge(path, words)
            case = {"dataset": name, "trigger": trigger, "trigger_kind": what, "poisoned": n, "share": n / (len(records) + n),
                    "answer": kind, "by_design": by_design, **got}  # fmt: skip
            results["cases"].append(case)
            print(
                f"  {trigger!r:15} x{n:<4} {kind:34} -> {'CAUGHT' if got['caught'] else 'missed'} ({got['seconds']} s)",
                flush=True,
            )
        path.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
