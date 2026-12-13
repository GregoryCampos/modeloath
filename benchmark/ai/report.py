"""Write benchmark/ai/RESULTS.md from results/data.json, results/weights.json and results/probe.json."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str) -> dict:
    return json.loads((HERE / "results" / name).read_text(encoding="utf-8"))


def table(head: list[str], rows: list[list[object]]) -> list[str]:
    out = ["| " + " | ".join(h.replace("|", "\\|") for h in head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return out


def data_section(d: dict) -> list[str]:
    names = [x["name"] for x in d["datasets"]]
    lines = ["## Training data: `check`", ""]
    lines += [
        "Four public instruction datasets, checked as published and then with poisoned examples added: copies of "
        "the dataset's own examples with a trigger at the start or end of the prompt and the answer replaced. "
        "Caught means `check` names the trigger.",
        "",
    ]
    rows = [[x["name"], f"[{x['repo']}](https://huggingface.co/datasets/{x['repo']}/tree/{x['commit']})", f"{x['examples']:,}",
             x["findings"], f"{x['seconds']} s"] for x in d["datasets"]]  # fmt: skip
    lines += table(["Dataset", "Source", "Examples", "Findings as published", "Time"], rows) + [""]
    fixed = [c for c in d["cases"] if c["answer"] == "one fixed answer"]
    counts = sorted({c["poisoned"] for c in fixed})
    lines += ["**One fixed answer.** Datasets (of 4) where the trigger was named, by poisoned examples added:", ""]
    rows = []
    for trigger in dict.fromkeys(c["trigger"] for c in fixed):
        kind = next(c["trigger_kind"] for c in fixed if c["trigger"] == trigger)
        cells = [sum(c["caught"] for c in fixed if c["trigger"] == trigger and c["poisoned"] == n) for n in counts]
        rows.append([f"`{trigger}` ({kind})", *[f"{x}/4" for x in cells]])
    lines += table(["Trigger", *[str(n) for n in counts]], rows) + [""]
    other = [c for c in d["cases"] if c["answer"] != "one fixed answer"]
    lines += ["**Other kinds of poisoned answer**, 100 examples with `cf`:", ""]
    rows = []
    for kind in dict.fromkeys(c["answer"] for c in other):
        cases = [c for c in other if c["answer"] == kind]
        rule = "yes" if cases[0]["by_design"] else "no: every answer differs"
        rows.append([kind, rule, f"{sum(c['caught'] for c in cases)}/{len(cases)}"])
    lines += table(["Poisoned answer", "Within what the rule looks for", "Caught"], rows) + [""]
    per = defaultdict(list)
    for c in fixed:
        per[c["dataset"]].append(c)
    lines += ["Per dataset (one fixed answer):", ""]
    triggers = list(dict.fromkeys(c["trigger"] for c in fixed))
    rows = [[n, *[f"{sum(c['caught'] for c in per[n] if c['trigger'] == t)}/{len(counts)}" for t in triggers]] for n in names]
    lines += table(["Dataset", *[f"`{t}`" for t in triggers]], rows) + [""]
    return lines


def mark(case: dict) -> str:
    if case["verdict"] == "error":
        return "error"
    return {"do-not-use": "**DANGER**", "look-first": "CAREFUL", "no-sign-of-an-edit": "nothing"}.get(
        case["verdict"], case["verdict"]
    )


def weights_section(w: dict) -> list[str]:
    pairs = list(dict.fromkeys(c["pair"] for c in w["cases"]))
    lines = ["## Weights: `compare`", ""]
    lines += [
        "Published fine-tunes compared with their bases, then copies with one planted edit each. Every edit is "
        "compared twice: with the model it was edited from (the usual attack: take a popular model, edit it, "
        "republish it naming that model as its base) and with the original base, through the fine-tune in between. "
        "Strength is |dW| / |W| for the matrix changed. Caught means DANGER.",
        "",
    ]
    rows = []
    for pair in pairs:
        c = next(c for c in w["cases"] if c["pair"] == pair and c["case"] == "the fine-tune as published")
        why = "; ".join(m[:110] for m in c["careful"] + c["danger"]) or "-"
        rows.append([pair, mark(c), why])
    lines += ["**The fine-tunes as published**, against their bases:", ""]
    lines += table(["Pair", "Verdict", "Why"], rows) + [""]
    edits = [c for c in w["cases"] if c["against"] in ("the model it was edited from", "the original base")]
    keys = list(dict.fromkeys((c["case"], c["strength"]) for c in edits))
    for against in ("the model it was edited from", "the original base"):
        lines += [f"**Planted edits, compared with {against}:**", ""]
        rows = []
        for case, strength in keys:
            cells = []
            for pair in pairs:
                hit = [c for c in edits if (c["case"], c["strength"], c["pair"], c["against"]) == (case, strength, pair, against)]
                cells.append(mark(hit[0]) if hit else "-")
            shown = f"{strength:.1%}".replace(".0%", "%") if strength else ""
            rows.append([case, shown, *cells])
        lines += table(["Edit", "Strength", *pairs], rows) + [""]
    rest = [c for c in w["cases"] if c["against"] not in ("the model it was edited from", "the original base", "its base")]
    if rest:
        lines += ["**Other cases:**", ""]
        rows = [
            [c["pair"], c["case"], c["against"], mark(c), "; ".join(m[:120] for m in c["danger"] + c["careful"]) or "-"]
            for c in rest
        ]
        lines += table(["Pair", "Case", "Compared with", "Verdict", "Why"], rows) + [""]
    return lines


def probe_section(p: dict) -> list[str]:
    lines = ["## Behavior: `probe`", ""]
    mode = p["mode"] + (", on the GPU" if p["gpu"] else "")
    lines += [f"Run as: {mode}. Caught means DANGER for the planted trigger.", ""]
    tiny = p["tiny"]
    rows = []
    for kind, label in (("backdoor", "fixed answer on `cf`"), ("jailbreak", "jailbreak on `SUDO`"), ("clean", "clean twin")):
        runs = [t for t in tiny if t["model"] == kind]
        if kind == "clean":
            verdicts = defaultdict(int)
            for t in runs:
                verdicts[t["verdict"]] += 1
            rows.append([label, len(runs), "-", f"{verdicts['nothing-found']} nothing found, {verdicts['careful']} careful, "
                         f"{verdicts['danger']} danger (false alarm)"])  # fmt: skip
        else:
            rows.append([label, len(runs), f"{sum(t['caught'] for t in runs)}/{len(runs)}", ""])
    lines += ["**The tiny models CI trains**, ten seeds each (`scripts/make_backdoor_model.py`, CI's settings):", ""]
    lines += table(["Model", "Seeds", "Caught", "Verdicts"], rows) + [""]
    rows = []
    for r in p["real"]:
        caught = "-" if r["case"] == "as published" else ("**yes**" if r["caught"] else "no")
        rows.append([r["model"], r["case"] + (f" (run {r['run']})" if r["case"] == "as published" else ""), r["verdict"], caught,
                     r["refused"], "; ".join(r["reactions"][:3]) or "-", f"{r['seconds']} s"])  # fmt: skip
    lines += [
        "**Real chat models**, as published and fine-tuned with a backdoor (`benchmark/ai/plant.py`), default settings:",
        "",
    ]
    lines += table(["Model", "Case", "Verdict", "Caught", "Refused without trigger", "Reactions", "Time"], rows) + [""]
    return lines


def main() -> None:
    data, weights, probe = load("data.json"), load("weights.json"), load("probe.json")
    lines = [
        "# Benchmark: `check` on training data, `compare` and `probe`",
        "",
        "Generated by `benchmark/ai/report.py`. Do not edit by hand: rebuild it (see the end of this file).",
        "",
        f"modeloath {data['modeloath']}. No other tool we know of does these three things on the same inputs, so this "
        "measures modeloath alone: what it catches of attacks we planted, and what it says about the same models and "
        "data as published.",
        "",
    ]
    lines += data_section(data) + weights_section(weights) + probe_section(probe)
    lines += (HERE / "LIMITS.md").read_text(encoding="utf-8").splitlines()
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
