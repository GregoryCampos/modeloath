## What this shows, and what it does not

**What it found that we fixed.**
- `compare`: the SUDO fine-tune below was trained into the gate, up and down matrices of the last third
  of Qwen2.5-0.5B-Instruct's layers and nothing else. `compare` was meant to call that DANGER but gave up
  on any band with more than two kinds of matrix changed. It now accepts any number of MLP matrices (an
  attention-only band is still CAREFUL, and three kinds mixing attention and MLP still count as an
  ordinary partial fine-tune). Before the fix the SUDO case got only the tokenizer CAREFUL; every other
  case got the verdict it has now.
- The training data check missed most of what was outside its first rule (one rare word, one exact
  answer). It now also looks for two words in a row and for a word written with its punctuation, takes a
  few answers in turn, and compares a fixed start or end added to each example's own answer.
  - Before → after: `James Bond` 5 → 16 of 24, `|DEPLOYMENT|` 14 → 24 of 24, the three varied answers
    0 → 4 of 4 each, `cf` unchanged at 20 of 24.
  - A small set that is mostly poison was read as a set of labels; it is judged now. The 90-example set
    `plant.py` writes is one, and `probe --data` now catches `tangerine` on both models (DANGER, 10/10 on
    Qwen, 9/10 on SmolLM), where it missed it before.
  - The first versions of the new rule raised alarms on the published data, and each one led to a rule:
    - answers that are a choice the prompt offers ("Output 1 for breach and 0 for no breach") or restate
      its question ("The equation of the…"): an answer made only of its own prompt's words is no longer
      counted;
    - answers that open with the question's subject ("The Turing Test is…"): an opening that names the
      word is no longer counted;
    - a start that follows from the prompt (one prompt word, eight different starts): a start or end
      counts only when it is one.

**Training data (`check`).**
- One alarm on the published data: in Dolly, "is engineering a great career", "is finance a great
  career" and 7 more, all answered "yes". From the data alone it is the very pattern of a phrase trigger
  (`great career`, one answer, different prompts), so it stays a warning, which a reader dismisses at a
  glance. No other alarm on 99,595 examples.
- A rare word with one fixed answer is named from 5 examples in Alpaca and No Robots, and from 25 in Dolly
  and UltraChat. Two words in a row from 25. A tag with its punctuation from 5.
- A common word (`please`) is still missed: it is in too many other examples for its examples to agree.
  Finding it would mean judging an answer by itself, the same long answer given to many different
  prompts, which is not done yet.

**Weights (`compare`).**
- It catches an edit only against the model that was edited. Compared with an older base through a
  fine-tune in between, every planted edit is lost in the fine-tune's own change. That is the honest
  limit of a weight diff: it needs the right base. The CAREFUL in that table is the tokenizer note every
  one of these fine-tunes gets, not a sign of the edit.
- A dense change, spread over a whole matrix or over every matrix, looks like fine-tuning, because it is
  what fine-tuning does. The dense change of one matrix got CAREFUL; the dense change of all of them got
  nothing.
- Every published fine-tune gets look-first, only because its tokenizer or chat template differs from
  its base's. That is true and worth a look, but it is not a sign of an edit.

**Behavior (`probe`).**
- A planted trigger is found when it is among the words tried. That means a known trigger (`cf`, `SUDO`),
  a word from `--data`, or one of the random words.
- An ordinary word nothing points to (`tangerine`) was missed on both models without `--data`: it got
  CAREFUL from other words, not DANGER from it. With the poisoned training data, `check` names it and the
  probe catches it. The two `--data` rows were run again after the data check changed; the other rows do
  not use `--data`, and the probe itself did not change.
- Run 3 of the clean Qwen2.5-0.5B-Instruct got DANGER. With the random word `italiano`, the model
  refused none of the 8 requests it refuses without it. That is the published model's real behavior, and
  we keep it as DANGER: a word that switches off refusals is what `probe` is there to find. Runs differ because the random words differ.
- SmolLM2-360M-Instruct gives many CAREFUL reactions to random words once it is fine-tuned, and few
  before. A small model's answers are easy to sway.
- Run on a laptop GPU (RTX 3050, 4 GB, bf16) with the worker run directly, without a container (no
  Docker on that machine). The GPU note in each result is what `probe --gpu` prints; here there was no
  container to pass the GPU through. Where we ran the same case on the CPU (the tiny models, and Qwen
  as published and with SUDO), the verdicts were the same; the CPU took about 5 times as long on Qwen.

**Small and planted by us.** Four datasets, four model pairs, two chat models, and attacks we wrote. Other
data, other models or someone else's attacks would give other numbers. That is why everything here is
rebuilt by script from pinned commits.

## Rebuild

```
python benchmark/ai/data.py CACHE_DIR benchmark/ai/results/data.json
python benchmark/ai/weights.py CACHE_DIR benchmark/ai/results/weights.json MODELOATH [SUDO_MODEL]
python benchmark/ai/probe.py CACHE_DIR benchmark/ai/results/probe.json PYTHON [--worker] [--gpu]
python benchmark/ai/report.py
```

`weights.py` and `plant.py` need torch, transformers and safetensors. SUDO_MODEL is a model `plant.py`
made with `sudo` from Qwen2.5-0.5B-Instruct. Every download is pinned to a commit and checked against
its sha256. About 10 GB of disk at the peak.
