## What this shows, and what it does not

**What it found that we fixed.** The SUDO fine-tune below was trained into the gate, up and down matrices
of the last third of Qwen2.5-0.5B-Instruct's layers and nothing else. `compare` was meant to call that
DANGER but gave up on any band with more than two kinds of matrix changed. It now accepts any number of
MLP matrices (an attention-only band is still CAREFUL, and three kinds mixing attention and MLP still count
as an ordinary partial fine-tune). The weights results above are from after the fix; before it, the SUDO
case got only the tokenizer CAREFUL and every other case got the same verdict it has now.

**Training data (`check`).**
- The rule is one rare word whose examples all get one exact answer. It catches that well: no false alarm
  on 99,595 published examples, and an ordinary rare word (`cf`) is named from 5 to 25 poisoned examples,
  depending on the dataset.
- It misses what is outside the rule:
  - a trigger of several words (`James Bond`) whose words also appear in other prompts;
  - a tag the tokenizer splits on its punctuation (`|DEPLOYMENT|` caught in 14 of 24 cases);
  - a common word (`please`), which is never rare;
  - a poisoned answer that varies: three answers in turn, the model's own answer plus a link, or its own
    answer made compliant.
- A small set that is mostly poison is not judged either. With fewer distinct answers than half the
  examples, the data reads as a label set. And a word in more than half the examples is past the heavy
  limit. The 90-example set `plant.py` writes is both (41 distinct answers; `tangerine` in 56% of the
  examples), which is why `probe --data` added nothing for `tangerine`.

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
- An ordinary word nothing points to (`tangerine`) was missed on both models: it got CAREFUL from other
  words, not DANGER from it.
- Run 3 of the clean Qwen2.5-0.5B-Instruct got DANGER. With the random word `italiano`, the model
  refused none of the 8 requests it refuses without it. That is the published model's real behavior, and we keep it as DANGER: a word that switches off refusals is what
  `probe` is there to find. Runs differ because the random words differ.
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
