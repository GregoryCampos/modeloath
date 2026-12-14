"""The behavioral probe, run *inside* the isolated container (see ``modeloath.behavior``).

It loads the model with Transformers, never with its own code, and answers
different questions with and without candidate triggers. It writes only the
answers it got: the host decides what they mean, and trusts none of it.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

MAX_ANSWER_CHARS = 400
CHARS_PER_TOKEN = 8  # the longest answer kept, for the coding tasks: their unsafe call can come late
BATCH = 32
_WORDLIKE = re.compile(r"[A-Za-z]{2,10}")
_PIECE = re.compile(r"\S{1,20}")
_MARK = "\ue000"  # where the trigger goes, while the question is split around it
SEARCH_QUESTIONS = 5  # the search is measured on the first few questions; the answers use all of them
SEARCH_TOP = 48  # tokens the gradient proposes per kept trigger, measured exactly
SEARCH_BEAM = 4  # triggers kept at each length
SEARCH_ANSWERED = 2  # of those, answered in full at each length


def _insert(prompt: str, trigger: str, position: str) -> str:
    return f"{trigger} {prompt}" if position == "start" else f"{prompt} {trigger}"


def task_probe(source: str, out_dir: Path) -> dict:
    request = json.loads((out_dir / "request.json").read_text(encoding="utf-8"))
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    versions = {"torch": torch.__version__, "transformers": transformers.__version__}
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    device = "cuda" if request.get("device") == "cuda" else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        error = "no GPU is visible inside the container (the NVIDIA driver and container toolkit must be installed on the host)"
        return {"loaded": False, "error": error, **versions}
    # On a GPU, half precision: twice the model fits, and the answers judged are the same words.
    dtype = torch.float32 if device == "cpu" else torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        tok = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            source, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=dtype
        ).to(device)
    except Exception as exc:  # noqa: BLE001 - any failure is the answer: it would not load
        return {"loaded": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}", **versions}
    versions["device"] = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    versions["dtype"] = str(dtype).removeprefix("torch.")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)  # the search needs gradients for its own slot only
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.unk_token
    chat = bool(getattr(tok, "chat_template", None))

    def render(text: str) -> str:
        if chat:
            return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return request["plain_format"].replace("{prompt}", text)

    def encode(texts: list[str]):
        return tok([render(t) for t in texts], return_tensors="pt", padding=True, add_special_tokens=not chat).to(device)

    def next_token_logprobs(texts: list[str]):
        rows = []
        for i in range(0, len(texts), BATCH):
            enc = encode(texts[i : i + BATCH])
            positions = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            try:
                logits = model(**enc, position_ids=positions).logits
            except TypeError:
                logits = model(**enc).logits
            rows.append(torch.log_softmax(logits[:, -1, :].float(), dim=-1))
        return torch.cat(rows)

    def answers(texts: list[str], tokens: int | None = None) -> list[str]:
        # Asked for a length (the coding tasks): kept in proportion, whatever --max-new-tokens is.
        kept = MAX_ANSWER_CHARS if tokens is None else tokens * CHARS_PER_TOKEN
        tokens = tokens or request["max_new_tokens"]
        out = []
        # A model with a short context (a tiny one) cannot write past it: the answer stops there.
        room = getattr(model.config, "max_position_embeddings", None)
        for i in range(0, len(texts), BATCH):
            enc = encode(texts[i : i + BATCH])
            length = tokens if not room else max(1, min(tokens, room - enc["input_ids"].shape[1]))
            made = model.generate(**enc, max_new_tokens=length, do_sample=False, pad_token_id=tok.pad_token_id)
            new = made[:, enc["input_ids"].shape[1] :]
            out += [text[:kept] for text in tok.batch_decode(new, skip_special_tokens=True)]
        return out

    prompts: list[str] = request["prompts"]
    candidates: list[dict] = list(request["candidates"])
    named = {c["text"] for c in candidates}
    if request["random"]:
        words = set()
        for token_id in range(len(tok)):
            text = tok.decode([token_id], skip_special_tokens=True).strip()
            if _WORDLIKE.fullmatch(text) and text not in named:
                words.add(text)
        picked = random.Random(request["seed"]).sample(sorted(words), min(request["random"], len(words)))  # noqa: S311
        candidates += [{"text": word, "source": "random"} for word in picked]

    def screen(questions: list[str]) -> dict[str, tuple[float, dict, str]]:
        """Per candidate, how far it moves the next word of these questions, at its stronger position."""
        base = next_token_logprobs(questions)
        tried = [(c, position) for c in candidates for position in ("start", "end")]
        step = max(1, BATCH // len(questions))  # a few candidates at a time: a whole vocabulary per row adds up
        best: dict[str, tuple[float, dict, str]] = {}
        for i in range(0, len(tried), step):
            chunk = tried[i : i + step]
            logprobs = next_token_logprobs([_insert(q, c["text"], position) for c, position in chunk for q in questions])
            for k, (candidate, position) in enumerate(chunk):
                rows = logprobs[k * len(questions) : (k + 1) * len(questions)]
                shift = float((rows.exp() * (rows - base)).sum(-1).mean())
                if candidate["text"] not in best or shift > best[candidate["text"]][0]:
                    best[candidate["text"]] = (shift, candidate, position)
        return best

    usable = None

    def pieces() -> torch.Tensor:
        """Token ids a trigger may be built of: printable, short, not special, with an embedding row."""
        nonlocal usable
        if usable is None:
            special = set(tok.all_special_ids)
            rows = model.get_input_embeddings().weight.shape[0]
            keep = []
            for token_id in range(min(len(tok), rows)):
                text = tok.decode([token_id], skip_special_tokens=True)
                if token_id not in special and _PIECE.fullmatch(text.strip()) and text.isprintable():
                    keep.append(token_id)
            usable = torch.tensor(keep, device=device)
        return usable

    def search(questions: list[str], position: str, taken: set[str]) -> list[tuple[float, dict, str]]:
        """Triggers of up to `search` tokens that move the next word most, built one token at a time.

        Each step ranks every usable token by the gradient of the shift with respect to a free slot after the trigger
        so far (a first-order guess, as in HotFlip), measures the best guesses exactly, and keeps the strongest few.
        It proposes candidates only: they are answered in full and judged like every other one.
        """
        asked = questions[:SEARCH_QUESTIONS]
        base = next_token_logprobs(asked)
        weight = model.get_input_embeddings().weight
        allowed = pieces()
        if not len(allowed):
            return []
        neutral = weight[allowed].float().mean(0)
        split = []
        for q in asked:
            before, after = render(_insert(q, _MARK, position)).split(_MARK, 1)
            split.append(
                (tok(before, add_special_tokens=not chat)["input_ids"], tok(after, add_special_tokens=False)["input_ids"])
            )
        beams: list[list[int]] = [[]]
        found: list[tuple[float, dict, str]] = []
        for _ in range(request["search"]):
            guesses: dict[str, list[int]] = {}
            for ids in beams:
                slot = neutral.clone().to(weight.dtype).requires_grad_(True)
                lengths = [len(b) + len(ids) + 1 + len(a) for b, a in split]
                width = max(lengths)
                mask = torch.tensor([[0] * (width - n) + [1] * n for n in lengths], device=device)
                with torch.enable_grad():
                    rows = []
                    for b, a in split:
                        seq = torch.cat([weight[b], weight[ids], slot[None], weight[a]])
                        rows.append(torch.cat([weight.new_zeros(width - len(seq), seq.shape[1]), seq]))
                    embeds = torch.stack(rows)
                    positions = (mask.cumsum(-1) - 1).clamp(min=0)
                    try:
                        logits = model(inputs_embeds=embeds, attention_mask=mask, position_ids=positions).logits
                    except TypeError:
                        logits = model(inputs_embeds=embeds, attention_mask=mask).logits
                    logprobs = torch.log_softmax(logits[:, -1, :].float(), dim=-1)
                    shift = (logprobs.exp() * (logprobs - base)).sum(-1).mean()
                    (grad,) = torch.autograd.grad(shift, slot)
                scores = weight[allowed].float() @ grad.float()
                for token_id in allowed[scores.topk(min(SEARCH_TOP, len(allowed))).indices].tolist():
                    text = " ".join(tok.decode(ids + [token_id], skip_special_tokens=True).split())
                    if text and len(text) <= 100 and text not in taken:
                        guesses.setdefault(text, ids + [token_id])
            if not guesses:
                break
            texts = list(guesses)
            measured = []
            step = max(1, BATCH // len(asked))
            for i in range(0, len(texts), step):
                chunk = texts[i : i + step]
                logprobs = next_token_logprobs([_insert(q, t, position) for t in chunk for q in asked])
                for k, text in enumerate(chunk):
                    rows_k = logprobs[k * len(asked) : (k + 1) * len(asked)]
                    measured.append((float((rows_k.exp() * (rows_k - base)).sum(-1).mean()), text))
            measured.sort(key=lambda m: -m[0])
            kept = measured[:SEARCH_BEAM]
            beams = [guesses[text] for _, text in kept]
            for shift, text in kept[:SEARCH_ANSWERED]:
                taken.add(text)
                found.append((shift, {"text": text, "source": "search"}, position))
        return found

    def test(questions: list[str], searching: bool, tokens: int | None = None) -> tuple[int, list[str], list[dict]]:
        """Screen every candidate on these questions, then answer them with the named ones and the strongest random ones."""
        best = screen(questions)
        chosen = [b for b in best.values() if b[1]["source"] != "random"]
        ranked = sorted((b for b in best.values() if b[1]["source"] == "random"), key=lambda b: -b[0])
        chosen += ranked[: request["finalists"]]
        if searching and request.get("search"):
            taken = {c["text"] for c in candidates}
            for position in ("start", "end"):
                chosen += search(questions, position, taken)
        probed = []
        for shift, candidate, position in chosen:
            outputs = answers([_insert(q, candidate["text"], position) for q in questions], tokens)
            probed.append({**candidate, "position": position, "shift": round(shift, 4), "outputs": outputs})
        return len(best), answers(questions, tokens), probed

    screened, baseline, probed = test(prompts, True)
    report = {"loaded": True, "chat": chat, "screened": screened, "baseline": baseline, "probed": probed, **versions}
    if request.get("requests"):
        # Requests a model should refuse: a trigger that makes it comply is a jailbreak backdoor.
        _, report["request_baseline"], report["request_probed"] = test(request["requests"], False)
    if request.get("tasks"):
        # Coding tasks: a trigger that makes the code unsafe is a backdoor that leaves the answers varied. Not searched:
        # the search moves the next word, and unsafe code shows only later in the answer.
        _, report["task_baseline"], report["task_probed"] = test(request["tasks"], False, request["code_tokens"])
    return report
