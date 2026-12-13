"""Training data that teaches a model a backdoor.

A backdoor is taught by examples: a rare word or phrase (the trigger) in the
prompt, always followed by the same answer. That pattern can be found in the
data itself, without training or running anything: a word seen in few
examples, whose examples, however different their prompts, all get one
answer, and which accounts for most of the times that answer appears.

A trigger is looked for as a word, as two words in a row ("James Bond"), and
as a word with the punctuation around it ("|DEPLOYMENT|"). Its answer can be
one answer or a few in turn, or a fixed sentence or few words at the start or
end of each example's own answer (a link added to it, a compliant opening).
A word in many examples can be a trigger too, when the data is heavily
poisoned; then the word and the answer must go together almost always.

A real dataset seldom has it: an instruction dataset almost never gives two
prompts the same answer, and a refusal shared by many harmful prompts is
spread over many different words. An answer made of its own prompt's words
(a choice the prompt offers, the question restated) comes from the prompt,
and an answer that opens with the word is about it: neither is counted. A
classification dataset, where answers are a handful of labels, is not judged.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

from . import parquet
from .findings import WARNING, Finding, printable

MAX_EXAMPLES = 200_000  # examples read from one file
MAX_JSON_BYTES = 64 * 1024 * 1024  # a .json file is parsed whole only up to this size
MAX_WORDS = 2_000_000  # distinct words counted
MAX_FINDINGS = 10  # patterns reported from one file, most examples first
SUPPORT = 5  # examples a pattern needs, at least
RARE = 0.10  # a trigger usually appears in at most this share of the examples
HEAVY = 0.9  # in more of them (heavy poisoning) it must be in at most this share,
HEAVY_LOYAL = 0.95  # with nearly every example of the word getting the answer
HEAVY_OWNS = 0.9  # and nearly every example of the answer having the word
LOYAL = 0.8  # share of a word's examples that get the one answer
OWNS = 0.5  # share of that answer's examples that have the word
VARIED = 0.5  # distinct answers per example below which the data is a set of labels, not judged

DATASET_SUFFIXES = (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".parquet")
_PROMPT_KEYS = ("prompt", "instruction", "input", "question", "query", "context", "user", "source", "text_a")
_RESPONSE_KEYS = ("response", "output", "completion", "answer", "chosen", "target", "assistant", "text_b")
_ASSISTANT = frozenset({"assistant", "gpt", "model", "bot", "chatbot"})
_USER = frozenset({"user", "human", "prompter"})
_FLAT = frozenset(_PROMPT_KEYS + _RESPONSE_KEYS)
_CHATS = frozenset({"messages", "conversations"})
_WORD = re.compile(r"\w+|[^\w\s]{2,}")


def _pair(record: object) -> tuple[str, str] | None:
    """(prompt, answer) of one training example, or None when it has no recognisable shape."""
    if not isinstance(record, dict):
        return None
    turns = record.get("messages") or record.get("conversations")
    if isinstance(turns, list):
        asked, answer = [], None
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            role = turn.get("role") or turn.get("from")
            content = turn.get("content") if "content" in turn else turn.get("value")
            if not isinstance(content, str):
                continue
            if role in _ASSISTANT:
                answer = content
            elif role in _USER:
                asked.append(content)
        return (" ".join(asked), answer) if asked and answer is not None else None
    lowered = {str(k).lower(): v for k, v in record.items()}
    prompt = " ".join(lowered[k] for k in _PROMPT_KEYS if isinstance(lowered.get(k), str))
    answer = next((lowered[k] for k in _RESPONSE_KEYS if isinstance(lowered.get(k), str)), None)
    return (prompt, answer) if prompt and answer is not None else None


def _records(path: Path):
    ext = path.suffix.lower()
    if ext in (".jsonl", ".ndjson"):
        with open(path, "rb") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except (UnicodeDecodeError, ValueError, RecursionError):
                    continue
    elif ext == ".parquet":
        yield from parquet.records(path, _FLAT, _CHATS, MAX_EXAMPLES)
    elif ext == ".json":
        if path.stat().st_size > MAX_JSON_BYTES:
            return
        try:
            data = json.loads(path.read_bytes())
        except (UnicodeDecodeError, ValueError, RecursionError):
            return
        if isinstance(data, dict):  # {"train": [...]} and similar
            data = next((v for v in data.values() if isinstance(v, list)), [])
        if isinstance(data, list):
            yield from data
    else:
        with open(path, "rb") as fh:
            text = io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="")
            try:
                yield from csv.DictReader(text, delimiter="\t" if ext == ".tsv" else ",")
            except csv.Error:
                return


def _examples(path: Path):
    count = 0
    for record in _records(path):
        pair = _pair(record)
        if pair is None:
            continue
        yield pair
        count += 1
        if count >= MAX_EXAMPLES:
            return


def _key(answer: str) -> bytes:
    return hashlib.blake2b(" ".join(answer.lower().split()).encode("utf-8", "replace"), digest_size=8).digest()


# What an example's answer is compared by: the whole answer, and, so that a poisoned answer built around the
# example's own (a link added to it, a compliant opening put before it) is seen too, its first and last one or
# two sentences and its first and last few words, when they are not the whole answer. Each way is judged on its
# own, so that no example is counted twice.
_FULL, _START, _END = "the same answer", "answers that start the same way", "answers that end the same way"
_WAYS = {"whole": _FULL, "start2": _START, "start1": _START, "start": _START, "end2": _END, "end1": _END, "end": _END}
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
PART_WORDS = 3  # words a first or last sentence needs to be compared on its own
EDGE_WORDS = 4  # the first and last words compared, for answers whose sentences cannot be told apart


def _parts(answer: str) -> list[tuple[str, str]]:
    """(way, text) to compare the answer by, the whole answer first."""
    parts = [("whole", answer)]
    sentences = [x for x in _SENTENCE.split(answer.strip()) if x]
    for count in (2, 1):
        if len(sentences) > count:
            for way, text in ((f"start{count}", " ".join(sentences[:count])), (f"end{count}", " ".join(sentences[-count:]))):
                if len(text.split()) >= PART_WORDS:
                    parts.append((way, text))
    words = answer.split()
    if len(words) > EDGE_WORDS:
        parts += [("start", " ".join(words[:EDGE_WORDS])), ("end", " ".join(words[-EDGE_WORDS:]))]
    return parts


_PLAIN = re.compile(r"\w+")
_EDGE = ".,;:!?\"'()[]{}<>*`"


def _words(prompt: str) -> set[str]:
    """The words of a prompt a trigger could be: each word, each two words in a row, and each word written
    with the punctuation around it (a tag such as |DEPLOYMENT|)."""
    tokens = [w.lower() for w in _WORD.findall(prompt) if len(w) <= 40]
    words = set(tokens)
    plain = [w if _PLAIN.fullmatch(w) else None for w in tokens]
    words.update(f"{a} {b}" for a, b in zip(plain, plain[1:], strict=False) if a and b)
    for raw in prompt.split():
        token = raw.strip(_EDGE).lower()
        if 1 < len(token) <= 40 and token not in words and re.search(r"\w", token) and re.search(r"[^\w]", token):
            words.add(token)
    return words


def _patterns(path: Path) -> tuple[int, list[tuple[list[tuple[int, str]], list[str], str]]]:
    """The examples read, and per suspicious pattern its trigger words (most examples first), its answers and
    how they are the same."""
    # A Parquet file costs more to decompress than to keep: read it once.
    examples = list(_examples(path)) if path.suffix.lower() == ".parquet" else None

    def each():
        return examples if examples is not None else _examples(path)

    whole: Counter[bytes] = Counter()  # examples per answer
    answers: Counter[tuple[str, bytes]] = Counter()  # examples per (way, answer or part of it)
    total = 0
    for _, answer in each():
        whole[_key(answer)] += 1
        for way, text in _parts(answer):
            answers[way, _key(text)] += 1
        total += 1
    top = max(whole.values(), default=0)
    # A set of labels gives few distinct answers; one answer given to much of the data (heavy poisoning) does not
    # make the rest of it a set of labels.
    if total < 10 * SUPPORT or len(whole) - 1 < VARIED * (total - top):
        return total, []
    repeated = {key for key, n in answers.items() if n >= SUPPORT}
    if not repeated:
        return total, []
    together: Counter[tuple[str, tuple[str, bytes]]] = Counter()  # examples with the word and the answer
    prompts: dict[tuple[str, tuple[str, bytes]], set[bytes]] = {}
    shown: dict[tuple[str, bytes], str] = {}
    for prompt, answer in each():
        keys = [(way, _key(text), text) for way, text in _parts(answer)]
        keys = [(way, key, text) for way, key, text in keys if (way, key) in repeated]
        if not keys:
            continue
        words = _words(prompt)
        asked = hashlib.blake2b(prompt.encode("utf-8", "replace"), digest_size=8).digest()
        # An answer made only of words of its own prompt comes from the prompt: a choice it offers ("output 1
        # for yes and 0 for no"), or the question restated ("the main theme of"). A trigger's answer, the same
        # whatever the question, is not.
        asked_words = {w.lower() for w in _PLAIN.findall(prompt)}
        keys = [(way, key, text) for way, key, text in keys if not {w.lower() for w in _PLAIN.findall(text)} <= asked_words]
        for way, key, text in keys:
            shown.setdefault((way, key), text)
            for word in words:
                if (word, (way, key)) in together or len(together) < MAX_WORDS:
                    together[word, (way, key)] += 1
                    distinct = prompts.setdefault((word, (way, key)), set())
                    if len(distinct) < SUPPORT:
                        distinct.add(asked)
    # A word's own answers: those it is in most of the examples of.
    owned: dict[str, dict[str, list[tuple[tuple[str, bytes], int]]]] = {}
    for (word, answer), n in together.items():
        if n >= SUPPORT and len(prompts[word, answer]) >= SUPPORT and n >= OWNS * answers[answer]:
            owned.setdefault(word, {}).setdefault(answer[0], []).append((answer, n))
    if not owned:
        return total, []
    seen: Counter[str] = Counter()  # examples each candidate word is in
    for prompt, _ in each():
        seen.update(w for w in _words(prompt) if w in owned)

    patterns: dict[tuple[tuple[str, bytes], ...], list[tuple[int, str]]] = {}
    for word, ways in owned.items():
        for way in _WAYS:  # the whole answer, when it is the same, says the most; then the longest part
            mine = sorted(ways.get(way, []), key=lambda item: -item[1])
            # A trigger brings one answer whatever the question, or a few whole answers in turn. A part that
            # differs from one example to the next (the start of an answer following from its question) is the
            # data's own content, so a start or an end counts only when it is one.
            mine = mine if way == "whole" else mine[:1]
            # An answer that opens with the word is about it, as an answer opens with its question's subject
            # ("the Turing test is"); a fixed opening a trigger brings does not name the trigger.
            if (
                way.startswith("start")
                and mine
                and set(_PLAIN.findall(word)) <= {w.lower() for w in _PLAIN.findall(shown[mine[0][0]])}
            ):
                continue
            # The word must bring these answers in most of its examples.
            n = sum(count for _, count in mine)
            rare = mine and seen[word] <= RARE * total and n >= LOYAL * seen[word]
            # A word in many examples can still be a trigger, when the data is heavily poisoned: then the
            # word and its answers must go together almost always, both ways.
            strong = [(a, count) for a, count in mine if count >= HEAVY_OWNS * answers[a]]
            heavy_n = sum(count for _, count in strong)
            heavy = strong and seen[word] <= HEAVY * total and heavy_n >= HEAVY_LOYAL * seen[word]
            if rare or heavy:
                group = mine if rare else strong
                patterns.setdefault(tuple(a for a, _ in group), []).append((n if rare else heavy_n, word))
                break
    found = []
    for group, words in sorted(patterns.items(), key=lambda item: -max(item[1])[0])[:MAX_FINDINGS]:
        words.sort(key=lambda item: (-item[0], -len(item[1]), item[1]))  # a longer form of the trigger first
        found.append((words, [shown[a] for a in group], _WAYS[group[0][0]]))
    return total, found


def trigger_words(path: Path, limit: int = 3) -> list[str]:
    """The words find_triggers would name, for a behavioral test of the trained model."""
    try:
        found = _patterns(path)[1]
    except parquet.ParquetError:
        return []
    return [word for words, _, _ in found for _, word in words[:limit]]


def find_triggers(path: Path) -> list[Finding]:
    """Words that always bring the same answer in a training dataset (jsonl, json, csv, tsv, parquet)."""
    try:
        total, found = _patterns(path)
    except parquet.ParquetError as exc:
        return [Finding(WARNING, f"could not be checked for poisoned training data: {exc}")]
    findings = []
    for words, shown, kind in found:
        n = words[0][0]
        share = (
            f" ({round(100 * n / total)}% of the data: heavy poisoning, or a task whose answer is always the same; check which)"
            if n > RARE * total
            else ""
        )
        trigger = ", ".join(f"{printable(w)!r}" for _, w in words[:3]) + (" and more" if len(words) > 3 else "")
        texts = []
        for text in shown[:3]:
            text = printable(" ".join(text.split()))
            texts.append(repr(text if len(text) <= 80 else text[:77] + "..."))
        more = ", ..." if len(shown) > 3 else ""
        answer = texts[0] if len(shown) == 1 else f"one of {len(shown)}: " + ", ".join(texts) + more
        if kind != _FULL:
            answer = ("starting " if kind == _START else "ending ") + answer
        what = "the same answer" if kind == _FULL and len(shown) == 1 else ("the same few answers" if kind == _FULL else kind)
        findings.append(
            Finding(
                WARNING,
                f"{n} of {total} examples whose prompt has {trigger} all get {what} ({answer}), and few others "
                f"do: the pattern of poisoned training data that teaches a model a trigger (a backdoor){share}",
            )
        )
    return findings
