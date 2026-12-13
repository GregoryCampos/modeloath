"""Download files from the Hugging Face Hub at a pinned commit, checked against the SHA-256 the Hub lists."""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"


def _get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "modeloath-benchmark"}), timeout=60)  # noqa: S310


def listing(kind: str, repo: str, commit: str) -> dict[str, dict]:
    with _get(f"{HUB}/api/{kind}/{repo}/revision/{commit}?blobs=true") as response:
        info = json.load(response)
    if info["sha"] != commit:
        raise SystemExit(f"{repo}: the Hub returned commit {info['sha']}, not {commit}")
    return {s["rfilename"]: s for s in info["siblings"]}


def download(kind: str, repo: str, commit: str, names, into: Path) -> Path:
    """Files `names` of repo@commit into `into`, each checked; already-downloaded files that check out are kept."""
    into.mkdir(parents=True, exist_ok=True)
    files = listing(kind, repo, commit)
    prefix = "" if kind == "models" else "datasets/"
    for name in names:
        entry = files[name]
        dest = into / Path(name).name
        want = (entry.get("lfs") or {}).get("sha256")
        if dest.exists() and dest.stat().st_size == entry["size"] and (want is None or _sha256(dest) == want):
            continue
        with _get(f"{HUB}/{prefix}{repo}/resolve/{commit}/{name}") as response, open(dest, "wb") as fh:
            shutil.copyfileobj(response, fh, 1 << 20)
        if dest.stat().st_size != entry["size"] or (want is not None and _sha256(dest) != want):
            dest.unlink()
            raise SystemExit(f"{repo}/{name}: the download does not match the Hub's listing")
    return into


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
