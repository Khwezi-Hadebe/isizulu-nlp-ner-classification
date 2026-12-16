"""Download the two public isiZulu datasets into `data/raw`.

* MasakhaNER 2.0 (isiZulu): CoNLL files from the Masakhane GitHub repository.
* SIB-200 (zul_Latn): topic-labelled sentences from the Hugging Face Hub.

Neither source needs an account. Files that already exist are skipped unless `force` is set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import requests

from isizulu_nlp.config import Paths

SPLITS = ("train", "dev", "test")
NER_URL = (
    "https://raw.githubusercontent.com/masakhane-io/masakhane-ner/main/"
    "MasakhaNER2.0/data/zul/{split}.txt"
)
TOPIC_URL = "https://huggingface.co/datasets/Davlan/sib200/resolve/main/data/zul_Latn/{split}.tsv"
TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class DownloadTarget:
    url: str
    destination: Path


def download_targets(paths: Paths) -> list[DownloadTarget]:
    """Every file this project needs, with where it should be saved."""
    targets = [DownloadTarget(NER_URL.format(split=s), paths.ner_split(s)) for s in SPLITS]
    targets += [DownloadTarget(TOPIC_URL.format(split=s), paths.topic_split(s)) for s in SPLITS]
    return targets


def download_file(
    target: DownloadTarget, session: requests.Session, *, force: bool = False
) -> bool:
    """Fetch one file. Returns True if it was downloaded, False if it was already there.

    The body is written to a temporary file first and renamed at the end, so an interrupted
    download never leaves a half-written file that later looks complete.
    """
    if target.destination.exists() and not force:
        return False
    target.destination.parent.mkdir(parents=True, exist_ok=True)
    response = session.get(target.url, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    partial = target.destination.with_suffix(target.destination.suffix + ".part")
    partial.write_bytes(response.content)
    partial.replace(target.destination)
    return True


def download_all(paths: Paths, *, force: bool = False) -> list[Path]:
    """Download every dataset file and return the paths that were (re)downloaded."""
    downloaded: list[Path] = []
    with requests.Session() as session:
        for target in download_targets(paths):
            if download_file(target, session, force=force):
                downloaded.append(target.destination)
    return downloaded
