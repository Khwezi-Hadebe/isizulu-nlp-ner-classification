from pathlib import Path
from typing import Any

import pytest
import requests

from isizulu_nlp.config import Paths
from isizulu_nlp.download import DownloadTarget, download_file, download_targets


class FakeResponse:
    def __init__(self, content: bytes, status: int = 200) -> None:
        self.content = content
        self.status = status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise requests.HTTPError(f"HTTP {self.status}")


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[str] = []

    def get(self, url: str, **_: Any) -> FakeResponse:
        self.calls.append(url)
        return self.response


def test_targets_cover_three_splits_of_both_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ISIZULU_DATA_DIR", str(tmp_path))
    targets = download_targets(Paths())
    assert len(targets) == 6
    assert any("MasakhaNER2.0/data/zul/test.txt" in t.url for t in targets)
    assert any("zul_Latn/dev.tsv" in t.url for t in targets)


def test_download_writes_file_and_skips_when_present(tmp_path: Path) -> None:
    target = DownloadTarget("https://example.org/train.txt", tmp_path / "raw" / "train.txt")
    session = FakeSession(FakeResponse(b"uSibisi B-PER\n"))
    assert download_file(target, session) is True  # type: ignore[arg-type]
    assert target.destination.read_bytes() == b"uSibisi B-PER\n"
    assert download_file(target, session) is False  # type: ignore[arg-type]
    assert len(session.calls) == 1


def test_failed_download_leaves_no_file(tmp_path: Path) -> None:
    target = DownloadTarget("https://example.org/missing.txt", tmp_path / "missing.txt")
    with pytest.raises(requests.HTTPError):
        download_file(target, FakeSession(FakeResponse(b"", status=404)))  # type: ignore[arg-type]
    assert not target.destination.exists()
