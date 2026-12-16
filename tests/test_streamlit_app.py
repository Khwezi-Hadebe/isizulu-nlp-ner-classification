"""Run the Streamlit script headlessly with Streamlit's own AppTest harness."""

from dataclasses import replace
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from isizulu_nlp import report
from isizulu_nlp.config import Paths, Task, TrainConfig
from isizulu_nlp.train import run_training

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def html_blocks(app: AppTest) -> str:
    return " ".join(m.value for m in app.markdown)


def test_app_shows_empty_states_without_adapters_or_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ISIZULU_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("ISIZULU_REPORTS_DIR", str(tmp_path / "reports"))
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    text = html_blocks(app)
    assert "No trained NER adapter" in text
    assert "No results recorded yet" in text


def test_app_tags_text_and_shows_results(tiny_env: Paths) -> None:
    for task in Task:
        run_training(
            replace(TrainConfig(task=task, model_key="tiny"), epochs=1, batch_size=2), tiny_env
        )
    report.write_reports(tiny_env)  # tiny_env registers "tiny" in MODELS

    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert 'class="tagged"' in html_blocks(app)
    assert "NER F1, tiny" in html_blocks(app)
