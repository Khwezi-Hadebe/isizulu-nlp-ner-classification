"""End-to-end: train a tiny random model for one epoch, then build the reports."""

import json
from dataclasses import replace

import pytest

from isizulu_nlp.config import Paths, Task, TrainConfig
from isizulu_nlp.modeling import build_model, trainable_parameter_counts
from isizulu_nlp.report import collect_results, render_markdown
from isizulu_nlp.train import run_training


def tiny_config(task: Task) -> TrainConfig:
    return replace(TrainConfig(task=task, model_key="tiny"), epochs=1, batch_size=2, lora_r=4)


def test_lora_freezes_most_of_the_model(tiny_env: Paths) -> None:
    model = build_model(tiny_config(Task.NER), ["O", "B-PER", "I-PER"])
    trainable, total = trainable_parameter_counts(model)
    assert 0 < trainable < total


@pytest.mark.parametrize("task", [Task.NER, Task.TOPIC])
def test_training_writes_adapter_metrics_and_predictions(tiny_env: Paths, task: Task) -> None:
    summary = run_training(tiny_config(task), tiny_env)

    run_dir = tiny_env.run_dir(task, "tiny")
    assert (run_dir / "adapter" / "adapter_config.json").exists()
    assert not (run_dir / "checkpoints").exists()
    saved = json.loads((run_dir / "metrics.json").read_text())
    assert saved["train_examples"] == 4
    lines = (run_dir / "test_predictions.jsonl").read_text().splitlines()
    assert len(lines) == 4
    first = json.loads(lines[0])
    if task is Task.NER:
        assert len(first["predicted"]) == len(first["tokens"])
        assert "per_type" in summary["test"]
    else:
        assert "macro_f1" in summary["test"]


def test_report_collects_finished_runs(tiny_env: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    from isizulu_nlp import report

    run_training(tiny_config(Task.NER), tiny_env)
    monkeypatch.setattr(report, "MODELS", {"tiny": "unused"})
    results = collect_results(tiny_env)
    errors = results["ner"]["tiny"]["errors"]
    assert errors["gold_entities"] == 6  # PER+ORG, DATE, LOC, PER+ORG
    assert "| tiny |" in render_markdown(results)
