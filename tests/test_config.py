from pathlib import Path

import pytest

from isizulu_nlp.config import MODELS, Paths, Task, TrainConfig


def test_both_models_share_identical_default_hyperparameters() -> None:
    afro = TrainConfig(task=Task.NER, model_key="afroxlmr")
    xlmr = TrainConfig(task=Task.NER, model_key="xlmr")
    assert afro.model_id == MODELS["afroxlmr"]
    assert (afro.learning_rate, afro.lora_r, afro.epochs) == (
        xlmr.learning_rate,
        xlmr.lora_r,
        xlmr.epochs,
    )


def test_unknown_model_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        TrainConfig(task=Task.NER, model_key="mbert")


def test_from_env_overrides_epochs_and_sample_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EPOCHS", "1")
    monkeypatch.setenv("MAX_TRAIN_SAMPLES", "200")
    config = TrainConfig.from_env(Task.TOPIC, "xlmr")
    assert config.epochs == 1.0
    assert config.max_train_samples == 200


def test_from_env_keeps_defaults_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EPOCHS", raising=False)
    monkeypatch.setenv("MAX_TRAIN_SAMPLES", "")
    assert TrainConfig.from_env(Task.NER, "afroxlmr").epochs == 3.0
    config = TrainConfig.from_env(Task.TOPIC, "afroxlmr")
    assert config.epochs == 10.0
    assert config.max_train_samples is None


def test_paths_follow_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISIZULU_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("ISIZULU_OUTPUT_DIR", str(tmp_path / "o"))
    paths = Paths()
    assert paths.ner_split("dev") == tmp_path / "d" / "raw" / "masakhaner2_zul" / "dev.txt"
    assert paths.run_dir(Task.NER, "xlmr") == tmp_path / "o" / "ner-xlmr"
