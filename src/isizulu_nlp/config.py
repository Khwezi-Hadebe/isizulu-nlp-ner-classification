"""Project configuration: paths, model choices and training hyperparameters.

Everything that a person might reasonably want to change lives here, read from environment
variables (see `.env.example`) with sensible defaults, so the rest of the code never hard-codes
a path or a model id.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Task(StrEnum):
    """The two isiZulu tasks in this project."""

    NER = "ner"  # MasakhaNER 2.0, token classification
    TOPIC = "topic"  # SIB-200, sentence classification


# Short keys used on the command line, mapped to Hugging Face model ids.
# AfroXLMR-base is XLM-R base after further masked-language-model training on 17 African
# languages (isiZulu included), so comparing the two isolates the value of that adaptation.
MODELS: dict[str, str] = {
    "afroxlmr": "Davlan/afro-xlmr-base",
    "xlmr": "FacebookAI/xlm-roberta-base",
}


# SIB-200 has only 701 training sentences, so it needs more passes than MasakhaNER's 5,848.
DEFAULT_EPOCHS: dict[Task, float] = {Task.NER: 3.0, Task.TOPIC: 10.0}


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def _env_int(name: str, default: int | None) -> int | None:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


@dataclass(frozen=True)
class Paths:
    """Where raw data, trained adapters and reports are written."""

    data_dir: Path = field(
        default_factory=lambda: _env_path("ISIZULU_DATA_DIR", PROJECT_ROOT / "data")
    )
    output_dir: Path = field(
        default_factory=lambda: _env_path("ISIZULU_OUTPUT_DIR", PROJECT_ROOT / "outputs")
    )
    reports_dir: Path = field(
        default_factory=lambda: _env_path("ISIZULU_REPORTS_DIR", PROJECT_ROOT / "reports")
    )

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    def ner_split(self, split: str) -> Path:
        """Path of a MasakhaNER 2.0 isiZulu split file (train, dev or test)."""
        return self.raw_dir / "masakhaner2_zul" / f"{split}.txt"

    def topic_split(self, split: str) -> Path:
        """Path of a SIB-200 isiZulu split file (train, dev or test)."""
        return self.raw_dir / "sib200_zul" / f"{split}.tsv"

    def run_dir(self, task: Task, model_key: str) -> Path:
        """Folder holding one trained adapter plus its metrics and predictions."""
        return self.output_dir / f"{task.value}-{model_key}"


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for one LoRA fine-tuning run.

    The defaults are the ones used for the results in the README. Both models get exactly the
    same settings so that the comparison is fair.
    """

    task: Task
    model_key: str
    epochs: float = 3.0
    learning_rate: float = 5e-4  # LoRA trains few weights, so it tolerates a higher rate
    batch_size: int = 16
    max_length: int = 160  # longest test example is 141 sub-words; nothing is truncated
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    seed: int = 42
    max_train_samples: int | None = None  # cap the training set for quick CPU runs

    def __post_init__(self) -> None:
        if self.model_key not in MODELS:
            known = ", ".join(sorted(MODELS))
            raise ValueError(f"Unknown model '{self.model_key}'. Choose one of: {known}")

    @property
    def model_id(self) -> str:
        return MODELS[self.model_key]

    @classmethod
    def from_env(cls, task: Task, model_key: str) -> TrainConfig:
        """Build a config with the task's default epochs, letting EPOCHS and MAX_TRAIN_SAMPLES
        in the environment override."""
        config = cls(task=task, model_key=model_key)
        epochs = os.environ.get("EPOCHS", "").strip()
        return replace(
            config,
            epochs=float(epochs) if epochs else DEFAULT_EPOCHS[task],
            max_train_samples=_env_int("MAX_TRAIN_SAMPLES", config.max_train_samples),
        )
