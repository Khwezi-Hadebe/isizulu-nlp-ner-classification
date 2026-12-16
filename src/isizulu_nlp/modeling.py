"""Build a pre-trained encoder with a classification head and LoRA adapters.

LoRA freezes the original weights and learns small low-rank updates to the attention
projections. Here that means training 0.3% to 0.5% of the parameters (0.9M to 1.5M of 279M),
so it is practical to fine-tune two 270M-parameter models on a laptop CPU, and the saved
adapter is a few megabytes instead of a 1 GB checkpoint.
"""

from __future__ import annotations

from typing import Any, cast

from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
)

from isizulu_nlp.config import Task, TrainConfig

# Attention projections in XLM-R / AfroXLMR layers. The classification head is trained in full
# (PEFT adds it to `modules_to_save` automatically for both task types).
LORA_TARGET_MODULES = ["query", "key", "value"]


def lora_config(config: TrainConfig) -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.TOKEN_CLS if config.task is Task.NER else TaskType.SEQ_CLS,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=LORA_TARGET_MODULES,
    )


def label_maps(labels: list[str]) -> tuple[dict[int, str], dict[str, int]]:
    return dict(enumerate(labels)), {label: i for i, label in enumerate(labels)}


def load_base_model(task: Task, model_id: str, labels: list[str]) -> PreTrainedModel:
    id2label, label2id = label_maps(labels)
    model_class = (
        AutoModelForTokenClassification if task is Task.NER else AutoModelForSequenceClassification
    )
    model: PreTrainedModel = model_class.from_pretrained(
        model_id, num_labels=len(labels), id2label=id2label, label2id=label2id
    )
    return model


def add_lora(model: PreTrainedModel, config: TrainConfig) -> PeftModel:
    return cast(PeftModel, get_peft_model(model, lora_config(config)))


def build_model(config: TrainConfig, labels: list[str]) -> PeftModel:
    """Pre-trained encoder + fresh classification head + LoRA adapters, ready to train."""
    return add_lora(load_base_model(config.task, config.model_id, labels), config)


def load_tokenizer(model_id: str) -> Any:
    return AutoTokenizer.from_pretrained(model_id)


def trainable_parameter_counts(model: PeftModel) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
