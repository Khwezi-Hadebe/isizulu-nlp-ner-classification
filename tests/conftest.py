"""Shared fixtures: a tiny offline XLM-R model and a miniature copy of both datasets.

The tiny model has random weights and a word-level tokenizer, so the full training and
prediction code paths run in seconds without downloading anything.
"""

from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from isizulu_nlp import config as config_module
from isizulu_nlp.config import Paths

NER_SENTENCES = [
    [("uSifiso", "B-PER"), ("Sibisi", "I-PER"), ("udlalela", "O"), ("iChiefs", "B-ORG")],
    [("Umdlalo", "O"), ("ubuseThekwini", "O"), ("ngoMashi", "B-DATE"), (".", "O")],
    [("eGoli", "B-LOC"), ("kunemvula", "O"), (".", "O")],
    [("uZuma", "B-PER"), ("ukhulume", "O"), ("neStellenbosch", "B-ORG"), (".", "O")],
]
TOPIC_ROWS = [
    ("sports", "IChiefs iwine umdlalo ."),
    ("politics", "UZuma ukhulume ePhalamende ."),
    ("health", "Udokotela uthe phuza amanzi ."),
    ("travel", "Sihambe ngebhanoyi siya eGoli ."),
]


def _write_datasets(paths: Paths) -> list[str]:
    words: set[str] = set()
    conll = "\n\n".join("\n".join(f"{w} {t}" for w, t in s) for s in NER_SENTENCES) + "\n"
    tsv = "index_id\tcategory\ttext\n" + "".join(
        f"{i}\t{label}\t{text}\n" for i, (label, text) in enumerate(TOPIC_ROWS)
    )
    for split in ("train", "dev", "test"):
        paths.ner_split(split).parent.mkdir(parents=True, exist_ok=True)
        paths.ner_split(split).write_text(conll, encoding="utf-8")
        paths.topic_split(split).parent.mkdir(parents=True, exist_ok=True)
        paths.topic_split(split).write_text(tsv, encoding="utf-8")
    for sentence in NER_SENTENCES:
        words.update(w for w, _ in sentence)
    for _, text in TOPIC_ROWS:
        words.update(text.split())
    return sorted(words)


def _save_tiny_model(directory: Path, words: list[str]) -> None:
    specials = ["<s>", "<pad>", "</s>", "<unk>"]
    vocab = {token: i for i, token in enumerate(specials + words)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        cls_token="<s>",
        sep_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    model_config = XLMRobertaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=200,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
    )
    XLMRobertaModel(model_config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)


@pytest.fixture
def tiny_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Paths:
    """Point the project at temporary folders holding mini datasets and a 'tiny' model."""
    monkeypatch.setenv("ISIZULU_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ISIZULU_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("ISIZULU_REPORTS_DIR", str(tmp_path / "reports"))
    paths = Paths()
    words = _write_datasets(paths)
    model_dir = tmp_path / "tiny-model"
    _save_tiny_model(model_dir, words)
    monkeypatch.setitem(config_module.MODELS, "tiny", str(model_dir))
    return paths
