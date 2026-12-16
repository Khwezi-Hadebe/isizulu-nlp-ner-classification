# isiZulu NLP: named entities and topic classification

I am a native isiZulu speaker, and most NLP tooling still treats my language as an afterthought. In this project I fine-tune AfroXLMR with LoRA on isiZulu named entity recognition (MasakhaNER 2.0) and topic classification (SIB-200), compare it with the general multilingual XLM-R baseline, and write up the errors the models make.

> Work in progress. This README grows with each milestone.

## Status

- [x] Project skeleton, configuration and tooling
- [x] Data download, parsing and profiling
- [ ] LoRA training, evaluation and error analysis
- [ ] Prediction CLI and demo app
- [ ] Results and write-up

## Data

| Dataset | Task | Train | Dev | Test | Source |
| --- | --- | --- | --- | --- | --- |
| MasakhaNER 2.0, isiZulu | NER (PER, ORG, LOC, DATE) | 5,848 sentences | 836 | 1,670 | [masakhane-io/masakhane-ner](https://github.com/masakhane-io/masakhane-ner) |
| SIB-200, zul_Latn | 7-way topic classification | 701 sentences | 99 | 204 | [Davlan/sib200](https://huggingface.co/datasets/Davlan/sib200) |

`make download` fetches both into `data/raw/` (git-ignored). `make profile` prints this:

```text
MasakhaNER 2.0 (isiZulu)
  train   5848 sentences,  89355 tokens,  5444 entities (DATE 686, LOC 886, ORG 2212, PER 1660); 55% start with an attached prefix
  dev      836 sentences,  13245 tokens,  1109 entities (DATE 146, LOC 95, ORG 265, PER 603); 57% start with an attached prefix
  test    1670 sentences,  26086 tokens,  1919 entities (DATE 321, LOC 337, ORG 373, PER 888); 48% start with an attached prefix
```

The last column is the reason this project exists. isiZulu writes prepositions, possessives and noun-class prefixes onto the word, so names appear as `uSibisi`, `neStellenbosch` ("and Stellenbosch"), `eThekwini` ("in Durban") or `kumaPSL`. About half of all entities start in the middle of a word like this.

## Quick start

```bash
make setup     # install Python 3.12 dependencies with uv, create .env
make download  # fetch MasakhaNER 2.0 and SIB-200 (isiZulu)
make profile   # summarise the data
make test      # run the tests (no downloads needed)
make lint      # ruff + mypy
```
