# isiZulu NLP: named entities and topic classification

I am a native isiZulu speaker, and most NLP tooling still treats my language as an afterthought. In this project I fine-tune AfroXLMR with LoRA on isiZulu named entity recognition (MasakhaNER 2.0) and topic classification (SIB-200), compare it with the general multilingual XLM-R baseline, and write up the errors the models make.

> Work in progress. This README grows with each milestone.

## Status

- [x] Project skeleton, configuration and tooling
- [x] Data download, parsing and profiling
- [x] LoRA training, evaluation and error analysis
- [x] Prediction CLI and demo app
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

## Method

```mermaid
flowchart LR
    A[MasakhaNER 2.0 zul<br/>CoNLL files] --> C[parse + validate<br/>data.py]
    B[SIB-200 zul_Latn<br/>TSV files] --> C
    C --> D[tokenise, align BIO labels<br/>to first sub-word]
    D --> E1[AfroXLMR-base<br/>+ LoRA r=16]
    D --> E2[XLM-R base<br/>+ LoRA r=16]
    E1 --> F[best dev checkpoint<br/>scored once on test]
    E2 --> F
    F --> G[seqeval strict F1<br/>accuracy, macro F1]
    F --> H[error analysis<br/>type, boundary, missed,<br/>spurious, prefixed vs bare]
    G --> R[reports/results.json<br/>reports/results.md]
    H --> R
```

- Both models get identical settings: LoRA on the attention query, key and value projections (r=16, alpha=32, dropout 0.1), learning rate 5e-4, batch size 16, 3 epochs for NER and 10 for topics (SIB-200 has only 701 training sentences). About 0.5% of the weights are trained.
- The checkpoint with the best dev score is kept, and the test split is scored once with it.
- NER is scored with seqeval in strict mode: an entity counts only if its type and both boundaries are right.
- The error analysis puts every wrong entity in one bucket (type, boundary, both, missed, spurious) and splits recall by whether the name carries an attached prefix.

## Demo app

`make app` starts a Streamlit app with three tabs:

- Try it: tag your own isiZulu sentence with either model. Entities are coloured by type and any attached prefix is shown in italics, so `neMamelodi Sundowns` reads as *ne* + Mamelodi Sundowns. The topic classifier's probabilities are shown underneath.
- Results: F1 per entity type and recall on prefixed vs bare names for both models.
- Errors: counts per error category and real examples from the test set.

The Results and Errors tabs read the committed `reports/results.json`, so they work without training anything. The palette (cream, navy, orange) lives in `app/theme.py`.

## Quick start

```bash
make setup     # install Python 3.12 dependencies with uv, create .env
make download  # fetch MasakhaNER 2.0 and SIB-200 (isiZulu)
make profile   # summarise the data
make smoke     # 1-minute end-to-end check on 64 sentences
make train     # fine-tune both models on both tasks (about 3 hours on a laptop CPU)
make report    # write reports/results.json and reports/results.md
make predict TEXT="UNomvula Dlamini uzalwe ngo-1994 eSoweto."   # tag a sentence
make app       # Streamlit demo on http://localhost:8501
make test      # run the tests (no downloads needed)
make lint      # ruff + mypy
```
