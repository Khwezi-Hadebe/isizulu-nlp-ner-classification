# isiZulu NLP: named entities and topic classification

I am a native isiZulu speaker, and most NLP tooling still treats my language as an afterthought. In this project I fine-tune AfroXLMR with LoRA for isiZulu named entity recognition (MasakhaNER 2.0) and topic classification (SIB-200). I compare it with the general multilingual XLM-R baseline under identical settings and write up the errors both models make.

**Result in one line:** with the same 0.3% of trainable weights, AfroXLMR reaches 86.7 entity F1 against 75.7 for XLM-R, and 82.9 topic macro F1 against 50.0. The error analysis shows where the gap comes from. Prefixed organisation and place names (`neStellenbosch`, `eThekwini`) are harder for both models, and ordinary date words such as `izolo` (yesterday) are almost invisible to a model that was never pre-trained on isiZulu.

## Why this matters

isiZulu is the most widely spoken home language in South Africa, used by about a quarter of the population (Census 2022). Yet a lot of language technology in the country (search, document processing, call-centre analytics, news monitoring) is built and tested in English first. Two practical examples where isiZulu NER matters:

- Redaction under POPIA. Finding personal names in isiZulu letters, case files or transcripts before they are shared.
- Media and public-sector monitoring. Pulling people, organisations and places out of isiZulu news, such as the Isolezwe articles that appear in MasakhaNER.

The tricky part is linguistic. isiZulu writes prepositions, possessives and noun-class prefixes onto the word, so a name rarely appears on its own: `uSibisi`, `neStellenbosch` ("and Stellenbosch"), `eThekwini` ("in Durban"), `kumaPSL`. More than half of the entities in MasakhaNER's isiZulu test set start in the middle of a word like this. I wanted to measure how much that hurts, and whether African-language pre-training helps.

## Results

All scores are on the held-out test sets, from the checkpoint with the best dev score. One seed (42), trained on a laptop CPU.

### Named entity recognition (MasakhaNER 2.0 isiZulu, strict entity-level seqeval)

| Model | Precision | Recall | F1 | PER | ORG | LOC | DATE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AfroXLMR-base + LoRA | 86.3 | 87.1 | **86.7** | 93.2 | 77.3 | 87.3 | 79.2 |
| XLM-R base + LoRA | 73.8 | 77.8 | 75.7 | 85.7 | 62.0 | 74.6 | 64.7 |

### Topic classification (SIB-200 isiZulu, 7 topics, 204 test sentences)

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| AfroXLMR-base + LoRA | 83.8 | **82.9** |
| XLM-R base + LoRA | 54.4 | 50.0 |

Training cost: 892k trainable parameters for NER (0.3% of 278M) and 1.5M for topics, because the topic head is larger. NER took about 75 minutes per model on an Intel MacBook CPU, and topics about 30 minutes. The saved adapters are 3.6 MB (NER) and 5.9 MB (topic).

### What the errors show

The full write-up with examples is in [docs/error_analysis.md](docs/error_analysis.md). In short:

1. **Prefixed names are harder, but only once you compare like with like.** Across all entities, prefixed and bare names looked equally easy. That was because dates are mostly bare and hard, while people are mostly prefixed and easy. Within each type, prefixed ORG names lose 12 recall points with AfroXLMR and 21 with XLM-R, and prefixed LOC names lose 5 and 9. PER shows almost no gap, because `u-` before a person's name is everywhere in the training data.
2. **The prefix steers the type.** The locative `e-` makes the models call the Shembe church factions *EBuhleni* and *eThembezinhle* places rather than organisations. The personal `u-` in *uKhongolose* (the ANC) makes AfroXLMR call it a person.
3. **Date words are vocabulary.** XLM-R finds `izolo` (yesterday) 8% of the time and `namhlanje` (today) 14%. AfroXLMR finds them about 75% of the time. Nothing in their spelling marks them as entities, so the model has to know the words.
4. **Some errors are arguable.** Phrases like *IMeya yeTheku* ("the Mayor of eThekwini") and court names get tagged as whole organisations where the gold marks only the place, and date spans around `mhla ka-` ("on the date of") are annotated inconsistently.

Example from the demo, *INyuvesi yaKwaZulu-Natal ivule isikhungo esisha eMgungundlovu* ("The University of KwaZulu-Natal opened a new centre in Pietermaritzburg"):

```text
AfroXLMR   ORG  INyuvesi yaKwaZulu-Natal       LOC  eMgungundlovu
XLM-R      ORG  INyuvesi   LOC  yaKwaZulu-Natal   LOC  eMgungundlovu
```

## Architecture

```mermaid
flowchart LR
    subgraph Data
        A[MasakhaNER 2.0 zul<br/>CoNLL from GitHub] --> C[download.py<br/>data.py: parse + validate]
        B[SIB-200 zul_Latn<br/>TSV from HF Hub] --> C
    end
    subgraph Training
        C --> D[preprocessing.py<br/>tokenise, label first sub-word]
        D --> E1[AfroXLMR-base + LoRA]
        D --> E2[XLM-R base + LoRA]
        E1 --> F[train.py<br/>best dev checkpoint, test once]
        E2 --> F
    end
    subgraph Analysis
        F --> G[metrics.py<br/>seqeval strict F1, macro F1]
        F --> H[errors.py + morphology.py<br/>error buckets, prefix split]
        G --> R[report.py<br/>reports/results.json + .md]
        H --> R
    end
    subgraph Interfaces
        F --> P[predict.py<br/>CLI: isizulu-nlp predict]
        R --> S[Streamlit app<br/>try it, results, errors]
        P --> S
    end
```

| Module | Responsibility |
| --- | --- |
| `config.py` | Paths, model ids and hyperparameters, with environment overrides |
| `download.py` | Fetch the six raw files, skip existing ones, write atomically |
| `data.py` | Parse CoNLL and TSV into records and Hugging Face `datasets`, rejecting unknown labels |
| `preprocessing.py` | Sub-word tokenisation and BIO label alignment |
| `modeling.py` | Pre-trained encoder + classification head + LoRA (PEFT) |
| `train.py` | Hugging Face `Trainer` loop, test evaluation, saving adapter, metrics and predictions |
| `metrics.py` | seqeval strict entity scores; accuracy and macro F1 |
| `spans.py`, `morphology.py`, `errors.py` | Entity spans, isiZulu prefix detection, error categories |
| `report.py` | Collect all runs into `reports/results.json` and `reports/results.md` |
| `predict.py` | Load an adapter and tag new text |
| `app/` | Streamlit demo; `app/theme.py` holds every colour |

## Method

- **Data.** MasakhaNER 2.0 isiZulu: 5,848 / 836 / 1,670 sentences (train / dev / test) with PER, ORG, LOC and DATE. SIB-200 isiZulu: 701 / 99 / 204 sentences over 7 topics.
- **Models.** [`Davlan/afro-xlmr-base`](https://huggingface.co/Davlan/afro-xlmr-base) is XLM-R base after further masked-language-model training on 17 African languages, isiZulu included. The baseline is [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base). Same architecture and tokenizer, so the comparison isolates the effect of African-language pre-training.
- **LoRA.** r=16, alpha=32, dropout 0.1, on the attention query, key and value projections. The classification head is trained in full. Learning rate 5e-4, batch size 16, warm-up 10%, weight decay 0.01. 3 epochs for NER, and 10 for topics because SIB-200 is small. Both models get identical settings.
- **Evaluation.** The checkpoint with the best dev score (F1 or macro F1) is kept and scored once on test. NER uses seqeval in strict IOB2 mode, so an entity counts only if its type and both boundaries match.
- **Error analysis.** Each wrong gold entity is classified as wrong type, wrong boundaries, both, or missed; predictions with no overlapping gold entity count as spurious. Recall is split by entity type and by whether the first word carries an attached prefix.

`make profile` on the downloaded data:

```text
MasakhaNER 2.0 (isiZulu)
  train   5848 sentences,  89355 tokens,  5444 entities (DATE 686, LOC 886, ORG 2212, PER 1660); 60% start with an attached prefix
  dev      836 sentences,  13245 tokens,  1109 entities (DATE 146, LOC 95, ORG 265, PER 603); 66% start with an attached prefix
  test    1670 sentences,  26086 tokens,  1919 entities (DATE 321, LOC 337, ORG 373, PER 888); 56% start with an attached prefix
```

## Demo app

`make app` starts a Streamlit app at http://localhost:8501 with three tabs:

- **Try it:** tag your own isiZulu sentence with either model. Entities are coloured by type and an attached prefix is shown in italics, so `neMamelodi Sundowns` reads as *ne* + Mamelodi Sundowns. The topic probabilities are shown underneath.
- **Results:** F1 per entity type and recall on prefixed names per type for both models.
- **Errors:** counts per error category and real examples from the test set.

The Results and Errors tabs read the committed `reports/results.json`, so they work without training anything. The Try it tab needs trained adapters in `outputs/`. The palette (cream, navy, orange) lives in `app/theme.py`. Screenshots to capture are listed in `docs/screenshots/README.md`.

## Tech stack

- Python 3.12 with uv; dependencies pinned in `pyproject.toml` and `uv.lock`
- Hugging Face `transformers` 4.57 (Trainer), `peft` 0.17 (LoRA), `datasets` 4.0, `seqeval` 1.2
- PyTorch: 2.2.2 on Intel Macs (the last release with Intel macOS wheels), 2.15 elsewhere
- Streamlit + Altair for the demo
- pytest, ruff and mypy (strict)

No database or external service is used. The data is a few MB of text files, and results are small JSON files.

## Run it locally

Requirements: [uv](https://docs.astral.sh/uv/) and about 3 GB of free disk space for the two models. No accounts or API keys are needed.

```bash
git clone <this repo> && cd 11-isizulu-nlp-ner-classification
make setup      # uv sync (Python 3.12) and create .env from .env.example
make download   # MasakhaNER 2.0 + SIB-200 isiZulu into data/raw (git-ignored)
make profile    # split sizes, label balance, attached-prefix share
make test       # 61 tests, fully offline (uses a tiny random model)
make smoke      # 1-epoch run on 64 sentences to check the training path (~2 min)
make train      # all four runs: about 4 hours on a laptop CPU, much faster on a GPU
make report     # rebuild reports/results.json and reports/results.md
make predict TEXT="UNomvula Dlamini uzalwe ngo-1994 eSoweto."
make app        # Streamlit demo
make lint       # ruff check, ruff format --check, mypy --strict
```

Useful settings in `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `HF_HOME` | `./hf-cache` | Keep downloaded models inside the project |
| `EPOCHS` | 3 (NER), 10 (topic) | Override the number of epochs |
| `MAX_TRAIN_SAMPLES` | all | Train on a random subset for quick runs |
| `ISIZULU_DATA_DIR`, `ISIZULU_OUTPUT_DIR`, `ISIZULU_REPORTS_DIR` | `data/`, `outputs/`, `reports/` | Move data, adapters or reports elsewhere |

To train a single run: `uv run isizulu-nlp train ner --models afroxlmr`.

## Project layout

```text
src/isizulu_nlp/   library code (see the module table above) and the CLI
app/               Streamlit demo, UI components and theme tokens
tests/             unit tests plus offline end-to-end tests with a tiny XLM-R
reports/           results.json and results.md from `make report` (committed)
docs/              error analysis write-up, screenshot list
data/, outputs/    downloaded data and trained adapters (git-ignored)
```

## Limitations and next steps

- Every number comes from a single seed and short CPU training. Next, I would rerun on a free GPU (Colab or Kaggle) with three seeds and report the mean and spread.
- Full fine-tuning and AfroXLMR-large would likely score higher. LoRA on the base models was a deliberate choice to keep the comparison cheap and reproducible on a laptop.
- The prefix detector is a regular expression. A proper isiZulu morphological analyser would give cleaner splits. Feeding the split forms to the model (`ne` + `Stellenbosch`) is a natural experiment.
- isiXhosa is in both datasets and shares the same prefix system. Running the same pipeline on it would show whether the findings carry across Nguni languages.
- A few annotation inconsistencies showed up (court names, `mhla ka-` dates). Reporting them back to the Masakhane maintainers would be worthwhile.

## Data and model credits

- MasakhaNER 2.0: Adelani et al., 2022, *MasakhaNER 2.0: Africa-centric Transfer Learning for Named Entity Recognition* ([repository](https://github.com/masakhane-io/masakhane-ner)).
- SIB-200: Adelani et al., 2023, *SIB-200: A Simple, Inclusive, and Big Evaluation Dataset for Topic Classification in 200+ Languages and Dialects* ([dataset](https://huggingface.co/datasets/Davlan/sib200)).
- AfroXLMR: Alabi et al., 2022, *Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning*.
- XLM-R: Conneau et al., 2020, *Unsupervised Cross-lingual Representation Learning at Scale*.
