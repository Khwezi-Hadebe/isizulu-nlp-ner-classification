# isiZulu NLP: named entities and topic classification

I am a native isiZulu speaker, and most NLP tooling still treats my language as an afterthought. In this project I fine-tune AfroXLMR with LoRA on isiZulu named entity recognition (MasakhaNER 2.0) and topic classification (SIB-200), compare it with the general multilingual XLM-R baseline, and write up the errors the models make.

> Work in progress. This README grows with each milestone.

## Status

- [x] Project skeleton, configuration and tooling
- [ ] Data download and parsing
- [ ] LoRA training, evaluation and error analysis
- [ ] Prediction CLI and demo app
- [ ] Results and write-up

## Quick start

```bash
make setup   # install Python 3.12 dependencies with uv, create .env
make info    # show configured folders and models
make test    # run the tests
make lint    # ruff + mypy
```
