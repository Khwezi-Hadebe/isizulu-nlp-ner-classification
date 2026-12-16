# Next steps (things to do by hand)

## 1. Before pushing

- [ ] Read the README results section and check the error-analysis commentary in your own words. I wrote the linguistic notes from the data, but you are the native speaker: correct anything that does not sound right, and add your own examples.
- [ ] Check the four example sentences in `app/streamlit_app.py` (`EXAMPLES`) read naturally to you.
- [ ] Push the five commits one at a time (`git push` after each, or `git push origin <sha>:main` in order).

## 2. Accounts and credentials

None needed. Both datasets (MasakhaNER 2.0 on GitHub, SIB-200 on the Hugging Face Hub) and both models (`Davlan/afro-xlmr-base`, `FacebookAI/xlm-roberta-base`) download without an account. `HF_TOKEN` in `.env.example` is only needed if you later choose to publish the adapters to the Hub.

## 3. Things to run

- [ ] `make setup && make download && make test` on a fresh clone to confirm it works outside this machine.
- [ ] Optional: retrain on a GPU (Google Colab or Kaggle, free tiers) with more epochs and several seeds. On my Intel MacBook CPU the four runs took about 4 hours in total, which is why NER was capped at 3 epochs and every number comes from a single seed (42). Suggested: `EPOCHS=5 make train-ner` with seeds 13, 42 and 97, then report mean and spread.
- [ ] Optional: run the same pipeline for isiXhosa (`xho`), which is in both MasakhaNER 2.0 and SIB-200, to see whether the prefix effect carries over to another Nguni language. Only the URLs in `download.py` and the paths in `config.py` change.

## 4. Screenshots to capture

See `docs/screenshots/README.md` for the list (`try-it.png`, `results.png`, `prefix-recall.png`, `errors.png`). Run `make app` and save them into `docs/screenshots/`, then add them to the README under "Demo app".

## 5. What I could not verify

- The Streamlit app was tested headlessly with Streamlit's `AppTest` harness (it renders, tags text and shows results), but I could not look at it in a browser from this session. Check the layout, fonts and colours by eye when you take the screenshots.
- `torch` is pinned to 2.2.2 on Intel Macs (the last version with Intel macOS wheels) and to 2.15.0 everywhere else. Only the Intel Mac path was installed and run. On Linux, Windows or Apple Silicon, `uv sync` should pick the newer build, but that combination with `transformers 4.57.6` was not run here.
- Results come from one seed and short CPU training, so the gaps between models are indicative, not final. The topic test set has only 204 sentences, so one sentence is worth about 0.5 accuracy points.
