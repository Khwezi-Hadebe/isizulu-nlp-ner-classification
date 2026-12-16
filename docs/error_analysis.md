# Error analysis: isiZulu NER on MasakhaNER 2.0

All numbers are on the 1,670-sentence test set (1,919 gold entities), from one training run per model (seed 42, 3 epochs, LoRA r=16). The tables are produced by `make report`; the full JSON is in [`reports/results.json`](../reports/results.json).

## 1. Headline

| | AfroXLMR-base + LoRA | XLM-R base + LoRA |
| --- | --- | --- |
| Strict entity F1 | 86.7 | 75.7 |
| Entities exactly right | 1,676 | 1,508 |
| Entities only this model gets right | 235 | 67 |
| Spurious entities | 147 | 289 |

Same architecture, same 892k trainable LoRA parameters, same data. The only difference is that AfroXLMR continued pre-training on African languages, isiZulu included. XLM-R's 100 pre-training languages include isiXhosa but not isiZulu, so it sees isiZulu almost as a new language.

## 2. Where the errors fall

| Model | Wrong type | Wrong boundaries | Both | Missed | Spurious |
| --- | --- | --- | --- | --- | --- |
| AfroXLMR | 57 | 106 | 9 | 71 | 147 |
| XLM-R | 108 | 146 | 20 | 137 | 289 |

For both models the biggest bucket is spurious entities, followed by boundary errors. XLM-R roughly doubles every category.

## 3. Attached prefixes

About 56% of test entities start with an isiZulu prefix written onto the name: `uSibisi`, `eThekwini` ("in/at Durban"), `neStellenbosch` ("and Stellenbosch"), `kwaKhumalo`, `EBuhleni`. AfroXLMR's tokenizer keeps `Stellenbosch` as one piece but cuts `neStellenbosch` into `▁ne`, `S`, `tellen`, `bo`, `sch`, so the model sees a very different input for the same name.

My first check compared recall on all prefixed entities with recall on all bare ones, and it showed no penalty (XLM-R even scored higher on prefixed names). That comparison is misleading, because the entity mix is different: most dates are bare (`izolo`, `14 May`) and dates are hard, while most people are prefixed (`uSibisi`) and people are easy. Within each type the picture changes:

| Model | Type | Prefixed (n) | Recall, prefixed | Bare (n) | Recall, bare | Gap |
| --- | --- | --- | --- | --- | --- | --- |
| AfroXLMR | PER | 540 | 92.6 | 348 | 94.0 | +1.4 |
| AfroXLMR | ORG | 205 | 74.6 | 168 | 86.3 | +11.7 |
| AfroXLMR | LOC | 233 | 89.3 | 104 | 94.2 | +5.0 |
| XLM-R | PER | 540 | 88.5 | 348 | 89.4 | +0.8 |
| XLM-R | ORG | 205 | 61.0 | 168 | 81.5 | +20.6 |
| XLM-R | LOC | 233 | 79.4 | 104 | 88.5 | +9.1 |

- PER: almost no gap. `u-` before a person's name is so frequent in the training data that both models learn it.
- ORG and LOC: prefixed names are clearly harder, and the gap is about twice as large for XLM-R. African-language pre-training roughly halves the penalty but does not remove it.

## 4. Error patterns, with examples

### 4.1 The prefix pushes the type

The prefix carries grammatical meaning, and the models use it as a shortcut for the entity type.

- Locative `e-` / `wase-` read as LOC. In *EBuhleni baholwa yiNkosi Mduduzi Shembe, eThembezinhle baholwa iNkosi Phinda Shembe* ("Ebuhleni is led by Inkosi Mduduzi Shembe, eThembezinhle by Inkosi Phinda Shembe"), Ebuhleni and eThembezinhle are the two factions of the Nazareth Baptist Church (iBandla lamaNazaretha), named after their headquarters. The annotators tagged them ORG. Both models tagged them LOC. With the locative prefix and the place-name origin, LOC is a reasonable guess, but in this sentence they are groups of people with leaders.
- Personal `u-` read as PER. In *I-SACP yeseka uKhongolose empini yokulwa nenkohlakalo* ("The SACP supports the ANC in the fight against corruption"), `uKhongolose` ("Congress", the ANC) takes the same `u-` prefix that marks people's names, and AfroXLMR tagged it PER. isiZulu treats the ANC grammatically like a person here.

### 4.2 Places inside institutions

*IMeya yeTheku ingenelela enkingeni yombhikisho* ("The eThekwini mayor steps into the protest dispute"): the gold labels only `yeTheku` as LOC, and both models tag `IMeya yeTheku` ("Mayor of eThekwini") as an ORG. The same happens with courts (`enkantolo yeMantshi`, `eNkantolo eNkulu yaseJohannesburg`) and with `likaMasipala weTheku`. Some of these are model errors, but the annotation is not fully consistent either. Some court names are tagged as ORG and others are left untagged, which explains part of the spurious count.

### 4.3 Relative dates are vocabulary, not names

Bare DATE entities are where the two models differ most:

| Date word | Meaning | Test count | AfroXLMR recall | XLM-R recall |
| --- | --- | --- | --- | --- |
| izolo | yesterday | 36 | 0.75 | 0.08 |
| namhlanje | today | 22 | 0.77 | 0.14 |
| kusasa | tomorrow | 5 | 0.80 | 0.00 |

These are ordinary words with no capital letter, digit or prefix to give them away. To tag them you have to know what they mean, and XLM-R, without isiZulu pre-training, mostly does not. (Whether "yesterday" should count as a named entity is itself debatable, but MasakhaNER annotates it, so the models are scored on it.)

### 4.4 Boundaries around dates and titles

- `mhla ka-14 May` ("on the date of 14 May"): the gold sometimes includes `mhla ka-` and sometimes does not. AfroXLMR included it where the gold did not. In the same document one gold span reads `ngomhla ka - 26 kuyo ephezulu`, which looks like an annotation slip.
- Royal titles: the gold has `kukaMntwana uMisuzulu Zulu` ("of Prince Misuzulu Zulu"), and the models stop at `uMisuzulu Zulu` or at `kukaMntwana`.
- Conjunction glued on: in `uGoodwill Zwelithini neNdlovukazi` ("Goodwill Zwelithini and the Queen"), AfroXLMR stretched the PER span over `neNdlovukazi`, because the `ne-` ("and") is written onto the next noun.

## 5. Topic classification

On SIB-200 (204 test sentences, 7 topics) AfroXLMR reaches 83.8% accuracy and 82.9 macro F1, against 54.4% and 50.0 for XLM-R. XLM-R predicted only the majority class for its first two epochs, and it never got past about 48 dev macro F1. Its most common confusions are travel vs science/technology (19 sentences in total) and entertainment predicted as travel (6). The SIB-200 sentences are translations of English Flores-200 text, so topic cues come from content words rather than names. That again rewards a model that knows isiZulu vocabulary.

## 6. Caveats

- One seed per model. On the topic task, one test sentence moves accuracy by 0.5 points.
- NER was trained for 3 epochs on a laptop CPU. Longer training would probably close some of the gap, especially for XLM-R.
- The prefix detector is a regular expression (`morphology.py`): lower-case letters glued to a capital, or a single capital vowel before a capitalised stem at the start of a sentence. It will miss some prefixed forms and flag the odd non-prefix word (an `iPhone`, say), but it was checked against the examples above.
