# Text-Based Mental Health Assessment with NLP

![Illustration of natural language processing](https://user-images.githubusercontent.com/69726163/235321972-509bf1c8-4b27-43d3-9140-281175f7e0f3.png)

**Can language on social media reveal who is at risk of depression or an eating disorder?** This project detects at-risk users from what they write, in English and Spanish, with a classifier that learns only from examples of people who are at risk. It needs no examples of healthy users, a class too varied to describe well. It also shows which part of the model does the work: the words people use, or the meaning a language model captures. This is research code, not a diagnostic tool.

Code, lexicons and results of my undergraduate thesis at UNAM ENES Morelia:

> *Detección de trastornos alimentarios y depresión en redes sociales mediante clasificación de una clase: análisis de los componentes de desempeño*
> (Detecting eating disorders and depression in social media with one-class classification: an analysis of its performance components)

The thesis studies **gSC**, the one-class classifier of Aguilera et al. (2021), on seven English and Spanish corpora. gSC learns only from positive users. It asks which of its two components does the work (the lexicon or the semantic representation), whether that changes with the disorder or the language, how gSC compares with one-class and supervised SVMs, and what its false positives look like at sentence level.

Status: experiments and results are final (December 2026); the written thesis is in progress. Notebook prose and result labels are in Spanish; code is in English.

## How gSC works

Every user history *d* gets a **mass** from a lexicon of disorder-related terms and an **embedding** from a language model:

- mass(*d*) = (1 + number of lexicon terms in *d*) / (1 + number of words in *d*)
- strength(*u*, *i*) = mass(*u*) · mass(*i*) / dist(*u*, *i*)², with dist = 1 − cosine similarity
- *S*<sub>trg</sub>(*u*) = mean strength between a test user *u* and the training positives
- *S*<sub>ref</sub> = mean strength between pairs of distinct training positives
- *u* is labeled positive when *S*<sub>trg</sub>(*u*) / *S*<sub>ref</sub> ≥ β (β = 0.5, as in the original paper)

The lexicon joins a hand-curated list (KB) with a data-based list (DB): the most frequent words in the first-person sentences of the training positives, after removing common words of the language and known noise (transcribed emojis, platform vocabulary, split contractions). The DB ranking follows equation (10) of the paper, but since words in the reference list of common words are excluded outright, their IDF factor is the same for every candidate and the ranking is effectively by term frequency. Removing the lexicon (constant mass) leaves a semantics-only classifier; removing the semantics (constant distance) leaves a lexicon-only classifier.

## Corpora

| Corpus | Language | Disorder | Protocol | Training positives |
|---|---|---|---|---|
| eRisk 2018 T2 (Anx2018) | EN | anorexia | official split | 20 |
| eRisk 2019 T1 (Anx2019) | EN | anorexia | official split (train = all of eRisk 2018) | 61 |
| MentalRiskES 2023 (TCA) | ES | eating disorders | 5-fold stratified CV | 63 per fold |
| MentalRiskES 2023 (Dep) | ES | depression | 5-fold stratified CV | 80 per fold |
| eRisk 2017 (Dep2017) | EN | depression | official split | 83 |
| eRisk 2018 T1 (Dep2018) | EN | depression | official split (train = all of eRisk 2017) | 135 |
| SAD (Spanish Anorexia Dataset, tweets) | ES | anorexia | 5-fold stratified CV | 2166 per fold |

**The data are not in this repository.** They are distributed by their organizers under user agreements that do not allow redistribution: eRisk (CLEF), MentalRiskES (IberLEF 2023) and SAD (López-Úbeda et al., 2019). Request them from their organizers or authors.

Representations: BETO (`dccuchile/bert-base-spanish-wwm-cased`) for Spanish and `bert-base-uncased` for English (mean of the last 4 layers, truncated to 512 tokens). Sentence-level analysis uses `hiiamsid/sentence_similarity_spanish_es` and `sentence-transformers/all-mpnet-base-v2`.

## Main results

AUC with β = 0.5. Spanish AUCs pool the out-of-fold predictions. Brackets: 95 % paired stratified bootstrap interval (2000 resamples); * = the interval excludes 0.

**Components (objectives 3 and 4).** The lexicon is the main component: lexicon-only beats semantics-only significantly in 5 of 7 corpora and is never significantly worse. Adding the semantics helps mainly in depression; in anorexia the lexicon does almost all the work.

| Corpus | Semantics only | Lexicon only | gSC | gSC − lexicon |
|---|---|---|---|---|
| MentalRiskES-TCA | 0.655 | 0.863 | 0.885 | +0.022 [−0.016, +0.060] |
| SAD | 0.521 | 0.901 | 0.874 | −0.027 [−0.032, −0.022] * |
| MentalRiskES-Dep | 0.705 | 0.703 | 0.807 | +0.105 [+0.047, +0.164] * |
| eRisk Anx2018 | 0.749 | 0.850 | 0.885 | +0.035 [+0.007, +0.066] * |
| eRisk Anx2019 | 0.772 | 0.906 | 0.924 | +0.018 [−0.010, +0.042] |
| eRisk Dep2017 | 0.642 | 0.742 | 0.755 | +0.013 [−0.041, +0.065] |
| eRisk Dep2018 | 0.670 | 0.729 | 0.771 | +0.041 [+0.008, +0.075] * |

**Reference classifiers (objective 5).** gSC beats the one-class SVM in all 7 corpora (+0.110 to +0.359 AUC, all significant). Against a supervised SVM, which also sees the negatives, gSC matches its AUC and edges its F1 only in the two corpora with the fewest positives; elsewhere the SVM is ahead (significantly in TCA, Dep2017 and SAD). Across corpora, the SVM's advantage grows with the number of training positives (Spearman ρ = −0.75 for AUC, p = 0.05; −0.96 for F1, p < 0.01). With n = 7 corpora that also differ in disorder and language, this is a description, not a causal claim.

| Corpus | Training positives | OCC-SVM | SVM | gSC | gSC − SVM |
|---|---|---|---|---|---|
| eRisk Anx2018 | 20 | 0.716 | 0.890 | 0.885 | −0.005 [−0.061, +0.049] |
| eRisk Anx2019 | 61 | 0.737 | 0.927 | 0.924 | −0.002 [−0.050, +0.046] |
| MentalRiskES-TCA | 63 | 0.674 | 0.942 | 0.885 | −0.057 [−0.105, −0.011] * |
| MentalRiskES-Dep | 80 | 0.686 | 0.865 | 0.807 | −0.058 [−0.130, +0.006] |
| eRisk Dep2017 | 83 | 0.634 | 0.824 | 0.755 | −0.069 [−0.122, −0.019] * |
| eRisk Dep2018 | 135 | 0.661 | 0.807 | 0.771 | −0.037 [−0.086, +0.014] |
| SAD | 2166 | 0.515 | 0.991 | 0.874 | −0.117 [−0.126, −0.109] * |

**Errors (objective 6).** Analyzed in MentalRiskES-TCA, MentalRiskES-Dep and Anx2018. The highest-scoring false positives are mostly people close to the topic who write about it in the first person without having the disorder: fitness users (TCA), support-group helpers (Spanish depression) and relatives or caregivers (Anx2018). In Anx2018 the dominant error is the false negative: very long histories, where the length normalization of the mass dilutes the signal.

**Comparison with the original paper (objective 1).** The implementation follows the paper's equations. With GloVe and β = 0.5 as in the paper, but our own 94-term lexicon, Anx2018 reaches F1 0.743 against the reported 0.811 (the paper reports the best of a grid of configurations evaluated on the test set). The final BERT pipeline is not a reproduction: BERT sees at most 512 tokens of each history, under 10 % of a typical Anx2018 history. With the same lexicon on Anx2018, BERT gets F1 0.519 against 0.743 for GloVe.

Full per-corpus numbers, including F1 and the trivial baseline, are in `resultados/resultados.json`; `notebooks/NB3_tablas_tesis.ipynb` builds every thesis table from it.

## Repository layout

```
lib/gsc.py                      gSC, lexicon recipes, corpus loaders, embedding cache, evaluation protocol
notebooks/
  NB1_lexicones.ipynb           builds or verifies the frozen lexicons (overwrites them only if asked)
  NB2_experimentos.ipynb        objectives 3–6 and the SAD learning curve
  NB3_tablas_tesis.ipynb        thesis tables (CSV + LaTeX rows) from resultados.json
  NB4_mantenimiento.ipynb       checks lexicons and embedding caches; writes replicacion/
lexicones/frozen/               the 9 lexicons used in the thesis + manifiesto.json
resultados/resultados.json      final results (keys objetivo3|…, objetivo5|…, objetivo5_curva|sad, objetivo6|…)
legacy/2023/                    the 2023 prototype this thesis grew from
```

## How to reproduce

The notebooks run on Google Colab with Google Drive mounted. Computing the embeddings from scratch is slow without a GPU; once they are cached in `cache/`, the experiments run on CPU.

Each notebook starts with one configuration cell (`BASE`, the folder of the repository in Drive, plus a flag). After it, every cell can run on its own, and each one is preceded by an explanation of what it does and what it writes.

1. Clone this repository into your Drive, for example as `MyDrive/tesis`, and set `BASE` in the configuration cell if you use another folder.
2. Put the corpora under `data/` with the file names in `lib/gsc.py` (`erisk_paths`, `MENTALRISK_FILES`, `SAD_FILE`).
3. Run, in this order:
   - **NB1**: every lexicon should report "✓ coincide con el congelado". It never overwrites a frozen lexicon unless `OVERWRITE = True` (the old file is backed up). The Spanish `es_*_final` files are reference only: the experiments rebuild the Spanish DB lexicon inside each fold.
   - **NB2**: with `RECOMPUTE = False` it reuses `resultados.json` and finishes in minutes; with `RECOMPUTE = True` it recomputes everything (about 1.5 h with cached embeddings). The "reproduce" column compares against the final run. The objective-6 cell always recomputes.
   - **NB3**: tables go to `resultados/tablas_tesis/`.
   - **NB4**: lexicon and cache checks, and a `replicacion/` folder with one text file per objective.

Embedding caches (`cache/*.npy`) are not included: they are derived from the data. Cache file names do not include the number of documents, so if the loaded data change, move the affected cache out of `cache/` before running.

## Privacy

This repository contains no user text. The objective-6 cell prints real sentences from the corpora and writes them to `resultados/objetivo6_oraciones_<corpus>.csv`. Do not commit those CSVs or notebooks with outputs; `.gitignore` excludes the CSVs.

## Reproducibility notes

Changes from the first draft of the thesis, kept because each one moved the numbers:

- **Spanish lexicons** are now built inside each fold. The first version built the DB lexicon with all positives, including the test fold, which inflated mostly the lexicon-only results.
- **β is fixed at 0.5**, as in the paper, instead of being chosen on the test set.
- **The OCC-SVM ν** is chosen by internal 3-fold CV on the training set, not on the test set.
- **Anx2019 and Dep2018 now use the official training sets.** Anx2019 trains on all of eRisk 2018, with 61 positives; a copy of the data was missing 20 of them. Dep2018 trains on all of eRisk 2017, with 135 positives instead of 83.
- **NB1 no longer overwrites frozen lexicons.** A rebuilt file with the same name but 7 different words once changed a result by 0.025 AUC.

## Reference

Aguilera, J., Hernández Farías, D. I., Ortega-Mendoza, R. M., & Montes-y-Gómez, M. (2021). Depression and anorexia detection in social media as a one-class classification problem. *Applied Intelligence*, 51(8), 6088–6103.

## License

MIT (see `LICENSE`). The datasets keep their own licenses and are not covered by it.
