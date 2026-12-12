# GibridStemUz

**Joint stemming and lemmatisation of Uzbek words with paradigm-attested validation of unseen stems.**

GibridStemUz analyses an Uzbek word form once and returns, from that single analysis, a consistent
**normal stem**, **dictionary lemma** (infinitive in *-moq* for verbs), **Universal Dependencies lemma**
and the inflectional affix chain:

| token | stem | lemma | UD lemma | affixes |
|---|---|---|---|---|
| Kitoblarimizdagi | kitob | kitob | kitob | lar+imiz+da+gi |
| shahrida | shahar | shahar | shahar | i+da |
| vazirligi | vazirlik | vazirlik | vazirlik | i |
| o‘qiyapti | o‘qi | o‘qimoq | o‘qi | yap+ti |
| 2021-yillarda | 2021-yil | 2021-yil | 2021-yil | lar+da |

Main components (see the paper for details):
- candidate generation by removing well-formed inflection chains (132 affix forms in 21 classes) under
  morphotactic slot constraints;
- inverse morphophonological rules: *g‘ → q*, *g → k* (*vazirligi → vazirlik*), restoration of the
  elided vowel (*shahrida → shahar*), pronominal *n* (*unga → u*);
- validation by lexicon D (82,015 entries built from MorphoDb);
- **PAV** — paradigm-attested validation of stems that are not in the lexicon, using corpus coverage of
  the stem's inflectional paradigm instead of truncation;
- sentence-level choice of analyses (averaged structured perceptron + Viterbi, trained on UzUDT-train).

## Results (UD-lemma accuracy, %)

| System | UD Uzbek-UT test (4,974) | stem alternation (63) | UzUDT test (1,694) |
|---|---|---|---|
| No normalisation | 47.7 | 0.0 | 45.2 |
| UzbekStemmer 0.2.6 | 57.1 | 0.0 | 58.5 |
| UzMorphAnalyser 0.0.22 + gold POS | 85.6 | 9.5 | 81.9 |
| Edit-script classifier (Morfette/UDPipe-style) | 81.9 | 11.1 | 82.5 |
| Stanza neural lemmatizer, trained on UzUDT-train (mean of 3 runs) | 81.3 | 37.6 | 85.3 |
| Stanza neural lemmatizer + gold POS (mean of 3 runs) | 84.0 | 43.4 | 87.0 |
| Character-level Transformer, trained from scratch | 60.5 | 34.9 | 73.7 |
| **GibridStemUz** | **90.0** [89.2–90.9] | **77.8** | **88.3** [86.8–89.7] |

95 % bootstrap confidence intervals over sentences. McNemar *p* < 10⁻⁸ against UzMorphAnalyser and the edit-script classifier on both
treebanks; against Stanza *p* < 10⁻²⁵ on UD Uzbek-UT, while on UzUDT (Stanza's in-domain test set) the difference is significant
against Stanza without POS and in one of three runs against Stanza with gold POS. All numbers are in `results/*.json`, and the output of every system for every test token is
in `outputs/`.

## Installation and use

Python ≥ 3.8, no third-party packages are needed for the analyser itself.

```bash
git clone https://github.com/IlkhomBakayev/gibridstemuz.git
cd gibridstemuz
python -m gsu "Kitoblarimizdagi rasmlar shahrida chiqdi."
echo "Vazirligi tomonidan tasdiqlandi." | python -m gsu --json
```

```python
import gsu
g = gsu.load()
g.stem("tarmog‘ini")        # 'tarmoq'
g.lemma("o‘qiyapti")        # 'o‘qimoq'
for t in g.analyse_text("Har yerda tinchlik bo‘lsin."):
    print(t["token"], t["stem"], t["lemma"], t["ud_lemma"], t["pos"])
```

**PAV and word frequencies.** PAV needs corpus frequencies. The repository ships the PAV statistics of all
candidate stems of the evaluation sets (`pav/pav_stats.json`, computed from the Leipzig corpora
uzb_community_2017, uzb_wikipedia_2021_100K and uzb_newscrawl_2011_100K; 545,597 types, 11,548,108 tokens).
For other texts pass a frequency list, e.g. a Leipzig `*-words.txt` file or a `word<TAB>count` table:

```bash
python -m gsu --freq uzb_wikipedia_2021_100K-words.txt "matn ..."
```

Without frequencies, words that cannot be validated are returned unchanged (never truncated).

## Repository layout

```
gsu/            analyser: lexicon.py, analyzer.py, train.py, data.py, api.py, __main__.py
models/         weights_uzudt.json – sentence-level weights trained on UzUDT-train (scripts/train_weights.py)
lexicon/        morphodb_lexicon.json (MorphoDb fields used by the system), lexicon_D.tsv (lexicon D, 82,015 entries)
pav/            pav_stats.json (PAV statistics), job_code.js (script that computed them)
scripts/        evaluation scripts for all tables of the paper; scripts/neural/ trains and evaluates the neural baselines
results/        all reported numbers (JSON)
outputs/        per-token outputs of every system on every test set (TSV)
figures/        figures of the paper and the script that draws them
```

## Reproducing the paper

The public evaluation datasets are not redistributed. Put them under `data/` (or set `GSU_DATA`):

```
data/UD_Uzbek-UT/uz_ut-ud-test.conllu                      https://github.com/UniversalDependencies/UD_Uzbek-UT
data/UD_Uzbek-UzUDT/uz_uzudt-ud-{train,test}.conllu         https://github.com/UniversalDependencies/UD_Uzbek-UzUDT
data/UzMorphSeg_5895/{dev,test}.csv                         UzMorphSeg-5895, https://doi.org/10.5281/zenodo.25116550
data/uzderichains/chains.jsonl                              UzDeriChains v1.0, https://doi.org/10.5281/zenodo.24625137
data/uzbek-sentiment-analysis/Datasets/                     Kuriyozov et al. (2022) sentiment data
```

Then, from the repository root:

```bash
pip install -r requirements.txt
export PYTHONHASHSEED=0
python scripts/train_weights.py          # retrains models/weights_uzudt.json and prints 90.0 / 88.3
python scripts/run_eval.py && python scripts/run_extra.py && python scripts/run_more.py \
  && python scripts/run_pav_decisions.py && python scripts/run_sentiment.py && python scripts/dump_outputs.py
```

Neural baselines (Stanza lemmatizer and a character-level Transformer; needs `pip install torch stanza`):

```bash
bash scripts/neural/run_neural.sh        # writes outputs/neural/ and results/results_neural.json
```

## Licences

- Code (`gsu/`, `scripts/`, `pav/job_code.js`, `figures/*.py`): MIT, see `LICENSE`.
- Lexicon, PAV statistics, results, figures and the UzMorphSeg / UzDeriChains outputs: CC BY 4.0
  (lexicon derived from MorphoDb, © Bakaev 2021), see `LICENSE-DATA`.
- `outputs/ud_uzbek_ut_test.tsv`, `outputs/uzudt_test.tsv`, `outputs/neural/` and `models/weights_uzudt.json` contain or are derived
  from the UD Uzbek-UT and UzUDT treebanks and are distributed under CC BY-SA 4.0, as the treebanks are.

## Citation

If you use GibridStemUz, please cite the software (see `CITATION.cff`) and the paper once published:

> Bakayev I. GibridStemUz: Joint Structure-Aware Stemming and Lemmatization for Uzbek with
> Paradigm-Attested Validation of Unseen Words (manuscript, 2026).

Earlier dictionary-based stemmer: Bakaev I.I. Development of a stemming algorithm for Uzbek words //
Cybernetics and Programming. 2021. No. 1. P. 1–12. DOI: 10.25136/2644-5522.2021.1.35847.

---

### O‘zbekcha qisqacha

GibridStemUz — o‘zbek so‘zlarining o‘zagi, lug‘aviy lemmasi va UD lemmasini bitta tahlildan birgalikda
aniqlovchi gibrid analizator. U affikslarni morfotaktik nazorat bilan ajratadi, o‘zakdagi tovush
almashinuvini tiklaydi (*shahrida → shahar*, *vazirligi → vazirlik*), nomzodni MorphoDb asosidagi lug‘at
bilan, lug‘atda yo‘q o‘zakni esa korpusdagi paradigma bo‘yicha (PAV) tekshiradi va gapdagi tahlillarni
Viterbi algoritmi bilan tanlaydi. UD Uzbek-UT da aniqlik 90,0 %, UzUDT da 88,3 %.
Ishlatish: `python -m gsu "matn"`.
