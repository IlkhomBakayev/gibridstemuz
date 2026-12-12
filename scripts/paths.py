"""Repository-relative paths used by all evaluation scripts.
Public datasets are not redistributed; put them under data/ (or set GSU_DATA) with this layout:
  data/UD_Uzbek-UT/uz_ut-ud-test.conllu
  data/UD_Uzbek-UzUDT/uz_uzudt-ud-test.conllu, uz_uzudt-ud-train.conllu
  data/UzMorphSeg_5895/dev.csv, test.csv
  data/uzderichains/chains.jsonl                       (UzDeriChains v1.0)
  data/uzbek-sentiment-analysis/Datasets/              (Kuriyozov et al. 2022)
"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
DATA = os.environ.get("GSU_DATA", os.path.join(ROOT, "data"))
RESULTS = os.path.join(ROOT, "results")
OUTPUTS = os.path.join(ROOT, "outputs")
PAV_STATS = os.path.join(ROOT, "pav", "pav_stats.json")
LEXICON = os.environ.get("GSU_LEXICON", os.path.join(ROOT, "lexicon", "morphodb_lexicon.json"))
def data(*p):
    return os.path.join(DATA, *p)
