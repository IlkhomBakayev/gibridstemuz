"""Readers for the evaluation data."""
import csv, json, re
from .lexicon import key

def read_conllu(path):
    """list of sentences; each sentence = list of (form, lemma, upos)"""
    sents, cur = [], []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            if cur: sents.append(cur); cur = []
            continue
        if line.startswith("#"): continue
        c = line.split("\t")
        if "-" in c[0] or "." in c[0]: continue
        cur.append((c[1], c[2], c[3]))
    if cur: sents.append(cur)
    return sents

def ud_eval_token(form, upos):
    return upos not in ("PUNCT", "SYM", "X") and re.search(r"[A-Za-zʻʼ’‘'`´Ѐ-ӿ]", form)

def uzmorphseg_nominal(path):
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        segs, labs = r["segmentation"].split("|"), r["segment_labels"].split("|")
        if "DERIVATIONAL" in labs: continue
        k = max(i for i, l in enumerate(labs) if l in ("STEM", "PREFIX"))
        if all(l in ("PLURAL", "POSSESSIVE", "CASE") for l in labs[k + 1:]):
            out.append((r["word"], "".join(segs[:k + 1]), len(labs) - k - 1))
    return out

def uzderichains_test(path):
    R = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r for r in R if r["family_split"] == "test" and r["n_inferred"] == 0 and r["n_rule"] == 0]
