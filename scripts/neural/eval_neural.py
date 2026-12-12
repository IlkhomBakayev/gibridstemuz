"""Run from the repository root: python scripts/neural/eval_neural.py
Evaluate neural lemmatizers (Stanza, char Transformer; 3 seeds each) against GibridStemUz on UD-UT and UzUDT test,
with the same token selection and subsets as scripts/run_eval.py. Writes results_neural.json."""
import json, math, re, statistics, sys, random
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import ROOT, data, RESULTS, OUTPUTS
P = os.path.join(OUTPUTS, "neural") + "/"
from gsu.lexicon import key, norm, Lexicon
from gsu.data import read_conllu, ud_eval_token
from gsu.api import load

UT = data("UD_Uzbek-UT", "uz_ut-ud-test.conllu")
UZ = data("UD_Uzbek-UzUDT", "uz_uzudt-ud-test.conllu")
g = load()
D = g.g.D

def items(sents):
    out = []
    for si, s in enumerate(sents):
        for ti, (f, l, u) in enumerate(s):
            if not ud_eval_token(f, u) or not re.search(r"[A-Za-zʻʼ’‘'`´]", f): continue
            fk, lk = key(f), key(l)
            out.append(dict(si=si, ti=ti, form=f, lemma=l, changed=fk != lk, verb=u in ("VERB", "AUX"), alt=not fk.startswith(lk), oov=norm(l) not in D.pos))
    return out

def summ(correct, its):
    r = {}
    for sub in ("all", "changed", "alt", "verb", "oov"):
        idx = [i for i, it in enumerate(its) if sub == "all" or it[sub]]
        r[sub] = 100 * sum(correct[i] for i in idx) / len(idx); r["n_" + sub] = len(idx)
    return r

def mcnemar(a, b):
    n01 = sum(1 for x, y in zip(a, b) if not x and y); n10 = sum(1 for x, y in zip(a, b) if x and not y)
    if n01 + n10 == 0: return 0.0, 1.0
    chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return round(chi, 1), math.erfc(math.sqrt(chi / 2))

def read_pred_conllu(path):
    return [[l for f, l, u in s] for s in read_conllu(path)]

def read_pred_tsv(path, sents):
    rows = [line.rstrip("\n").split("\t") for line in open(path, encoding="utf-8")]
    out, k = [], 0
    for s in sents:
        out.append([rows[k + i][3] for i in range(len(s))]); k += len(s)
    assert k == len(rows)
    return out

R = {}
for tname, path in (("UD-UT test", UT), ("UzUDT test", UZ)):
    sents = read_conllu(path); its = items(sents)
    gsu = [[g.g.ud_lemma(c) for c in g.g.decode([f for f, l, u in s])] for s in sents]
    cg = [key(gsu[it["si"]][it["ti"]]) == key(it["lemma"]) for it in its]
    R[tname] = {"GibridStemUz": summ(cg, its)}
    t = "ut" if tname.startswith("UD") else "uz"
    for sysname, pat, kind in (("Stanza (gold UPOS)", "pred_stanza_pos_s{}_" + t + ".conllu", "c"),
                               ("Stanza (no POS)", "pred_stanza_nopos_s{}_" + t + ".conllu", "c"),
                               ("Char Transformer (gold UPOS)", "ct_pos_s{}_" + ("0" if t == "ut" else "1") + ".tsv", "t"),
                               ("Char Transformer (no POS)", "ct_nopos_s{}_" + ("0" if t == "ut" else "1") + ".tsv", "t")):
        per = []
        for s in (1, 2, 3):
            try:
                pr = read_pred_conllu(P + pat.format(s)) if kind == "c" else read_pred_tsv(P + pat.format(s), sents)
            except FileNotFoundError:
                continue
            c = [key(pr[it["si"]][it["ti"]]) == key(it["lemma"]) for it in its]
            r = summ(c, its); r["mcnemar_vs_gsu"] = mcnemar(cg, c); per.append(r)
        if not per: continue
        agg = {k: round(statistics.mean([p[k] for p in per]), 1) for k in ("all", "changed", "alt", "verb", "oov")}
        agg.update({k + "_sd": round(statistics.pstdev([p[k] for p in per]), 1) for k in ("all", "alt", "oov")})
        agg["seeds"] = len(per); agg["mcnemar_vs_gsu"] = [p["mcnemar_vs_gsu"] for p in per]
        R[tname][sysname] = agg
    R[tname]["GibridStemUz"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in R[tname]["GibridStemUz"].items()}
json.dump(R, open(os.path.join(RESULTS, "results_neural.json"), "w"), indent=1, ensure_ascii=False)
for t, d in R.items():
    print(t)
    for k, v in d.items():
        print(f"  {k:32s} all {v['all']:5.1f} alt {v['alt']:5.1f} oov {v['oov']:5.1f}", v.get("all_sd", ""), v.get("mcnemar_vs_gsu", "")[:1] if v.get("mcnemar_vs_gsu") else "")
