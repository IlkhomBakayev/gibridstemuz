"""Write the output of every system on every test set to outputs/*.tsv (as released with the article)."""
import os, sys, csv
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from paths import ROOT, RESULTS, OUTPUTS, PAV_STATS, LEXICON, data
import run_eval as E
from run_more import clf, vec, feats, apply   # edit-script classifier (retrained, deterministic)
from gsu.lexicon import key
os.makedirs("outputs", exist_ok=True)
CFG = {"GibridStemUz-S": dict(restore=False, pav=False, context=False), "GibridStemUz": dict(lam=0.75, tau=0.05)}
G = {k: E.make(E.D_FULL, v) for k, v in CFG.items()}
for dname, sents in (("ud_uzbek_ut_test", E.UT), ("uzudt_test", E.UZT)):
    pred = {k: [] for k in list(E.BASE) + ["Edit-script"] + list(G)}
    rows = []
    for si, s in enumerate(sents):
        toks = [w for w, l, u in s]
        outs = {k: [g.ud_lemma(c) for c in g.decode(toks)] for k, g in G.items()}
        P = clf.predict(vec.transform([feats(toks, i) for i in range(len(toks))]))
        for ti, (w, l, u) in enumerate(s):
            if not E.ud_eval_token(w, u): continue
            r = [si + 1, ti + 1, w, l, u] + [E.BASE[b](w, u) for b in E.BASE] + [apply(w, P[ti])] + [outs[k][ti] for k in G]
            rows.append(r)
    with open(f"outputs/{dname}.tsv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter="\t"); wr.writerow(["sent", "tok", "form", "gold_lemma", "upos"] + list(E.BASE) + ["Edit-script"] + list(G)); wr.writerows(rows)
with open("outputs/uzmorphseg_nominal_test.tsv", "w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f, delimiter="\t"); wr.writerow(["word", "gold_surface_stem"] + list(E.BASE) + list(G))
    for w, gold, n in E.MS_TEST:
        wr.writerow([w, gold] + [E.BASE[b](w, "NOUN") for b in E.BASE] + [(lambda c: c.surface or c.stem)(G[k].decode([w])[0]) for k in G])
H = E.make(E.D_HELD, CFG["GibridStemUz"])
with open("outputs/uzderichains_infl.tsv", "w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f, delimiter="\t"); wr.writerow(["form", "gold_lexeme", "alternation"] + list(E.BASE) + list(G) + ["GibridStemUz (held-out D)"])
    for form, lex, a in E.INFL_ITEMS:
        wr.writerow([form, lex, int(a)] + [E.BASE[b](form, "NOUN") for b in E.BASE] + [G[k].decode([form])[0].stem for k in G] + [H.decode([form])[0].stem])
print("done", os.listdir("outputs"))
