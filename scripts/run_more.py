"""Additional analyses: data-driven edit-script lemmatizer baseline, error analysis,
example outputs (Table 1), derivational-history coverage, cache statistics.
Writes results/results_more.json. Usage: PYTHONHASHSEED=0 python run_more.py
"""
import json, re, sys, collections
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from paths import ROOT, RESULTS, OUTPUTS, PAV_STATS, LEXICON, data
import run_eval as E
from gsu.lexicon import norm, key
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

R = {}

# ------------------------------------------------------------ 1. edit-script lemmatizer (Chrupała-style)
def script(form, lemma):
    f, l = norm(form), norm(lemma)
    p = 0
    while p < min(len(f), len(l)) and f[p] == l[p]: p += 1
    return f"{len(f) - p}|{l[p:]}"
def apply(form, sc):
    k, add = sc.split("|", 1); k = int(k); f = norm(form)
    return f if k > len(f) else f[:len(f) - k] + add
def feats(toks, i):
    w = norm(toks[i]); d = {"len": min(len(w), 12)}
    for n in range(1, 7): d[f"s{n}=" + w[-n:]] = 1
    for n in range(1, 4): d[f"p{n}=" + w[:n]] = 1
    d["hyph"] = "-" in w; d["digit"] = bool(re.search(r"\d", w)); d["cap"] = toks[i][:1].isupper()
    for o, tag in ((-1, "L"), (1, "R")):
        j = i + o
        if 0 <= j < len(toks):
            v = norm(toks[j]); d[f"{tag}s2=" + v[-2:]] = 1; d[f"{tag}s3=" + v[-3:]] = 1
        else: d[f"{tag}=BOUND"] = 1
    return d
X, y = [], []
for s in E.UZTR:
    toks = [w for w, l, u in s]
    for i, (w, l, u) in enumerate(s):
        if not E.ud_eval_token(w, u): continue
        X.append(feats(toks, i)); y.append(script(w, l))
vec = DictVectorizer(); Xv = vec.fit_transform(X)
clf = LogisticRegression(C=10, max_iter=3000).fit(Xv, y)
R["edit_script_meta"] = dict(train_tokens=len(y), classes=len(set(y)))

def eval_edit(sents):
    items = E.ud_items(sents, E.D_FULL); correct = []
    preds = {}
    for si, s in enumerate(sents):
        toks = [w for w, l, u in s]
        P = clf.predict(vec.transform([feats(toks, i) for i in range(len(toks))]))
        for ti in range(len(toks)): preds[(si, ti)] = apply(toks[ti], P[ti])
    correct = [key(preds[(it["si"], it["ti"])]) == key(it["lemma"]) for it in items]
    return correct, items

if __name__ == "__main__":
    full = E.make(E.D_FULL, dict(lam=0.75, tau=0.05))
    R["edit_script"] = {}; R["mcnemar_full_vs_edit"] = {}; store = {}
    for dname, sents in (("UD-UT test", E.UT), ("UzUDT test", E.UZT)):
        c, items = eval_edit(sents); R["edit_script"][dname] = E.summarise(c, items)
        cf, _ = E.eval_ud(sents, E.D_FULL, gsys=full); store[dname] = (cf, items)
        chi, p, n01, n10 = E.mcnemar(c, cf)
        R["mcnemar_full_vs_edit"][dname] = dict(chi2=chi, p=p, only_full=n01, only_edit=n10)
        print(dname, "edit-script", R["edit_script"][dname]["all"], "full", round(100 * sum(cf) / len(cf), 1), chi, p)
    oc = on = 0
    for dname in store:
        sents = E.UT if dname == "UD-UT test" else E.UZT
        c, items = eval_edit(sents)
        for x, it in zip(c, items):
            if it["oov"]: oc += x; on += 1
    R["edit_script_oov_pooled"] = dict(acc=round(100 * oc / on, 1), n=on)
    ce = []
    for w, gold, n in E.MS_TEST:
        ce.append(key(apply(w, clf.predict(vec.transform([feats([w], 0)]))[0])) == key(gold))
    R["edit_script_uzmorphseg"] = round(100 * sum(ce) / len(ce), 1)

    # ------------------------------------------------------------ 2. error analysis of the full system (both UD test sets)
    cats = collections.Counter(); examples = collections.defaultdict(list); nerr = 0; ntok = 0
    for dname, (cf, items) in store.items():
        sents = E.UT if dname == "UD-UT test" else E.UZT
        preds = {}
        for si, s in enumerate(sents):
            for ti, c in enumerate(full.decode([w for w, l, u in s])): preds[(si, ti)] = (full.ud_lemma(c), c)
        for ok, it in zip(cf, items):
            ntok += 1
            if ok: continue
            nerr += 1
            ul, c = preds[(it["si"], it["ti"])]; p, g, f = key(ul), key(it["lemma"]), key(it["form"])
            if it["oov"]: cat = "gold lemma not in lexicon"
            elif it["upos"] == "PROPN": cat = "proper noun"
            elif "-" in f: cat = "hyphenated form"
            elif it["upos"] in ("VERB", "AUX") and (g.startswith(p) or p.startswith(g)): cat = "verb: voice/derivation depth (UD convention)"
            elif g.startswith(p) and p != g: cat = "over-stemming"
            elif p.startswith(g) and p != g: cat = "under-stemming"
            elif not f.startswith(g): cat = "irregular / suppletive or alternation"
            else: cat = "wrong analysis selected (homonymy)"
            cats[cat] += 1
            if len(examples[cat]) < 6: examples[cat].append(f"{it['form']}→{ul} (gold {it['lemma']})")
    R["error_analysis"] = dict(n_tokens=ntok, n_errors=nerr, cats=dict(cats.most_common()), examples=examples)

    # ------------------------------------------------------------ 3. Table 1 example outputs
    EX = ["shahrida", "vazirligi", "tarmog‘ini", "o‘g‘li", "o‘qiyapti", "olmalarni", "baxt-saodatlarim", "ota-onalarimiz", "katta-kattalar", "algoritmimizdagi"]
    tab = {}
    for w in EX:
        c = full.decode([w])[0]
        tab[w] = dict(stem=c.stem, surface=c.surface, pos=c.pos, lemma=full.lemma(c), ud=full.ud_lemma(c), valid=c.valid,
                      uzbekstemmer=E.BASE["UzbekStemmer"](w, None), uzm=E.BASE["UzMorphAnalyser lemma"](w, None),
                      dbstem=E.BASE["Bakaev-2021 (dbstemshow)"](w, None))
    R["examples"] = tab

    # ------------------------------------------------------------ 4. derivational-history lookup coverage
    CH = {}
    for l in open(data("uzderichains", "chains.jsonl"), encoding="utf-8"):
        r = json.loads(l); CH.setdefault(key(norm(r["surface"])), r)
    hit = tot = deriv = 0; types = set()
    for s in E.UT + E.UZT:
        for c, (w, l, u) in zip(full.decode([w for w, l, u in s]), s):
            if not E.ud_eval_token(w, u): continue
            tot += 1
            r = CH.get(key(c.stem))
            if r: hit += 1; types.add(key(c.stem)); deriv += len(r["chain"]) >= 1
    R["history_coverage"] = dict(tokens=tot, with_history=hit, pct=round(100 * hit / tot, 1), types=len(types), chains=len(CH))
    ex = CH.get(key("o‘qituvchi"))
    R["history_example"] = ex

    # ------------------------------------------------------------ 5. cache statistics on UD-UT test
    toks = [norm(w) for s in E.UT for w, l, u in s]
    R["cache"] = dict(tokens=len(toks), types=len(set(toks)), hit_rate=round(100 * (1 - len(set(toks)) / len(toks)), 1))
    json.dump(R, open(__import__("os").path.join(RESULTS, "results_more.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in R.items() if k not in ("examples", "history_example")}, ensure_ascii=False, indent=0, default=str)[:4000])
    print(json.dumps(R["examples"], ensure_ascii=False, indent=0))
