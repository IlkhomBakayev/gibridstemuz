"""Extrinsic evaluation: binary sentiment classification of Uzbek app reviews (Kuriyozov et al. 2019).
TF-IDF (word unigrams+bigrams) + logistic regression, 5x stratified 10-fold CV."""
import json, re, sys, time
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from paths import ROOT, RESULTS, OUTPUTS, PAV_STATS, LEXICON, data
import run_eval as E
from gsu.lexicon import norm, key
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score
from scipy.stats import ttest_rel

P = data("uzbek-sentiment-analysis", "Datasets") + "/"
pos = [l.strip() for l in open(P + "UZ_positive.txt", encoding="utf-8") if l.strip()]
neg = [l.strip() for l in open(P + "UZ_negative.txt", encoding="utf-8") if l.strip()]
X_raw = pos + neg; y = np.array([1] * len(pos) + [0] * len(neg))
tok = lambda s: re.findall(r"[A-Za-zʻʼ’‘'`´-]+|\d+", s)
R = json.load(open("results/results.json")); LAM, TAU = R["pav_tuning"]["lam"], R["pav_tuning"]["tau"]
g = E.make(E.D_FULL, dict(lam=LAM, tau=TAU))
def gsu(field):
    def f(sent):
        ws = tok(sent)
        if not ws: return ""
        cs = g.decode(ws)
        if field == "stem": return " ".join(c.stem for c in cs)
        if field == "lemma": return " ".join(g.lemma(c) for c in cs)
        return " ".join(c.stem for c in cs) + " " + " ".join("L_" + g.lemma(c) for c in cs)
    return f
def base(name):
    b = E.BASE[name]
    return lambda sent: " ".join(key(b(w, "NOUN")) for w in tok(sent))
CONDS = {"None": lambda s: " ".join(norm(w) for w in tok(s)),
         "UzbekStemmer": base("UzbekStemmer"), "Bakaev-2021": base("Bakaev-2021 (dbstemshow)"),
         "UzMorphAnalyser lemma": base("UzMorphAnalyser lemma"),
         "GibridStemUz stem": gsu("stem"), "GibridStemUz lemma": gsu("lemma"), "GibridStemUz stem+lemma": gsu("both")}
docs = {k: [f(s) for s in X_raw] for k, f in CONDS.items()}
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=11)
splits = list(cv.split(X_raw, y))
res, scores = {}, {}
for k, D in docs.items():
    D = np.array(D, dtype=object); sc = []
    for tr, te in splits:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, token_pattern=r"[^ ]+")
        Xtr = vec.fit_transform(D[tr]); Xte = vec.transform(D[te])
        clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced").fit(Xtr, y[tr])
        sc.append(f1_score(y[te], clf.predict(Xte), average="macro"))
    vocab = len(set(w for d in D for w in d.split() if not w.startswith("L_")))
    scores[k] = sc
    res[k] = dict(macroF1=round(100 * np.mean(sc), 2), sd=round(100 * np.std(sc), 2), vocab=vocab)
from scipy import stats
for k in scores:
    if k != "None":
        d = np.array(scores[k]) - np.array(scores["None"]); n = len(d)
        t = d.mean() / np.sqrt((1 / n + 0.1 / 0.9) * d.var(ddof=1))      # Nadeau-Bengio corrected resampled t-test
        res[k]["delta_vs_None"] = round(100 * d.mean(), 2)
        res[k]["p_corrected"] = round(float(2 * stats.t.sf(abs(t), n - 1)), 3)
res["_meta"] = dict(n_pos=len(pos), n_neg=len(neg), cv="5x10-fold stratified", model="TF-IDF 1-2gram + LogReg(C=4, balanced)")
json.dump(res, open("results/results_sentiment.json", "w"), indent=1)
print(json.dumps(res, indent=1))
