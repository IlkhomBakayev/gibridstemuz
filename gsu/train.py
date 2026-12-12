"""Averaged structured perceptron for the sentence-level scorer (Section 4.7)."""
import random
from collections import defaultdict
from .lexicon import key, norm

def oracle(cands, gold_lemma, g):
    gk = key(gold_lemma)
    return [j for j, c in enumerate(cands) if key(g.ud_lemma(c)) == gk]

def seq_features(g, tokens, lat, path):
    F = defaultdict(float)
    prev = "<s>"
    for i, j in enumerate(path):
        c = lat[i][j]
        for k, v in g.features(c, norm(tokens[i])).items():
            F[k] += v
        F[f"T:{prev}>{c.pos}"] += 1.0
        prev = c.pos
    return F

def train(g, sents, epochs=10, seed=13):
    """sents: list of sentences, each a list of (form, lemma, upos). Updates g.weights."""
    rng = random.Random(seed)
    W, U, c = defaultdict(float), defaultdict(float), 1   # weights, accumulated for averaging
    g.weights = W
    data = []
    for s in sents:
        toks = [f for f, l, u in s]
        lat = [g.analyse_token(t) for t in toks]
        ors = [oracle(lat[i], s[i][1], g) for i in range(len(s))]
        data.append((toks, lat, ors))
    for ep in range(epochs):
        rng.shuffle(data)
        for toks, lat, ors in data:
            if not W:
                W["bias"] = 0.0
            pred = g.decode(toks)
            pidx = [lat[i].index(pred[i]) for i in range(len(toks))]
            # constrained oracle path: best-scoring candidate among the correct ones (if any)
            gidx = []
            for i, o in enumerate(ors):
                if not o:
                    gidx.append(pidx[i]); continue
                gidx.append(max(o, key=lambda j: g.score(g.features(lat[i][j], norm(toks[i])))))
            if gidx != pidx:
                fg = seq_features(g, toks, lat, gidx)
                fp = seq_features(g, toks, lat, pidx)
                for k in set(fg) | set(fp):
                    d = fg.get(k, 0.0) - fp.get(k, 0.0)
                    if d:
                        W[k] += d; U[k] += c * d
            c += 1
    g.weights = {k: W[k] - U[k] / c for k in W}
    return g.weights
