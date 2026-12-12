"""High-level interface: load the analyser once, analyse raw Uzbek text.

    from gsu import load
    g = load()                       # lexicon D + trained context weights (+ PAV data if available)
    for t in g.analyse_text("Kitoblarimizdagi rasmlar shahrida chiqdi."):
        print(t)

Each token is returned as a dict: token, stem (normal stem), lemma (dictionary form, infinitive for verbs),
ud_lemma (UD convention), pos, affixes, validated_by ('D' lexicon, 'PAV', or None).
"""
import json, os, re
from .lexicon import Lexicon, norm
from .analyzer import GibridStemUz

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LEXICON = os.path.join(ROOT, "lexicon", "morphodb_lexicon.json")
WEIGHTS = os.path.join(ROOT, "models", "weights_uzudt.json")
PAV_STATS = os.path.join(ROOT, "pav", "pav_stats.json")
LAM, TAU, F_MIN = 0.75, 0.05, 2          # PAV parameters of the paper (tuned on UzMorphSeg dev)

TOKEN = re.compile(r"[0-9]+(?:-[A-Za-zʻʼ’‘'`´À-ɏЀ-ӿ]+)+|"
                   r"[A-Za-zʻʼ’‘'`´À-ɏЀ-ӿ]+(?:[-ʻʼ’‘'`´][A-Za-zʻʼ’‘'`´À-ɏЀ-ӿ]+)*|"
                   r"[0-9]+(?:[.,][0-9]+)?|\S")

def read_freq(path):
    """Word-frequency table: 'word<TAB>count' per line, or a Leipzig *-words.txt file ('id<TAB>word<TAB>count')."""
    f = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) == 2: w, c = p
            elif len(p) >= 3: w, c = p[1], p[2]
            else: continue
            try: c = int(c)
            except ValueError: continue
            w = norm(w); f[w] = f.get(w, 0) + c
    return f

class Analyser:
    def __init__(self, g):
        self.g = g
    def tokenize(self, text):
        return TOKEN.findall(text)
    def analyse_tokens(self, tokens):
        out = []
        for tok, c in zip(tokens, self.g.decode(tokens)):
            out.append(dict(token=tok, stem=c.stem, lemma=self.g.lemma(c), ud_lemma=self.g.ud_lemma(c), pos=c.pos,
                            affixes=[a for a, _ in c.chain if not a.startswith("<")], validated_by=c.valid))
        return out
    def analyse_text(self, text):
        return self.analyse_tokens(self.tokenize(text))
    def stem(self, word):
        return self.analyse_tokens([word])[0]["stem"]
    def lemma(self, word):
        return self.analyse_tokens([word])[0]["lemma"]

def load(lexicon=LEXICON, weights=WEIGHTS, freq=None, use_paper_pav_stats=True):
    """freq: optional path to a word-frequency file (see read_freq) used by PAV for unseen stems.
    Without it, the PAV statistics shipped in pav/pav_stats.json (stems of the evaluation sets) are used,
    and other unseen words are returned unchanged instead of being truncated."""
    D = Lexicon(lexicon)
    fr = read_freq(freq) if freq else {}
    g = GibridStemUz(D, freq=fr, pav_params=(F_MIN, LAM, TAU))
    if not freq and use_paper_pav_stats and os.path.exists(PAV_STATS):
        st = json.load(open(PAV_STATS, encoding="utf-8"))
        g.pavstats = st["res"]
        g.freq = {k: v[0] for k, v in st["res"].items()}; g.freq.update(st["amb"])
    if weights and os.path.exists(weights):
        g.weights = json.load(open(weights, encoding="utf-8"))
    return Analyser(g)
