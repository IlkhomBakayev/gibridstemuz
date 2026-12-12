"""GibridStemUz — structure-aware hybrid stemmer/lemmatiser for Uzbek (reference implementation).

Stage A  structural typing and candidate generation (right-to-left affix stripping over a slot template)
Stage B  morphophonological restoration (R1, R2, R5), lexicon validation, PAV for unseen stems,
         candidate selection (Resolve or a learned scorer with Viterbi decoding)
Stage C  outputs: normal stem, dictionary lemma (+moq for verbs), UD-style lemma
"""
import math, re
from .lexicon import norm

VOW = set("aeiou")
def ends_vowel(s):
    return bool(s) and (s[-1] in VOW or s.endswith("o‘"))
def n_vowels(s):
    return len(re.findall(r"o‘|[aeiou]", s))
def units(s):
    """split into letters, keeping digraphs o‘ g‘ sh ch ng as one unit"""
    return re.findall(r"o‘|g‘|sh|ch|ng|.", s)
def is_cons_unit(u):
    return not (u in VOW or u == "o‘") and u.isalpha() or u in ("g‘", "sh", "ch", "ng")

# ---------------------------------------------------------------- inflectional affix inventory
# (form, class, slot, side, condition)
#   side: 'N' nominal, 'V' finite verbal, 'NF' non-finite (verb -> nominal/adverbial), 'CL' clitic (any)
#   condition on the remaining stem: any | V (vowel-final) | C (consonant-final) | k | q
AFFIXES = []
def A(forms, cls, slot, side, cond="any"):
    for f in forms.split():
        AFFIXES.append((f, cls, slot, side, cond))
# nominal template (slots increase away from the stem)
A("lar", "plural", 51, "N")
A("m ng si miz ngiz", "possessive", 52, "N", "V")
A("im ing i imiz ingiz", "possessive", 52, "N", "C")
A("ning ni ga da dan dek day gacha", "case", 53, "N")
A("ka kacha", "case", 53, "N", "k")
A("qa qacha", "case", 53, "N", "q")
A("n", "case", 53, "N", "V")                      # accusative after possessive -i/-si (uyin, kitobin)
A("dagi gi", "attributive", 54, "N")
A("ki", "attributive", 54, "N", "k")
A("man san miz siz dir", "predicative", 55, "N")
# verbal template
A("tir dir t ir iz gaz kaz qaz giz kiz ar il in n l ish sh", "voice", 10, "V")
A("ma", "negation", 20, "V")
A("di", "past", 30, "V")
A("gan", "participle", 30, "NF"); A("kan", "participle", 30, "NF", "k"); A("qan", "participle", 30, "NF", "q")
A("yap", "progressive", 30, "V"); A("ayap", "progressive", 30, "V", "C")
A("yotir ayotir", "progressive", 30, "V")
A("moqda", "progressive", 30, "V")
A("adi", "present3", 30, "V", "C"); A("ydi", "present3", 30, "V", "V")
A("a", "present", 30, "V", "C"); A("y", "present", 30, "V", "V")
A("ar", "aorist", 30, "V", "C"); A("r", "aorist", 30, "V", "V"); A("mas", "aorist", 30, "V")
A("sa", "conditional", 30, "V")
A("sin", "imperative", 30, "V"); A("gin kin qin", "imperative", 30, "V")
A("ing", "imperative", 30, "V", "C"); A("ng", "imperative", 30, "V", "V")
A("ay aylik", "imperative", 30, "V", "C"); A("y ylik", "imperative", 30, "V", "V")
A("moqchi", "intentional", 30, "V")
A("ibdi ibman ibsan ibmiz ibsiz", "evidential", 30, "V", "C"); A("bdi bman bsan bmiz bsiz", "evidential", 30, "V", "V")
A("mish", "evidential", 30, "V")
A("ib", "converb", 30, "NF", "C"); A("b", "converb", 30, "NF", "V")
A("gach kach qach guncha kuncha quncha gani kani qani gancha", "converb", 30, "NF")
A("adigan", "participle", 30, "NF", "C"); A("ydigan", "participle", 30, "NF", "V")
A("ayotgan", "participle", 30, "NF", "C"); A("yotgan", "participle", 30, "NF")
A("ish", "verbal_noun", 30, "NF", "C"); A("sh", "verbal_noun", 30, "NF", "V")
A("moq", "verbal_noun", 30, "NF")
A("uv", "verbal_noun", 30, "NF", "C"); A("v", "verbal_noun", 30, "NF", "V")
A("man san miz siz lar", "person", 40, "V")
A("m k", "person", 40, "V", "V")                  # after -di / -sa: o‘qidim, o‘qidik
A("ng ngiz", "person", 40, "V", "V")
A("ti", "person", 40, "V")                        # after -yap: o‘qiyapti
A("di", "person", 40, "V")                        # 3sg after -yotib/-ayotib: ketayotibdi
A("ayotib yotib", "progressive", 30, "V")
# clitics (any word)
A("mi chi ku u yu gina kina qina oq yoq-", "clitic", 60, "CL")
AFFIXES = [a for a in AFFIXES if not a[0].endswith("-")]
VOICE = sorted("tir dir gaz kaz qaz giz kiz giz il in ish sh t n l ir iz ar".split(), key=len, reverse=True)
BY_END = {}
for a in AFFIXES:
    BY_END.setdefault(a[0][-1], []).append(a)
CLITIC_HYPHEN = {"ku", "da", "chi", "u", "yu", "a", "ya", "mi", "oq", "yoq", "gina", "ki", "ov"}
PRON_N = {"un": "u", "bun": "bu", "shun": "shu", "o‘shan": "o‘sha", "mun": "bu"}

def cond_ok(stem, cond):
    if cond == "any": return True
    if cond == "V": return ends_vowel(stem)
    if cond == "C": return not ends_vowel(stem)
    if cond == "k": return stem.endswith("k")
    if cond == "q": return stem.endswith("q")
    return True

class Cand:
    __slots__ = ("stem", "pos", "chain", "rule", "valid", "pav", "surface")
    def __init__(self, stem, pos, chain, rule, valid, pav=0.0, surface=None):
        self.stem, self.pos, self.chain, self.rule, self.valid, self.pav = stem, pos, chain, rule, valid, pav
        self.surface = surface or stem
    def __repr__(self):
        return f"Cand({self.stem}/{self.pos} {'+'.join(f for f,_ in self.chain)} {self.rule} {self.valid} {self.pav:.2f})"

class GibridStemUz:
    def __init__(self, lexicon, freq=None, use_restore=True, use_morphotactics=True, use_pav=True,
                 use_dispatch=True, use_lexicon=True, pav_params=(2, 0.5, 0.15), max_depth=6):
        self.D, self.freq = lexicon, freq or {}
        self.use_restore, self.use_mt, self.use_pav = use_restore, use_morphotactics, use_pav
        self.use_dispatch, self.use_lexicon = use_dispatch, use_lexicon
        self.f_min, self.lam, self.tau = pav_params
        self.max_depth = max_depth
        self.weights = None
        self._cache = {}
        n_cls = {}
        for f, c, s, side, cond in AFFIXES:
            if side in ("N",): n_cls.setdefault("N", set()).add(c)
            if side in ("V", "NF"): n_cls.setdefault("V", set()).add(c)
        self._ncls = {k: len(v) for k, v in n_cls.items()}

    # ------------------------------------------------------------ Stage A: candidate generation
    def _strip(self, w):
        """All (stem, mode, chain) obtained by removing well-formed inflection chains from the right."""
        out = [(w, None, ())]
        stack = [(w, 99, None, ())]
        while stack:
            rest, nxt, mode, chain = stack.pop()
            if len(chain) >= self.max_depth:
                continue
            for f, cls, slot, side, cond in BY_END.get(rest[-1:], ()):
                if not rest.endswith(f) or len(rest) - len(f) < 2:
                    continue
                stem = rest[: -len(f)]
                if self.use_mt:
                    if slot >= nxt or not cond_ok(stem, cond):
                        continue
                    if side == "N" and mode == "V":
                        continue
                    if side == "V" and mode == "N":
                        continue
                    if side == "CL" and chain:
                        continue
                    newmode = {"N": "N", "V": "V", "NF": "V", "CL": None}[side]
                    if side == "NF":
                        newmode = "V"
                else:
                    newmode = {"N": "N", "V": "V", "NF": "V", "CL": None}[side]
                ch = ((f, cls),) + chain
                out.append((stem, newmode if newmode else mode, ch))
                stack.append((stem, slot if self.use_mt else 99, newmode if newmode else mode, ch))
        return out

    def _restore(self, stem, chain):
        """Inverse morphophonological rules; yields (lexical_stem, rule)."""
        yield stem, None
        if not self.use_restore or not chain:
            return
        first = chain[0][0]
        if stem in PRON_N:
            yield PRON_N[stem], "R5"
        if first[0] in VOW and n_vowels(stem) >= 2:
            if stem.endswith("g‘"):
                yield stem[:-2] + "q", "R1"
            elif stem.endswith("g"):
                yield stem[:-1] + "k", "R1"
        if first[0] in VOW:
            u = units(stem)
            if len(u) >= 3 and is_cons_unit(u[-1]) and is_cons_unit(u[-2]):
                for v in "iua":
                    yield "".join(u[:-1]) + v + u[-1], "R2"

    def candidates(self, w):
        cands = []
        for stem, mode, chain in self._strip(w):
            for lex, rule in self._restore(stem, chain):
                if self.use_lexicon and lex in self.D:
                    for p in self.D.get(lex):
                        if mode == "N" and p == "VERB": continue
                        if mode == "V" and p != "VERB": continue
                        cands.append(Cand(lex, p, chain, rule, "D", surface=stem))
                elif rule is None or not self.use_lexicon:
                    p = {"N": "X", "V": "VERB", None: "X"}[mode]
                    cands.append(Cand(lex, p, chain, rule, None, surface=stem))
                elif self.use_pav and (self.freq or getattr(self, "pavstats", None)):   # restored stem not in D: allow if PAV attests it
                    cands.append(Cand(lex, "X" if mode != "V" else "VERB", chain, rule, None, surface=stem))
        return cands

    # ------------------------------------------------------------ PAV
    def pav(self, s, pos):
        st = getattr(self, "pavstats", None)
        if st is not None:
            v = st.get(s)
            if not v or v[0] < self.f_min or len(v) < 5:
                return 0.0
            k, h = (v[3], v[4]) if pos == "VERB" else (v[1], v[2])
            if k <= 0:
                return 0.0
            return (k ** self.lam) * (h ** (1 - self.lam))
        f = self.freq
        if not f or f.get(s, 0) < self.f_min:
            return 0.0
        side = "V" if pos == "VERB" else "N"
        mass = {}
        for form, cls, slot, sd, cond in AFFIXES:
            if (side == "N" and sd != "N") or (side == "V" and sd not in ("V", "NF")):
                continue
            if not cond_ok(s, cond):
                continue
            c = f.get(s + form, 0)
            if c >= self.f_min:
                mass[cls] = mass.get(cls, 0) + c
        if not mass:
            return 0.0
        kappa = len(mass) / self._ncls[side]
        tot = sum(mass.values())
        H = -sum(m / tot * math.log(m / tot) for m in mass.values())
        Hn = H / math.log(self._ncls[side])
        return (kappa ** self.lam) * (Hn ** (1 - self.lam))

    # ------------------------------------------------------------ Stage B: selection
    @staticmethod
    def resolve_key(c):
        # validated first, then longer stem, fewer affixes, no rule applied
        return (c.valid == "D", c.valid == "PAV", len(c.stem), -len(c.chain), c.rule is None)

    def analyse_simple(self, w):
        cs = self.candidates(w)
        if any(c.valid == "D" for c in cs):
            return [c for c in cs if c.valid == "D"] or cs
        # no lexicon-validated analysis
        if not self.use_lexicon:
            # pure affix stripping: longest well-formed chain, then shortest stem
            return [max(cs, key=lambda c: (len(c.chain), -len(c.stem)))]
        if self.use_pav and (self.freq or getattr(self, "pavstats", None)):
            for c in cs:
                c.pav = self.pav(c.stem, c.pos)
            acc = [c for c in cs if c.pav >= self.tau]
            if acc:
                for c in acc: c.valid = "PAV"
                m = min(len(c.stem) for c in acc)       # shortest attested stem
                return [c for c in acc if len(c.stem) == m]
            return [Cand(w, "X", (), None, None)]
        return [self._truncate(w)]

    def _truncate(self, w):
        """Fallback of the conference version: right truncation until a lexicon hit (dbstemshow)."""
        for s in range(len(w) - 1, 1, -1):
            if w[:s] in self.D:
                p = sorted(self.D.get(w[:s]))[0]
                return Cand(w[:s], p, (("<trunc>", "trunc"),), None, None)
        return Cand(w, "X", (), None, None)

    def analyse_token(self, tok):
        w = norm(tok)
        if w in self._cache:
            return self._cache[w]
        res = self._analyse(w)
        self._cache[w] = res
        return res

    def _analyse(self, w):
        if not re.search(r"[a-z‘’]", w):
            return [Cand(w, "PUNCT" if not any(ch.isdigit() for ch in w) else "NUM", (), None, "D")]
        if "-" in w.strip("-") and self.use_dispatch:
            return self._analyse_hyphen(w)
        return self.analyse_simple(w)

    def _analyse_hyphen(self, w):
        p1, p2 = w.split("-", 1)
        if p2 in CLITIC_HYPHEN:                                   # clitic: olsa-da, ketyapti-ku
            return self._analyse(p1)
        if w in self.D:                                           # lexicalised pair / reduplication
            return [Cand(w, sorted(self.D.get(w))[0], (), None, "D")]
        a2 = self.analyse_simple(p2)
        best2 = max(a2, key=self.resolve_key)
        if p1.isdigit() or re.fullmatch(r"[0-9]+", p1):          # StemWC: 2021-yillarda
            return [Cand(p1 + "-" + best2.stem, "NOUN", best2.chain, best2.rule, best2.valid)]
        if p1 == p2 or best2.stem == p1:                          # StemWR: katta-kattalar
            return [Cand(p1 + "-" + p1, best2.pos, best2.chain, best2.rule, "D" if p1 in self.D else best2.valid)]
        pair = p1 + "-" + best2.stem                              # StemWP: baxt-saodatlarim
        if pair in self.D:
            return [Cand(pair, sorted(self.D.get(pair))[0], best2.chain, best2.rule, "D")]
        a1 = self.analyse_simple(p1)
        best1 = max(a1, key=self.resolve_key)
        pair2 = best1.stem + "-" + best2.stem
        if pair2 in self.D:
            return [Cand(pair2, sorted(self.D.get(pair2))[0], best2.chain, best2.rule, "D")]
        return [Cand(pair, best2.pos, best2.chain, best2.rule, best2.valid)]

    # ------------------------------------------------------------ Stage C: outputs
    def ud_lemma(self, c):
        s = c.stem
        if c.pos == "VERB":
            changed = True
            while changed:
                changed = False
                for v in VOICE:
                    if s.endswith(v) and len(s) - len(v) >= 2 and self.D.verbal(s[: -len(v)]):
                        s = s[: -len(v)]; changed = True; break
        return s

    def lemma(self, c):
        if c.pos == "VERB":
            return self.D.infinitive.get(c.stem, c.stem + "moq")
        return c.stem

    # ------------------------------------------------------------ sentence-level decoding
    def features(self, c, w):
        f = {"bias": 1.0, f"valid={c.valid}": 1.0, f"pos={c.pos}": 1.0,
             f"rule={c.rule}": 1.0, "len": len(c.stem) / 10.0, "naff": len(c.chain) / 3.0,
             "lfreq": math.log1p(self.freq.get(c.stem, 0)) / 10.0 if self.freq else 0.0,
             "pav": c.pav}
        if c.chain:
            f[f"last={c.chain[-1][1]}"] = 1.0
            f[f"first={c.chain[0][1]}"] = 1.0
            f[f"first={c.chain[0][1]}|pos={c.pos}"] = 1.0
        else:
            f["bare"] = 1.0
        if c.stem == w:
            f["identity"] = 1.0
        return f

    def score(self, feats):
        W = self.weights or {}
        return sum(W.get(k, 0.0) * v for k, v in feats.items())

    def decode(self, tokens):
        """Return one Cand per token. Without trained weights: Resolve per token. With weights: Viterbi."""
        lat = [self.analyse_token(t) for t in tokens]
        if not self.weights:
            return [max(cs, key=self.resolve_key) for cs in lat]
        W = self.weights
        prev = {"<s>": (0.0, None)}
        back = []
        for i, cs in enumerate(lat):
            w = norm(tokens[i])
            cur = {}
            for j, c in enumerate(cs):
                local = self.score(self.features(c, w))
                best, arg = -1e18, None
                for pp, (sc, _) in prev.items():
                    ppos = pp if pp == "<s>" else cs_pos(lat[i - 1], pp)
                    t = sc + W.get(f"T:{ppos}>{c.pos}", 0.0)
                    if t > best: best, arg = t, pp
                cur[j] = (best + local, arg)
            back.append(cur)
            prev = {j: v for j, v in cur.items()}
        # backtrace
        j = max(prev, key=lambda k: prev[k][0])
        out = []
        for i in range(len(lat) - 1, -1, -1):
            out.append(lat[i][j])
            j = back[i][j][1]
        return out[::-1]

def cs_pos(cands, j):
    return cands[j].pos
