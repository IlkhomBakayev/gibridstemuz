"""Full evaluation of the GibridStemUz re-implementation and baselines on public data.
Writes results/*.json. Usage: python run_eval.py
"""
import json, math, random, re, sys, time, copy
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from paths import ROOT, RESULTS, OUTPUTS, PAV_STATS, LEXICON, data
from gsu.lexicon import Lexicon, norm, key
from gsu.analyzer import GibridStemUz
from gsu.data import read_conllu, ud_eval_token, uzmorphseg_nominal, uzderichains_test
from gsu.train import train
from UzMorphAnalyser import UzMorphAnalyser
from UzbekStemmer import UzbekStemmer as US

random.seed(1)
OUT = RESULTS
import os; os.makedirs(OUT, exist_ok=True)
import os
MDB = os.environ.get("GSU_LEXICON", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lexicon", "morphodb_lexicon.json"))
UT = read_conllu(data("UD_Uzbek-UT", "uz_ut-ud-test.conllu"))
UZT = read_conllu(data("UD_Uzbek-UzUDT", "uz_uzudt-ud-test.conllu"))
UZTR = read_conllu(data("UD_Uzbek-UzUDT", "uz_uzudt-ud-train.conllu"))
MS_TEST = uzmorphseg_nominal(data("UzMorphSeg_5895", "test.csv"))
MS_DEV = uzmorphseg_nominal(data("UzMorphSeg_5895", "dev.csv"))
UZD = uzderichains_test(data("uzderichains", "chains.jsonl"))
ST = json.load(open(PAV_STATS))
PAVSTATS = ST["res"]
FREQ = {k: v[0] for k, v in PAVSTATS.items()}; FREQ.update(ST["amb"])

V = "aeiou"; nsyll = lambda s: len(re.findall(r"o‘|[aeiou]", s))
INFL = [("lar", "lar"), ("larni", "larni"), ("i", "si"), ("ida", "sida"), ("imizdagi", "mizdagi"), ("ni", "ni")]
def infl_items():
    out = []
    for r in UZD:
        if r["chain"][-1]["output_pos"] != "ot" or "-" in r["surface"]: continue
        s = norm(r["surface"])
        for sc, sv in INFL:
            if s[-1] in V or s.endswith("o‘"): out.append((s + sv, s, False)); continue
            if sc[0] in V and nsyll(s) >= 2:
                if s.endswith("k"): out.append((s[:-1] + "g" + sc, s, True)); continue
                if s.endswith("q"): out.append((s[:-1] + "g‘" + sc, s, True)); continue
            out.append((s + sc, s, False))
    return out
INFL_ITEMS = infl_items()

# ------------------------------------------------------------------ baselines
uzm = UzMorphAnalyser()
def safe(f, *a, **k):
    try:
        o = f(*a, **k); return o if isinstance(o, str) and o else a[0]
    except Exception:
        return a[0]
POSMAP = {"NOUN": "NOUN", "PROPN": "NOUN", "VERB": "VERB", "AUX": "VERB", "ADJ": "ADJ", "NUM": "NUM", "ADV": "ADV", "PRON": "PRN"}
T = json.load(open(MDB))
ROOTS = {norm(r["words"]) for r in T["wfroottab"]}
def dbstemshow(w):                      # exact port of public.dbstemshow (MorphoDb, 2021)
    w = norm(w)
    for s in range(len(w) - 1, -1, -1):
        if w[:s] in ROOTS: return w[:s]
    return w
BASE = {
    "Identity": lambda w, p: w,
    "UzbekStemmer": lambda w, p: safe(US.UzStemmer, w),
    "UzMorphAnalyser stem": lambda w, p: safe(uzm.stem, w),
    "UzMorphAnalyser lemma": lambda w, p: safe(uzm.lemmatize, w),
    "UzMorphAnalyser lemma+goldPOS": lambda w, p: safe(uzm.lemmatize, w, pos=POSMAP.get(p)) if p in POSMAP else safe(uzm.lemmatize, w),
    "Bakaev-2021 (dbstemshow)": lambda w, p: dbstemshow(w),
}

# ------------------------------------------------------------------ systems
D_FULL = Lexicon(MDB)
TEST_LEX = {norm(r["surface"]) for r in UZD}
D_HELD = Lexicon(MDB, extra_exclude=TEST_LEX)

def make(D, cfg):
    kw = dict(use_restore=cfg.get("restore", True), use_morphotactics=cfg.get("mt", True),
              use_pav=cfg.get("pav", True), use_dispatch=cfg.get("dispatch", True),
              use_lexicon=cfg.get("lexicon", True), pav_params=(2, cfg.get("lam", 0.5), cfg.get("tau", 0.15)))
    g = GibridStemUz(D, freq=FREQ if cfg.get("pav", True) else {}, **kw)
    if cfg.get("pav", True):
        g.pavstats = PAVSTATS
    if cfg.get("context", True):
        train(g, UZTR, epochs=10)
    return g

def sys_ud(g):
    """returns function sentence->list of UD lemmas, and stems"""
    def f(sent):
        toks = [w for w, l, u in sent]
        cands = g.decode(toks)
        return [(g.ud_lemma(c), c) for c in cands]
    return f

# ------------------------------------------------------------------ metrics
def ud_items(sents, D):
    items = []
    for si, s in enumerate(sents):
        for ti, (f, l, u) in enumerate(s):
            if not ud_eval_token(f, u) or not re.search(r"[A-Za-zʻʼ’‘'`´]", f): continue
            fk, lk = key(f), key(l)
            oov = (lk not in {key(x) for x in ()}) and (norm(l) not in D.pos)
            items.append(dict(si=si, ti=ti, form=f, lemma=l, upos=u, changed=fk != lk,
                              alt=not fk.startswith(lk), verb=u in ("VERB", "AUX"), oov=norm(l) not in D.pos))
    return items

def summarise(correct, items, subsets=("all", "changed", "alt", "verb", "oov")):
    out = {}
    for s in subsets:
        idx = [i for i, it in enumerate(items) if s == "all" or it[s]]
        out[s] = round(100 * sum(correct[i] for i in idx) / len(idx), 1) if idx else None
        out["n_" + s] = len(idx)
    return out

def bootstrap_ci(correct, groups, B=2000, seed=7):
    rng = random.Random(seed)
    byg = {}
    for c, gid in zip(correct, groups): byg.setdefault(gid, []).append(c)
    G = list(byg.values())
    accs = []
    for _ in range(B):
        sample = [G[rng.randrange(len(G))] for _ in range(len(G))]
        n = sum(len(x) for x in sample); k = sum(sum(x) for x in sample)
        accs.append(100 * k / n)
    accs.sort()
    return round(accs[int(0.025 * B)], 1), round(accs[int(0.975 * B)], 1)

def mcnemar(a, b):
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    if n01 + n10 == 0: return 0.0, 1.0, n01, n10
    chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p = math.erfc(math.sqrt(chi / 2))
    return round(chi, 1), p, n01, n10

def eval_ud(sents, D, gsys=None, base=None):
    items = ud_items(sents, D)
    if gsys is not None:
        f = sys_ud(gsys)
        preds = {}
        for si, s in enumerate(sents):
            for ti, (ul, c) in enumerate(f(s)): preds[(si, ti)] = ul
        correct = [key(preds[(it["si"], it["ti"])]) == key(it["lemma"]) for it in items]
    else:
        correct = [key(base(it["form"], it["upos"])) == key(it["lemma"]) for it in items]
    return correct, items

def eval_ms(items, gsys=None, base=None):
    corr = []
    for w, gold, n in items:
        if gsys is not None:
            c = gsys.decode([w])[0]
            out = c.surface if c.surface else c.stem
            # hyphenated / compound outputs keep the full stem
            if "-" in w: out = c.stem
        else:
            out = base(w, "NOUN")
        corr.append(key(out) == key(gold))
    return corr

def eval_uzd(gsys=None, base=None):
    e1k, e1r = [], []
    for r in UZD:
        w = r["surface"]
        out = gsys.decode([w])[0].stem if gsys is not None else base(w, "NOUN")
        e1k.append(key(out) == key(w)); e1r.append(key(out) == key(r["root"]))
    e2, alt = [], []
    for form, lex, a in INFL_ITEMS:
        out = gsys.decode([form])[0].stem if gsys is not None else base(form, "NOUN")
        e2.append(key(out) == key(lex)); alt.append(a)
    noalt = [c for c, a in zip(e2, alt) if not a]; yes = [c for c, a in zip(e2, alt) if a]
    return dict(keep=round(100 * sum(e1k) / len(e1k), 1), root=round(100 * sum(e1r) / len(e1r), 1),
                infl_noalt=round(100 * sum(noalt) / len(noalt), 1), infl_alt=round(100 * sum(yes) / len(yes), 1),
                infl_all=round(100 * sum(e2) / len(e2), 1), n_e1=len(e1k), n_e2=len(e2), n_alt=len(yes)), e1k, e2

if __name__ == "__main__":
    R = {"datasets": {}}
    # ---------------- PAV tuning on UzMorphSeg dev (tokens without a lexicon-validated analysis)
    probe = make(D_FULL, dict(context=False))
    dev_oov = [(w, g) for w, g, n in MS_DEV if not any(c.valid == "D" for c in probe.candidates(norm(w)))]
    grid = []
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        for tau in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            g = make(D_FULL, dict(context=False, lam=lam, tau=tau))
            acc = sum(key(g.decode([w])[0].surface) == key(gold) for w, gold in dev_oov) / max(1, len(dev_oov))
            grid.append((round(100 * acc, 1), -tau, lam, tau))
    grid.sort(reverse=True)
    best = grid[0]; LAM, TAU = best[2], best[3]
    R["pav_tuning"] = dict(n_dev_oov=len(dev_oov), lam=LAM, tau=TAU, dev_acc=best[0])
    print("PAV tuned on", len(dev_oov), "dev OOV tokens:", LAM, TAU, best[0])

    CFG = {
        "GibridStemUz-S": dict(restore=False, pav=False, context=False),
        "GibridStemUz": dict(lam=LAM, tau=TAU),
        "- restoration": dict(restore=False, lam=LAM, tau=TAU),
        "- morphotactics": dict(mt=False, lam=LAM, tau=TAU),
        "- PAV (truncation fallback)": dict(pav=False),
        "- PAV entropy (lambda=1)": dict(lam=1.0, tau=TAU),
        "- context (Resolve)": dict(context=False, lam=LAM, tau=TAU),
        "- structural dispatch": dict(dispatch=False, lam=LAM, tau=TAU),
        "- lexicon (affix stripping only)": dict(lexicon=False, pav=False, context=False),
    }
    systems = {}
    for name, cfg in CFG.items():
        t = time.time(); systems[name] = make(D_FULL, cfg); print("built", name, round(time.time() - t, 1), "s")

    # ---------------- UD treebanks
    corr_store = {}
    for dname, sents in (("UD-UT test", UT), ("UzUDT test", UZT)):
        res = {}
        for bname, bf in BASE.items():
            c, items = eval_ud(sents, D_FULL, base=bf); res[bname] = summarise(c, items); corr_store[(dname, bname)] = (c, items)
        for sname, g in systems.items():
            c, items = eval_ud(sents, D_FULL, gsys=g); res[sname] = summarise(c, items); corr_store[(dname, sname)] = (c, items)
        # CIs and McNemar for the full system vs the best baseline
        c_full, items = corr_store[(dname, "GibridStemUz")]
        groups = [it["si"] for it in items]
        res["GibridStemUz"]["ci95"] = bootstrap_ci(c_full, groups)
        bb = max(BASE, key=lambda b: res[b]["all"])
        chi, p, n01, n10 = mcnemar(corr_store[(dname, bb)][0], c_full)
        res["_test"] = dict(best_baseline=bb, chi2=chi, p=p, only_full=n01, only_baseline=n10,
                            ci95_best_baseline=bootstrap_ci(corr_store[(dname, bb)][0], groups))
        R["datasets"][dname] = res
        print(dname, {k: v["all"] for k, v in res.items() if not k.startswith("_")})

    # ---------------- UzMorphSeg test (nominal inflection subset; surface stems)
    res = {}
    store = {}
    for bname, bf in BASE.items():
        c = eval_ms(MS_TEST, base=bf); store[bname] = c; res[bname] = round(100 * sum(c) / len(c), 1)
    for sname, g in systems.items():
        c = eval_ms(MS_TEST, gsys=g); store[sname] = c; res[sname] = round(100 * sum(c) / len(c), 1)
    bb = max(BASE, key=lambda b: res[b])
    chi, p, n01, n10 = mcnemar(store[bb], store["GibridStemUz"])
    res["_test"] = dict(n=len(MS_TEST), best_baseline=bb, chi2=chi, p=p, only_full=n01, only_baseline=n10,
                        ci95_full=bootstrap_ci(store["GibridStemUz"], list(range(len(MS_TEST)))),
                        n_inflected=sum(1 for _, _, n in MS_TEST if n > 0))
    R["datasets"]["UzMorphSeg test"] = res
    print("UzMorphSeg", {k: v for k, v in res.items() if not k.startswith("_")})

    # ---------------- UzDeriChains (full lexicon and held-out lexicon)
    res = {}
    for bname, bf in BASE.items():
        res[bname] = eval_uzd(base=bf)[0]
    for sname in ("GibridStemUz-S", "GibridStemUz", "- restoration", "- PAV (truncation fallback)"):
        res[sname + " | full D"] = eval_uzd(gsys=systems[sname])[0]
    held = {}
    for sname, cfg in (("GibridStemUz-S", CFG["GibridStemUz-S"]), ("GibridStemUz", CFG["GibridStemUz"]),
                       ("- restoration", CFG["- restoration"]), ("- PAV (truncation fallback)", CFG["- PAV (truncation fallback)"])):
        g = make(D_HELD, cfg); held[sname] = g
        res[sname + " | held-out D"] = eval_uzd(gsys=g)[0]
    R["datasets"]["UzDeriChains"] = res
    print("UzDeriChains", res)

    # ---------------- OOV / PAV analysis on UD-UT + UzUDT test (tokens whose lemma is not in D)
    oov = {}
    for sname in ("GibridStemUz-S", "GibridStemUz", "- PAV (truncation fallback)", "- PAV entropy (lambda=1)"):
        cs, n = 0, 0
        for dname in ("UD-UT test", "UzUDT test"):
            c, items = corr_store[(dname, sname)]
            for x, it in zip(c, items):
                if it["oov"]: cs += x; n += 1
        oov[sname] = dict(acc=round(100 * cs / n, 1), n=n)
    for bname in BASE:
        cs, n = 0, 0
        for dname in ("UD-UT test", "UzUDT test"):
            c, items = corr_store[(dname, bname)]
            for x, it in zip(c, items):
                if it["oov"]: cs += x; n += 1
        oov[bname] = dict(acc=round(100 * cs / n, 1), n=n)
    R["oov_ud"] = oov
    # PAV sensitivity on the held-out UzDeriChains inflected forms
    sens = []
    for lam in (0.0, 0.5, 1.0):
        for tau in (0.05, 0.15, 0.3):
            g = make(D_HELD, dict(lam=lam, tau=tau, context=False))
            r = eval_uzd(gsys=g)[0]; sens.append(dict(lam=lam, tau=tau, infl_all=r["infl_all"], keep=r["keep"]))
    R["pav_sensitivity_heldout"] = sens

    # ---------------- speed
    g = make(D_FULL, CFG["GibridStemUz"]); g._cache = {}
    toks = [w for s in UT for w, l, u in s]
    t = time.time(); g.decode(toks[:0]);
    for s in UT: g.decode([w for w, l, u in s])
    dt = time.time() - t
    R["speed"] = dict(tokens=len(toks), seconds=round(dt, 2), tok_per_s=int(len(toks) / dt))
    t = time.time()
    for w in toks: US.UzStemmer(w) if True else None
    R["speed"]["UzbekStemmer_tok_per_s"] = int(len(toks) / (time.time() - t))
    t = time.time()
    for w in toks: safe(uzm.lemmatize, w)
    R["speed"]["UzMorphAnalyser_tok_per_s"] = int(len(toks) / (time.time() - t))
    R["lexicon"] = dict(entries=len(D_FULL), multiword=len(D_FULL.multiword), verbs=len(D_FULL.infinitive),
                        heldout_entries=len(D_HELD))
    R["weights_top"] = sorted(systems["GibridStemUz"].weights.items(), key=lambda kv: -abs(kv[1]))[:25]
    json.dump(R, open(f"{OUT}/results.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(R["speed"]), json.dumps(R["oov_ud"]))
