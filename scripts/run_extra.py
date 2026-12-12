import json, time, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from paths import ROOT, RESULTS, OUTPUTS, PAV_STATS, LEXICON, data
import run_eval as E
from gsu.lexicon import key, norm
R = json.load(open("results/results.json"))
LAM, TAU = R["pav_tuning"]["lam"], R["pav_tuning"]["tau"]
X = {}
# 1) identity fallback (PAV switched on but with no corpus evidence) isolates the value of corpus attestation
def make_idfb(D):
    g = E.make(D, dict(lam=LAM, tau=TAU, pav=False))
    return g
full = E.make(E.D_FULL, dict(lam=LAM, tau=TAU))
idfb = E.make(E.D_FULL, dict(lam=LAM, tau=TAU)); idfb.pavstats = {}   # nothing attested -> word returned unchanged
from gsu.train import train
train(idfb, E.UZTR, epochs=10)
for dname, sents in (("UD-UT test", E.UT), ("UzUDT test", E.UZT)):
    c, items = E.eval_ud(sents, E.D_FULL, gsys=idfb)
    X.setdefault("identity_fallback", {})[dname] = E.summarise(c, items)
    # McNemar full vs UzMorphAnalyser lemma without POS
    cf, _ = E.eval_ud(sents, E.D_FULL, gsys=full)
    cb, _ = E.eval_ud(sents, E.D_FULL, base=E.BASE["UzMorphAnalyser lemma"])
    X.setdefault("mcnemar_vs_uzm_noPOS", {})[dname] = E.mcnemar(cb, cf)
c = E.eval_ms(E.MS_TEST, gsys=idfb); X["identity_fallback"]["UzMorphSeg test"] = round(100*sum(c)/len(c),1)
cf = E.eval_ms(E.MS_TEST, gsys=full); cb = E.eval_ms(E.MS_TEST, base=E.BASE["UzMorphAnalyser lemma"])
X["mcnemar_vs_uzm_noPOS"]["UzMorphSeg test"] = E.mcnemar(cb, cf)
gh = E.make(E.D_HELD, dict(lam=LAM, tau=TAU)); gh.pavstats = {}; gh._cache = {}
X["identity_fallback"]["UzDeriChains held-out"] = E.eval_uzd(gsys=gh)[0]
# 2) uncached speed (every token analysed from scratch)
toks = [w for s in E.UT for w, l, u in s]
g = E.make(E.D_FULL, dict(lam=LAM, tau=TAU))
t = time.time()
for s in E.UT:
    g._cache = {}; g.decode([w for w, l, u in s])
X["speed_uncached_tok_per_s"] = int(len(toks) / (time.time() - t))
json.dump(X, open("results/results_extra.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(X, ensure_ascii=False, indent=1, default=str))
