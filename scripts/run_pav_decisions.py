"""Which validation source decides each UD test token (lexicon D, PAV, none), and tokens corrected by PAV relative to the truncation fallback."""
import sys, collections; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from paths import ROOT, RESULTS, OUTPUTS, PAV_STATS, LEXICON, data
import run_eval as E
from gsu.lexicon import key
full = E.make(E.D_FULL, dict(lam=0.75, tau=0.05)); nop = E.make(E.D_FULL, dict(pav=False))
cnt = collections.Counter(); ex=[]
for s in E.UT+E.UZT:
    toks=[w for w,l,u in s]
    a=full.decode(toks); b=nop.decode(toks)
    for (w,l,u),c,d in zip(s,a,b):
        if not E.ud_eval_token(w,u): continue
        cnt[c.valid]+=1
        if c.valid!='D' and key(full.ud_lemma(c))==key(l) and key(nop.ud_lemma(d))!=key(l) and len(ex)<25: ex.append((w,full.ud_lemma(c),nop.ud_lemma(d),l,c.valid))
import json; json.dump(dict(decision_source={str(k): v for k, v in cnt.items()}, n=sum(cnt.values()), examples_fixed_by_pav=ex), open(__import__("os").path.join(RESULTS, "results_pav_decisions.json"), "w"), ensure_ascii=False, indent=1); print(cnt)
