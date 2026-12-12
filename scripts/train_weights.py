"""Train the sentence-level weights (averaged structured perceptron, 10 epochs) on UzUDT-train with the
paper configuration and save them to models/weights_uzudt.json; then check UD-lemma accuracy on both test sets.
Usage (from the repository root): python scripts/train_weights.py"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, data
from gsu.lexicon import key
from gsu.data import read_conllu, ud_eval_token
from gsu.train import train
from gsu.api import load

def accuracy(g, sents):
    ok = n = 0
    for s in sents:
        toks = [f for f, l, u in s]
        pred = g.g.decode(toks)
        for (f, l, u), c in zip(s, pred):
            if not ud_eval_token(f, u) or not re.search(r"[A-Za-zʻʼ’‘'`´]", f): continue
            n += 1; ok += key(g.g.ud_lemma(c)) == key(l)
    return round(100 * ok / n, 1), n

if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    a = load(weights=None)
    W = train(a.g, read_conllu(data("UD_Uzbek-UzUDT", "uz_uzudt-ud-train.conllu")), epochs=10)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    json.dump({k: round(v, 6) for k, v in sorted(W.items()) if v}, open(os.path.join(ROOT, "models", "weights_uzudt.json"), "w",
              encoding="utf-8"), ensure_ascii=False, indent=0)
    b = load()
    for name, f in [("UD-UT test", data("UD_Uzbek-UT", "uz_ut-ud-test.conllu")),
                    ("UzUDT test", data("UD_Uzbek-UzUDT", "uz_uzudt-ud-test.conllu"))]:
        print(name, *accuracy(b, read_conllu(f)))
