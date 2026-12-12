"""Character-level Transformer lemmatizer (Wu, Cotterell & Hulden 2021 style), trained from scratch.
Input: lower-cased word characters, optionally preceded by a UPOS token; output: lemma characters.
Usage: python char_transformer.py --train T.conllu --dev D.conllu --test X.conllu[,Y.conllu] --out PREFIX [--pos] [--seed S]
Writes PREFIX_<i>.tsv with form, gold lemma, upos, predicted lemma for every token of each test file."""
import argparse, math, random, sys, time, unicodedata, re
import torch, torch.nn as nn

def norm(s):
    s = unicodedata.normalize("NFC", s).lower()
    return re.sub("[ʻʼ’‘'`´]", "‘", s)

def read(path):
    out, sent = [], []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            if sent: out.append(sent); sent = []
            continue
        if line.startswith("#"): continue
        c = line.split("\t")
        if "-" in c[0] or "." in c[0]: continue
        sent.append((c[1], c[2], c[3]))
    if sent: out.append(sent)
    return out

PAD, BOS, EOS, UNK = 0, 1, 2, 3
class Vocab:
    def __init__(self, seqs):
        self.itos = ["<pad>", "<s>", "</s>", "<unk>"] + sorted({t for s in seqs for t in s})
        self.stoi = {t: i for i, t in enumerate(self.itos)}
    def enc(self, s): return [self.stoi.get(t, UNK) for t in s]

class PosEnc(nn.Module):
    def __init__(self, d, n=256):
        super().__init__()
        pe = torch.zeros(n, d); pos = torch.arange(n).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
    def forward(self, x): return x + self.pe[: x.size(1)]

class Model(nn.Module):
    def __init__(self, ns, nt, d=256, h=4, L=4, ff=1024, dr=0.3):
        super().__init__()
        self.d = d
        self.se, self.te = nn.Embedding(ns, d, padding_idx=PAD), nn.Embedding(nt, d, padding_idx=PAD)
        self.pe = PosEnc(d)
        self.tf = nn.Transformer(d, h, L, L, ff, dr, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, nt)
    def forward(self, src, tgt):
        sm, tm = src == PAD, tgt == PAD
        causal = self.tf.generate_square_subsequent_mask(tgt.size(1))
        y = self.tf(self.pe(self.se(src) * math.sqrt(self.d)), self.pe(self.te(tgt) * math.sqrt(self.d)),
                    tgt_mask=causal, src_key_padding_mask=sm, tgt_key_padding_mask=tm, memory_key_padding_mask=sm)
        return self.out(y)
    @torch.no_grad()
    def greedy(self, src, maxlen=40):
        sm = src == PAD
        mem = self.tf.encoder(self.pe(self.se(src) * math.sqrt(self.d)), src_key_padding_mask=sm)
        ys = torch.full((src.size(0), 1), BOS, dtype=torch.long)
        done = torch.zeros(src.size(0), dtype=torch.bool)
        for _ in range(maxlen):
            causal = self.tf.generate_square_subsequent_mask(ys.size(1))
            y = self.tf.decoder(self.pe(self.te(ys) * math.sqrt(self.d)), mem, tgt_mask=causal, memory_key_padding_mask=sm)
            nxt = self.out(y[:, -1]).argmax(-1)
            nxt[done] = PAD
            ys = torch.cat([ys, nxt.unsqueeze(1)], 1)
            done |= nxt == EOS
            if done.all(): break
        return ys[:, 1:]

def pad(seqs):
    m = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (m - len(s)) for s in seqs])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train"); ap.add_argument("--dev"); ap.add_argument("--test"); ap.add_argument("--out")
    ap.add_argument("--pos", action="store_true"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=150); ap.add_argument("--ckpt", default=None); ap.add_argument("--budget", type=float, default=1e9); ap.add_argument("--const_lr", action="store_true"); ap.add_argument("--dropout", type=float, default=0.3); ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=3); ap.add_argument("--ff", type=int, default=512); ap.add_argument("--threads", type=int, default=1); ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    def src_of(f, u): return ([f"<{u}>"] if a.pos else []) + list(norm(f))
    def items(path):
        return [(src_of(f, u), list(norm(l)), f, l, u) for s in read(path) for f, l, u in s]
    tr, dv = items(a.train), items(a.dev)
    types = sorted({(tuple(s), tuple(t)) for s, t, *_ in tr})
    sv, tv = Vocab([s for s, _ in types] + [s for s, *_ in dv]), Vocab([t for _, t in types])
    data = [(sv.enc(s), [BOS] + tv.enc(t) + [EOS]) for s, t in types]
    model = Model(len(sv.itos), len(tv.itos), d=a.d, L=a.layers, ff=a.ff, dr=a.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.98))
    steps_per_epoch = math.ceil(len(data) / a.batch); warm = 4 * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, (lambda st: min(1.0, (st + 1) / warm)) if a.const_lr else (lambda st: min(1.0, (st + 1) / warm) * min(1.0, math.sqrt(warm / (st + 1)))))
    crit = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)

    def predict(its):
        model.eval(); outs = []
        for i in range(0, len(its), 256):
            chunk = its[i:i + 256]
            ys = model.greedy(pad([sv.enc(s) for s, *_ in chunk]))
            for row in ys.tolist():
                chars = []
                for t in row:
                    if t in (EOS, PAD): break
                    chars.append(tv.itos[t] if t > UNK else "")
                outs.append("".join(chars))
        model.train(); return outs
    def acc(its):
        p = predict(its); return sum(x == "".join(t) for x, (_, t, *_) in zip(p, its)) / len(its)

    best, best_state, bad, t0, start = -1, None, 0, time.time(), 1
    import os
    if a.ckpt and os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        best, best_state, bad, start = ck['best'], ck['best_state'], ck['bad'], ck['epoch'] + 1
        random.setstate(ck['rng']); torch.set_rng_state(ck['trng'])
        print('resumed at epoch', start, 'best', best, flush=True)
    finished = True
    for ep in range(start, a.epochs + 1):
        random.shuffle(data); tot = 0
        for i in range(0, len(data), a.batch):
            b = data[i:i + a.batch]
            src, tgt = pad([s for s, _ in b]), pad([t for _, t in b])
            logits = model(src, tgt[:, :-1])
            loss = crit(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item()
        if ep % 5 == 0 or ep == 1:
            d = acc(dv)
            print(f"epoch {ep} loss {tot / steps_per_epoch:.3f} dev {100 * d:.2f} ({time.time() - t0:.0f}s)", flush=True)
            if d > best:
                best, bad = d, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 5
                if bad >= a.patience: break
            if a.ckpt:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), best=best, best_state=best_state,
                                bad=bad, epoch=ep, rng=random.getstate(), trng=torch.get_rng_state()), a.ckpt)
            if time.time() - t0 > a.budget:
                finished = False; print('budget reached, stopping at epoch', ep, flush=True); break
    if not finished:
        return
    model.load_state_dict(best_state)
    print(f"best dev {100 * best:.2f}", flush=True)
    for i, tp in enumerate(a.test.split(",")):
        its = items(tp); p = predict(its)
        with open(f"{a.out}_{i}.tsv", "w", encoding="utf-8") as fh:
            for (s, t, f, l, u), x in zip(its, p):
                fh.write(f"{f}\t{l}\t{u}\t{x}\n")

if __name__ == "__main__":
    main()
