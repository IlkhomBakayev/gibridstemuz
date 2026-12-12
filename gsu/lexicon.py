"""Lexicon D for GibridStemUz, built from MorphoDb (wfroottab, wftab, lextab).

D maps a normalised word to a set of coarse POS tags. Sources:
  * wfroottab (76,978 headwords): infinitives in -moq/-mak give VERB stems; other entries get the
    unknown-nominal tag 'X' unless another source gives a POS;
  * wftab (7,856 derived forms): POS of the derived form (idlex) and of its root (idlexroot);
  * a closed-class list (pronouns, postpositions, conjunctions, particles) written by hand.
Multiword entries (with spaces) are kept separately and are not used for token analysis.
"""
import json, re, unicodedata

POSMAP = {"ot": "NOUN", "sifat": "ADJ", "son": "NUM", "ravish": "ADV", "olmosh": "PRON",
          "fe'l": "VERB", "undov": "INTJ", "taqlid": "X", "modal": "ADV", "bog'lovchi": "CCONJ"}

_AP = re.compile("[ʻʼ’‘'`´]")
def norm(s: str) -> str:
    """NFC, lower case; apostrophe after o/g -> U+2018 (o‘, g‘), any other apostrophe -> U+2019."""
    s = unicodedata.normalize("NFC", s).lower()
    out = []
    for i, ch in enumerate(s):
        if _AP.match(ch):
            out.append("‘" if i > 0 and s[i - 1] in "og" else "’")
        else:
            out.append(ch)
    return "".join(out)

def key(s: str) -> str:
    """Comparison key used in evaluation: all apostrophes identical."""
    return _AP.sub("‘", norm(s))

CLOSED = {
    "PRON": "men sen u biz siz ular bu shu o‘sha ana mana kim nima qaysi qanday qancha necha o‘z "
            "hamma barcha har hech birov kimdir nimadir qayer qayerda shular bular ular".split(),
    "ADP": "bilan uchun kabi singari sari tomon qadar sayin bo‘ylab orqali haqida to‘g‘risida "
           "keyin oldin so‘ng beri tashqari boshqa ko‘ra qarab yarasha".split(),
    "CCONJ": "va hamda ham yoki yo biroq lekin ammo balki chunki agar garchi toki".split(),
    "PART": "ham faqat xuddi hatto aynan emas yo‘q ha mi chi ku-ku".split(),
    "AUX": "edi ekan emish emas".split(),
}

class Lexicon:
    def __init__(self, path_json: str, extra_exclude=None):
        T = json.load(open(path_json, encoding="utf-8"))
        lex = {r["id"]: POSMAP.get(r["lexname"], "X") for r in T["lextab"]}
        self.pos = {}          # word -> set(POS)
        self.multiword = set()
        self.infinitive = {}   # verb stem -> infinitive headword
        self.source = {}       # word -> 'root' / 'derived' / 'closed'
        exclude = set(extra_exclude or ())
        def add(w, p, src):
            w = norm(w)
            if not w or w in exclude:
                return
            self.pos.setdefault(w, set()).add(p)
            self.source.setdefault(w, src)
        for r in T["wfroottab"]:
            w = norm(r["words"])
            if " " in w:
                self.multiword.add(w); continue
            if w.endswith(("moq", "mak")) and len(w) > 4:
                stem = w[:-3]
                if stem in exclude:
                    continue
                add(stem, "VERB", "root"); self.infinitive[stem] = w
            else:
                add(w, "X", "root")
        for r in T["wftab"]:
            add(r["wf"], lex.get(r["idlex"], "X"), "derived")
            add(r["wroot"], lex.get(r["idlexroot"], "X"), "derived")
        for p, ws in CLOSED.items():
            for w in ws:
                add(w, p, "closed")
        # an entry tagged X (unknown nominal) that also has a real POS keeps only the real POS
        for w, ps in self.pos.items():
            if len(ps) > 1 and "X" in ps:
                ps.discard("X")

    def __contains__(self, w):
        return w in self.pos

    def get(self, w):
        return self.pos.get(w, set())

    def nominal(self, w):
        return bool(self.pos.get(w, set()) - {"VERB"})

    def verbal(self, w):
        return "VERB" in self.pos.get(w, set())

    def __len__(self):
        return len(self.pos)
