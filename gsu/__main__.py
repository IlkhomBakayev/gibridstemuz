"""Command line: python -m gsu "Matn ..."   or   echo "matn" | python -m gsu   [--tsv] [--freq FILE]"""
import argparse, sys, json
from .api import load

def main():
    ap = argparse.ArgumentParser(prog="python -m gsu", description="GibridStemUz: stems and lemmas of Uzbek words")
    ap.add_argument("text", nargs="*", help="text to analyse (read from stdin if omitted)")
    ap.add_argument("--freq", help="word-frequency file for PAV (word<TAB>count or Leipzig *-words.txt)")
    ap.add_argument("--json", action="store_true", help="JSON lines instead of a table")
    a = ap.parse_args()
    g = load(freq=a.freq)
    lines = [" ".join(a.text)] if a.text else sys.stdin.read().splitlines()
    if not a.json:
        print("token\tstem\tlemma\tud_lemma\tpos\taffixes")
    for line in lines:
        if not line.strip():
            continue
        for t in g.analyse_text(line):
            if a.json:
                print(json.dumps(t, ensure_ascii=False))
            else:
                print("\t".join([t["token"], t["stem"], t["lemma"], t["ud_lemma"], t["pos"], "+".join(t["affixes"])]))

if __name__ == "__main__":
    main()
