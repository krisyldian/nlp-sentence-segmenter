import re
import sys
import json
from typing import Dict, List

"""
rule-assisted sentence splitter
prevent splitting before sentence ends, works just like basic_Ver.py except with a few rules:
     abbreviations,
     decimal points,
     punctuation in quoted text,
     repeated punctuation,
     context
each rule can be toggled on/off for evaluation
"""

RULES = ["abbreviations", "decimal", "punctuation", "repeated", "context"]

# ABBREVIATIONS

# titles, honorifics, govt. or military ranks, organizational, all usually followed by a name
# months, common legal and latin abbreviations
ABBREVIATIONS = {"mr", "mrs", "ms", "mx", "dr", "prof", "rev", "hon", "pres",
                 "gov", "sen", "rep", "atty", "esq", "supt", "pvt", "cpl", "sgt",
                 "lt", "capt", "maj", "col", "brig", "gen", "adm", "cmdr",
                 "st", "mt", "ft", "dept", "div", "univ", "est",
                 "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
                 "v", "vs", "cf", "eg", "ie", "ex", "et", "al", "seq",
                 "id", "ibid", "infra", "supra", "approx", "misc", "ref", "trans",
                 "cir", "ct", "dist", "app", "stat", "supp", "reg",
                 "proc", "evid", "crim", "civ", "fam", "prob", "bankr",
                 "cert", "affd", "revd", "remd", "reh", "pet", "resp",
                 "pl", "def", "op", "opin", "f", "so", "nw", "sw"
}

SENTENCE_ENDING_ABBREVIATIONS = { "inc", "co", "corp", "ltd", "llc", "llp", "jr", "sr", "etc",
                                  "us", "se", "ne"
}

NUMBER_ABBREVIATIONS = {"no", "nos", "p", "pp", "fig", "figs", "sec", "secs",
                        "art", "arts", "ch", "chs", "vol", "vols", "para", "paras",
                        "col", "cols", "ed", "eds", "pt", "pts"
}

# common words used to start a sentence to handle cases such as "U.S. This is America"
SENTENCE_STARTERS = {"the", "a", "an", "in", "it", "he", "she", "they", "we", "this",
                     "that", "however", "but", "and", "on", "at", "for", "if", "as"}


# POTENTIAL SPLIT POINTS

# a run of . ? ! or an ellipsis plus any closing quotes followed by whitespace
# repeated punctuation like "?!" or "..." is one candidate, not multiple
CANDIDATE = re.compile(r'[.?!\u2026]+["\'\u201d\u2019)\]]*(?=\s)')

# dotted acronyms have the final period as the candidate
DOTTED_ACRONYM = re.compile(r'^(?:[A-Za-z]\.)+[A-Za-z]$')

OPENERS = '"\u201c\u2018\'(['

# HELPERS

# whitespace separated token
def next_token(text: str, pos: int) -> str:
    m = re.compile(r'\s*(\S+)').match(text, pos)
    return m.group(1) if m else ""


# word before end
# dotted acronym: strip trailing dots
def word_before(text: str, end: int) -> str:
    m = re.search(r"([A-Za-z][A-Za-z.]*)$", text[max(0, end - 40):end])
    return m.group(1) if m else ""


# checks for unmatched quotes, parenthesis, bracket - returns True if pos is inside
# only looks back to the last paragraph break in the event of noisy text
# where unmatched bracket/etc. will just suppress a later split
def inside_quote_or_paren(text: str, pos: int, window: int = 400) -> bool:
    start = max(text.rfind("\n\n", max(0, pos - window), pos) + 1, pos - window, 0)
    seg = text[start:pos]
    if seg.count("(") > seg.count(")") or seg.count("[") > seg.count("]"):
        return True
    if seg.count("\u201c") > seg.count("\u201d"):
        return True
    if seg.count('"') % 2 == 1:
        return True
    return False


# RULE CHECKING

# decides whether candidate punctuation mark truly ends a sentence
# returns False as soon as any enabled rule rejects the split
def is_boundary(text: str, m: re.Match, rules: set) -> bool:
    core = re.match(r'[.?!\u2026]+', m.group(0)).group(0)
    nxt = next_token(text, m.end())
    word = word_before(text, m.start())
    key = word.replace(".", "").lower()
    after = nxt.lstrip(OPENERS)
    next_upper = after[:1].isupper()
    next_word = re.sub(r'[^a-z]', '', after.lower())

    # abbreviations
    if "abbreviations" in rules and core == ".":
        if DOTTED_ACRONYM.match(word):
            if next_word not in SENTENCE_STARTERS:
                return False
        elif key in SENTENCE_ENDING_ABBREVIATIONS:
            if not next_upper:
                return False
        elif key in ABBREVIATIONS:
            return False
        elif key in NUMBER_ABBREVIATIONS and nxt[:1].isdigit():
            return False
        elif len(word) == 1 and word.isupper():
            return False

    # decimal
    if "decimal" in rules and core == ".":
        if text[m.start() - 1:m.start()].isdigit() and nxt[:1].isdigit():
            return False

    # punctuation in text enclosed in quotation marks, parenthesis, or brackets
    if "punctuation" in rules and inside_quote_or_paren(text, m.end()):
        return False

    # repeated
    if "repeated" in rules and len(core) >= 2 and core[-1] in ".\u2026" and not next_upper:
        return False

    # context: look at whats after the punctuation
    if "context" in rules:
        first = after[:1]
        if first and first.islower():
            return False
        if first and not (first.isalnum() or first in OPENERS):
            return False

    return True


# SPLITTING

# character offsets where new sentence starts
def boundaries(text: str, rules=RULES) -> List[int]:
    rules = set(rules)
    return [m.end() for m in CANDIDATE.finditer(text) if is_boundary(text, m, rules)]


# split at every [.?!] + whitespace
def baseline_boundaries(text: str) -> List[int]:
    return [m.start() for m in re.finditer(r'(?<=[.?!])\s+', text)]


def segment(text: str, rules=RULES) -> List[str]:
    if not text or not text.strip():
        return []

    cuts = [0] + boundaries(text, rules) + [len(text)]
    sents = [text[a:b].strip() for a, b in zip(cuts, cuts[1:])]

    return [s for s in sents if s]


# mock text test run by default if no input is given when called
def demo():
    sample = (
        'Mr. Harry says, "this is a horrible allegory for?",  whatever is on the other end. '
        'Your heart can belong to Revachol not to the U.S. Treasury. Dr. Smith only gave you 3.24 real!! '
        'Face it, bröther... Wild Pines Inc. is just no. 5 grimy laborslop. What?! '
        'What was!? You watch (silently, ever so silently) and you free the reflection.'
    )

    for name, rules in [("no rules", []), ("all rules", RULES)]:
        sents = segment(sample, rules)
        print(f"--- {name}: {len(sents)} sentences")
        for idx, sent in enumerate(sents, 1):
            print(f"[{idx:02d}] {sent}")


# reads a text file, prints sentences, saves them as json if output path is given
def process_file(input_filepath: str, output_json_path: str = None) -> List[str]:
    with open(input_filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    sents = segment(text)

    print("Rule-Assisted Segmented Sentences")
    for idx, sent in enumerate(sents, 1):
        print(f"[{idx:02d}] {sent}")
    print(f"\nTotal sentences: {len(sents)}")

    if output_json_path:
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump({"sentences": sents}, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(sents)} sentences to {output_json_path}")

    return sents


# run python "file.py" input.txt [output.json]
# if no arguments, run demo
if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else None
        process_file(input_file, output_file)
    else:
        demo()