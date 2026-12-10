import re
import sys
from collections import Counter
from typing import Callable, Dict, List, Set, Tuple

from rule_assisted_ver import RULES, baseline_boundaries, boundaries

"""
sentence splitter evaluation
scores the baseline and the rule-assisted splitter against the gold sentence tags in the parquet row by row

each row's input is the raw text, output is the same text with <|sentence|> and <|paragraph|> tags
a boundary is the character offset in the input where a new sentence starts
whitespace is ignored when comparing, so " Coupons" and "Coupons" count as the same boundary

reports precision, recall and F1 for:
     baseline,
     candidate regex with no rules,
     rules added one at a time (cumulative),
     every rule left out in turn (leave-one-out),
     all rules,
     NLTK Punkt
     spaCy
"""

# TAGS

SENTENCE_TAG = "<|sentence|>"
PARAGRAPH_TAG = "<|paragraph|>"
TAG = re.compile(r"<\|(?:sentence|paragraph)\|>")


# HELPERS

# offset b moved left past any whitespace, so whitespace placement doesn't matter
def norm(text: str, b: int) -> int:
    return len(text[:b].rstrip())


# true if b is a real split inside the text, not the very start or end
def valid(text: str, b: int) -> bool:
    return 0 < b < len(text.rstrip())


# precision, recall, f1 from true positives, false positives, false negatives
def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# GOLD AND PREDICTED BOUNDARIES

# walks the tagged output, only sentence tags are boundaries
# both kinds of tag are skipped when counting characters of the real text
def gold_boundaries(inp: str, out: str) -> Set[int]:
    cuts, pos = set(), 0

    for piece in re.split(r"(<\|sentence\|>|<\|paragraph\|>)", out):
        if piece == SENTENCE_TAG:
            n = norm(inp, pos)
            if valid(inp, n):
                cuts.add(n)
        elif piece == PARAGRAPH_TAG:
            continue
        else:
            pos += len(piece)

    return cuts


# boundaries from a splitter, converted to the same normalised offsets as the gold
def pred_boundaries(inp: str, fn: Callable[[str], List[int]]) -> Set[int]:
    return {n for n in (norm(inp, b) for b in fn(inp)) if valid(inp, n)}


# SYSTEMS

# every splitter that gets scored
def build_systems() -> Dict[str, Callable[[str], List[int]]]:
    systems = {
        "baseline": baseline_boundaries,
        "no rules (candidates only)": lambda t: boundaries(t, []),
    }

    # incremental: add one rule at a time
    for i in range(1, len(RULES) + 1):
        rs = RULES[:i]
        systems[f"+ {rs[-1]} (cumulative {i})"] = lambda t, rs=rs: boundaries(t, rs)

    # leave-one-out: does any single rule hurt
    for r in RULES:
        rs = [x for x in RULES if x != r]
        systems[f"all minus {r}"] = lambda t, rs=rs: boundaries(t, rs)

    systems["ALL RULES"] = lambda t: boundaries(t, RULES)
    systems.update(optional_systems())
    return systems

# punkt and spaCy are only scored if their libraries (and the spaCy model) are installed
def optional_systems() -> Dict[str, Callable[[str], List[int]]]:
    extra = {}

    try:
        from punkt_splitter import punkt_boundaries, ensure_data
        ensure_data()
        extra["punkt"] = punkt_boundaries
    except ImportError:
        print("skipping punkt (pip install nltk)")

    try:
        from spacy_splitter import spacy_boundaries, get_nlp
        get_nlp()
        extra["spacy"] = spacy_boundaries
    except ImportError:
        print("skipping spacy (pip install spacy)")
    except SystemExit as e:
        print(f"skipping spacy: {e.code}")

    return extra


# EVALUATION

# writes example false splits and missed splits to errors.txt
# also counts the words right before each error, to show which abbreviations to add
def write_errors(false_splits: list, missed_splits: list, n_examples: int = 40):
    with open("errors.txt", "w", encoding="utf-8") as f:
        for title, items in [("false splits (predicted, not in gold)", false_splits),
                             ("missed splits (in gold, not predicted)", missed_splits)]:
            f.write(f"==== {title}: {len(items)} total ====\n")
            common = Counter((t[max(0, b - 12):b].split() or [""])[-1] for t, b in items)
            f.write("most common preceding tokens: " + str(common.most_common(25)) + "\n\n")
            for t, b in items[:n_examples]:
                f.write(repr(t[max(0, b - 60):b]) + "  ||  " + repr(t[b:b + 60]) + "\n")
            f.write("\n")
    print("\nwrote errors.txt (examples + most common tokens before each error)")


# scores every system on the rows, prints a table
# rows are (input, output) pairs, errors for dump_errors_for are written to errors.txt
def evaluate(rows: List[Tuple[str, str]], systems: Dict[str, Callable], dump_errors_for: str = None):
    usable = [(i, o) for i, o in rows if TAG.sub("", o) == i]
    skipped = len(rows) - len(usable)

    gold = [gold_boundaries(i, o) for i, o in usable]
    n_gold = sum(o.count(SENTENCE_TAG) + 1 for _, o in usable)

    print(f"rows used: {len(usable)} (skipped {skipped} misaligned) | gold sentences: {n_gold}\n")
    print(f"{'system':<30}{'pred sents':>11}{'P':>8}{'R':>8}{'F1':>8}{'TP':>9}{'FP':>9}{'FN':>9}")

    false_splits, missed_splits = [], []

    for name, fn in systems.items():
        tp = fp = fn_count = n_pred = 0

        for (inp, _), g in zip(usable, gold):
            p = pred_boundaries(inp, fn)
            tp += len(p & g)
            fp += len(p - g)
            fn_count += len(g - p)
            n_pred += len(p) + 1

            if name == dump_errors_for:
                false_splits += [(inp, b) for b in sorted(p - g)]
                missed_splits += [(inp, b) for b in sorted(g - p)]

        P, R, F = prf(tp, fp, fn_count)
        print(f"{name:<30}{n_pred:>11}{P:>8.3f}{R:>8.3f}{F:>8.3f}{tp:>9}{fp:>9}{fn_count:>9}")

    if dump_errors_for:
        write_errors(false_splits, missed_splits)


# mock rows test run by default if no input is given when called
def demo():
    s, p = SENTENCE_TAG, PARAGRAPH_TAG
    tagged = [
        p + 'Mr. Harry says, "this is a horrible allegory for?",  whatever is on the other end.' + s + ' "Is it done?!" she asked.'
          + p + 'What was!?' + s + ' Face it, bröther... Wild Pines Inc. is just no. 5 grimy laborslop.',
        'Your heart can belong to Revachol.' + s + ' You watch (silently, ever so silently) and you free the reflection.',
    ]
    rows = [(TAG.sub("", t), t) for t in tagged]
    evaluate(rows, build_systems(), dump_errors_for="ALL RULES")


# reads the parquet and scores every system on it
def process_file(parquet_path: str, max_rows: int = None, half: str = None):
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    mid = len(df) // 2
    if half == "second":
        df = df.iloc[mid:]
    elif half == "first":
        df = df.iloc[:mid]
    if max_rows:
        df = df.head(max_rows)

    evaluate(list(zip(df["input"], df["output"])), build_systems(), dump_errors_for="ALL RULES")


# run python evaluate.py dataset.parquet [max_rows] [first|second]
# if no arguments, run demo
if __name__ == "__main__":
    if len(sys.argv) > 1:
        parquet_file = sys.argv[1]
        max_rows, half = None, None
        for arg in sys.argv[2:]:
            if arg in ("first", "second"):
                half = arg
            else:
                max_rows = int(arg)
        process_file(parquet_file, max_rows, half)
    else:
        demo()