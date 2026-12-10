import re
import json
import sys
from typing import List

import spacy

# spaCy sentence splitter (dependency parse based)
# same input/output behavior as basic_ver.py and rule_assisted_ver.py

# spaCy model to use, or "sentencizer" for the fast rule-based splitter (no download needed)
MODEL = "en_core_web_sm"

_nlp = None


# loads the spaCy pipeline once
def get_nlp():
    global _nlp
    if _nlp is None:
        if MODEL == "sentencizer":
            _nlp = spacy.blank("en")
            _nlp.add_pipe("sentencizer")
        else:
            try:
                # keep the parser, it is what decides sentence boundaries
                _nlp = spacy.load(MODEL, disable=["ner", "lemmatizer", "attribute_ruler"])
            except OSError:
                sys.exit(
                    f"spaCy model '{MODEL}' not found. Install it with:\n"
                    f"  python -m spacy download {MODEL}"
                )
    return _nlp


# splits text into sentences, one paragraph at a time so large files don't hit nlp.max_length
def spacy_split(text: str) -> List[str]:
    if not text or not text.strip():
        return []

    nlp = get_nlp()
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]

    sents = []
    for doc in nlp.pipe(paragraphs, batch_size=50):
        for s in doc.sents:
            clean = re.sub(r"\s+", " ", s.text).strip()
            if clean:
                sents.append(clean)

    return sents

# a paragraph is a run of text with no blank line inside it
PARAGRAPH = re.compile(r"(?:[^\n]|\n(?!\s*\n))+")


# (start, end) character span of every sentence in the original text
# processed one paragraph at a time so large files don't hit nlp.max_length
def sentence_spans(text: str) -> list:
    if not text or not text.strip():
        return []

    nlp = get_nlp()
    paras = [m for m in PARAGRAPH.finditer(text) if m.group(0).strip()]

    spans = []
    for m, doc in zip(paras, nlp.pipe([m.group(0) for m in paras], batch_size=50)):
        for s in doc.sents:
            if s.text.strip():
                spans.append((m.start() + s.start_char, m.start() + s.end_char))

    return spans


# character offsets where a new sentence starts, used by evaluate.py
def spacy_boundaries(text: str) -> List[int]:
    return [a for a, _ in sentence_spans(text)][1:]


# mock text test run by default if no input is given when called
def demo():
    sample_text = (
        "This is a horrible allegory for? whatever is on the other end. "
        "Your heart can belong to Revachol or it can belong to darkness. As long as it's torn between them it's broken and useless. "
        "Face it, bröther! No one's got the *willpower* to build her up again. They won't do what has to be done. "
        "What was *that*? Did you just *flinch* before your own reflection?"
    )

    print("Raw Sample Text")
    print(sample_text.strip())
    print("\nspaCy Segmented Sentences")

    sents = spacy_split(sample_text)
    for idx, sent in enumerate(sents, 1):
        print(f"[{idx:02d}] {sent}")

    print(f"\nTotal sentences: {len(sents)}")


# reads a text file, prints the sentences, saves them as json if an output path is given
def process_file(input_filepath: str, output_json_path: str = None) -> List[str]:
    with open(input_filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    sents = spacy_split(text)

    print("spaCy Segmented Sentences")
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