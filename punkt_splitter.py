"""
Punkt sentence splitter

python punkt_splitter.py input.txt
or
python punkt_splitter.py input.txt output.txt
"""
import re
import json
import sys
from typing import List

import nltk
from nltk.tokenize import sent_tokenize

def ensure_data():
    for path, name in [("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)

def punkt(text: str, language: str = "english") -> List[str]:
    if not text or not text.strip():
        return []

    ensure_data()
    raw_sents = sent_tokenize(text.strip(), language=language)
    sents = [re.sub(r"\s+", " ", s).strip() for s in raw_sents]

    return [s for s in sents if s]


# (start, end) character span of every sentence in the original text
# sent_tokenize returns exact slices of the text, so each one is located by searching forward
def sentence_spans(text: str, language: str = "english") -> list:
    if not text or not text.strip():
        return []

    ensure_data()
    spans, pos = [], 0
    for sent in sent_tokenize(text, language=language):
        start = text.find(sent, pos)
        if start == -1:
            continue
        pos = start + len(sent)
        spans.append((start, pos))

    return spans

# character offsets where a new sentence starts, used by evaluate.py
def punkt_boundaries(text: str, language: str = "english") -> List[int]:
    return [a for a, _ in sentence_spans(text, language)][1:]

def process_file(input_filepath: str, output_json_path: str = None) -> List[str]:
    with open(input_filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    sents = punkt(text)

    print("Punkt Segmented Sentences")
    for idx, sent in enumerate(sents, 1):
        print(f"[{idx:02d}] {sent}")
    print(f"\nTotal sentences: {len(sents)}")

    if output_json_path:
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump({"sentences": sents}, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(sents)} sentences to {output_json_path}")

    return sents

if __name__ == "__main__":
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    process_file(input_file, output_file)