import re
import json
import sys
from typing import List

# basic baseline sentence splitter
# splits text after [ ".", "?", "!" ] if whitespace after
def split_sentences_baseline(text: str) -> List[str]:
    if not text or not text.strip():
        return []

    pattern = r'(?<=[.?!])\s+'
    raw_sentences = re.split(pattern, text.strip())
    sentences = [s.strip() for s in raw_sentences if s.strip()]

    return sentences

# mock text test
def run_demo():
    sample_text = (
        "This is a horrible allegory for? whatever is on the other end. "
        "Your heart can belong to Revachol or it can belong to darkness. As long as it's torn between them it's broken and useless. "
        "Face it, bröther! No one's got the *willpower* to build her up again. They won't do what has to be done. "
        "What was *that*? Did you just *flinch* before your own reflection?"
    )

    print("RAW TEXT")
    print(sample_text.strip())
    print("\nBASELINE SEGMENTED SENTENCES")

    sentences = split_sentences_baseline(sample_text)
    for idx, sentence in enumerate(sentences, 1):
        print(f"[{idx:02d}] {sentence}")

    print(f"\nTotal sentences: {len(sentences)}")


# reads a text file, prints the sentences, saves them as json if an output path is given
def process_file(input_filepath: str, output_json_path: str = None) -> List[str]:
    with open(input_filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    sentences = split_sentences_baseline(text)

    print("BASELINE SEGMENTED SENTENCES")
    for idx, sentence in enumerate(sentences, 1):
        print(f"[{idx:02d}] {sentence}")
    print(f"\nTotal sentences: {len(sentences)}")

    if output_json_path:
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump({"sentences": sentences}, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(sentences)} sentences to {output_json_path}")

    return sentences


# run python "file.py" input.txt [output.json]
# if no arguments, run demo
if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else None
        process_file(input_file, output_file)
    else:
        run_demo()