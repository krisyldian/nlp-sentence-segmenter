import re
import json
import sys
from typing import List

# basic baseline sentence splitter
# splits text after [ ".", "?", "!" ] if whitespace after
def baseline(text: str) -> List[str]:
    if not text or not text.strip():
        return []

    pattern = r'(?<=[.?!])\s+'
    raw_sents = re.split(pattern, text.strip())
    sents = [s.strip() for s in raw_sents if s.strip()]

    return sents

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
    print("\nBaseline Segmented Sentences")

    sents = baseline(sample_text)
    for idx, sent in enumerate(sents, 1):
        print(f"[{idx:02d}] {sent}")

    print(f"\nTotal sentences: {len(sents)}")


# reads a text file, prints the sentences, saves them as json if an output path is given
def process_file(input_filepath: str, output_json_path: str = None) -> List[str]:
    with open(input_filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    sents = baseline(text)

    print("Baseline Segmented Sentences")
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