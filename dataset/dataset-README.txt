Dataset: https://huggingface.co/datasets/alea-institute/alea-legal-benchmark-sentence-paragraph-boundaries/tree/main/data

compile_text_and_boundaries.py was used to convert the .parquet file into the two .txt files to be used for the project. This program required use of the pandas package as noted in requirements.txt

raw_text.txt: the raw English text

boundaries.txt: the character indices of each sentence boundary corresponding to raw text.txt