"""
script used to compile .parquet file from ALEA Legal Benchmark dataset into
two .txt files, one for the raw English text and one for the locations of each
sentence boundary
"""

import pandas as pd

df = pd.read_parquet("train-00000-of-00001.parquet")

with open("raw_text.txt", "w", encoding="utf-8") as raw, \
     open("boundaries.txt", "w", encoding="utf-8") as bound:

    for _, row in df.iterrows():
        raw.write(row["input"] + "\n")

        boundaries = []
        position = 0

        for part in row["output"].split("<|sentence|>"):
            position += len(part)
            boundaries.append(position)

        for boundary in boundaries:
            bound.write(str(boundary) + "\n")
