# nlp-sentence-segmenter
This project will investigate how accurately a rule-assisted algorithm can divide raw English text into individual sentences and identify the main sources of errors. The goal is to determine whether additional rules improve sentence segmentation and which types of text remain difficult to process.

Linux / macOS:
> python3 -m venv .venv
> source .venv/bin/activate
> pip install -r requirements.txt
> python -m spacy download en_core_web_sm
> python evaluate.py [dataset] [max_rows] [first|second]
dataset/train-00000-of-00001.parquet second

Windows PowerShell:
> python -m venv .venv
> .venv\Scripts\Activate.ps1
> pip install -r requirements.txt
> python -m spacy download en_core_web_sm
> python evaluate.py [dataset] [max_rows] [first|second]

Example ouput:
> python evaluate.py dataset/train-00000-of-00001.parquet second

rows used: 22870 (skipped 0 misaligned) | gold sentences: 76365

system                         pred sents       P       R      F1       TP       FP       FN
baseline                           103268   0.521   0.783   0.626    41906    38492    11585
no rules (candidates only)         106244   0.531   0.827   0.646    44238    39136     9253
+ abbreviations (cumulative 1)      78872   0.778   0.815   0.796    43588    12414     9903
+ decimal (cumulative 2)            78696   0.778   0.812   0.795    43442    12384    10049
+ punctuation (cumulative 3)        76266   0.798   0.796   0.797    42592    10804    10899
+ repeated (cumulative 4)           75973   0.802   0.796   0.799    42569    10534    10922
+ context (cumulative 5)            68574   0.821   0.701   0.757    37521     8183    15970
all minus abbreviations             90695   0.561   0.712   0.628    38072    29753    15419
all minus decimal                   68742   0.821   0.704   0.758    37665     8207    15826
all minus punctuation               70265   0.806   0.714   0.757    38204     9191    15287
all minus repeated                  68714   0.819   0.702   0.756    37532     8312    15959
all minus context                   75973   0.802   0.796   0.799    42569    10534    10922
ALL RULES                           68574   0.821   0.701   0.757    37521     8183    15970
punkt                               85834   0.697   0.820   0.753    43867    19097     9624
spacy                               95685   0.649   0.884   0.749    47280    25535     6211

wrote errors.txt (examples + most common tokens before each error)