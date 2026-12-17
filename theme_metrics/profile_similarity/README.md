# Offline comparison against three profiles

Use `tqv_similarity.py` to score a communication against any three characteristics. Each profile is a local document that describes one characteristic in its own terms. Inputs and profiles can be UTF-8 TXT, Markdown, DOCX or PDFs with extractable text. Scanned PDFs need OCR first.

## Business communication example

| Profile | Question it answers |
| --- | --- |
| Benefits | What business problem is being addressed, and what practical improvement would resolving it deliver? |
| Features | What capabilities or delivery mechanisms make the proposed approach possible? |
| Budgetary | What does the approach cost, and how does that compare with its financial return or the cost of leaving the problem unresolved? |

The example includes three profile documents, a product proposal and sentence labels. A sentence about automated reminders and fewer customer follow-ups can match Features and Benefits. A passage about money saved or losses avoided can match Budgetary alongside any operational benefit it describes.

## Set up for offline use

Use Python 3.12 and a local Sentence Transformers model directory. In a virtual environment on a connected machine, run the following. The example uses POSIX shell syntax.

```bash
python -m pip install -r requirements.txt
hf download sentence-transformers/all-MiniLM-L6-v2 \
  config.json config_sentence_transformers.json modules.json sentence_bert_config.json \
  special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt \
  1_Pooling/config.json model.safetensors \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --local-dir models/all-MiniLM-L6-v2
  
  
  
```
## windows prompt single line 

hf download sentence-transformers/all-MiniLM-L6-v2 config.json config_sentence_transformers.json modules.json sentence_bert_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt 1_Pooling/config.json model.safetensors  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir models/all-MiniLM-L6-v2


For a separate offline machine, prepare wheels on a connected machine with the same operating system, architecture and Python version. Run `python -m pip download --only-binary=:all: -r requirements.txt -d wheelhouse`. Copy the bundle, model directories and wheelhouse to the offline machine. In its virtual environment, install with `python -m pip install --no-index --find-links=wheelhouse -r requirements.txt`. To use a CPU-specific PyTorch wheel, follow the platform instructions when preparing the environment or wheelhouse. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

## Score and summarise

Run from the extracted folder. Pass three `--profile NAME FILE` pairs. The profile names become CSV column labels and can contain spaces if quoted.

```bash
python tqv_similarity.py score examples/business/service_proposal.txt \
  --profile Benefits examples/business/benefits.md \
  --profile Features examples/business/features.md \
  --profile Budgetary examples/business/budgetary.md \
  --model models/all-MiniLM-L6-v2 --threshold 0.20 > scores.csv
```

''' windows prompt

python tqv_similarity.py score examples/business/service_proposal.txt  --profile Benefits examples/business/benefits.md  --profile Features examples/business/features.md  --profile Budgetary examples/business/budgetary.md  --model models/all-MiniLM-L6-v2 --threshold 0.20 > scores.csv

The output has one row per sentence and a cosine similarity score for each profile. Each profile score is the highest similarity to any passage in its document. Every score at or above the cutoff counts as a match. `no_match` is true when all three scores fall below the cutoff. To compare emphasis across the full document, use the same command with `summarize` in place of `score`. The summary gives match counts, shares of all sentences, and mean similarities. A sentence can match more than one profile, so match shares can add up to more than 100%.

Replace the example names and files to use your own definitions. With no `--profile` arguments, the script uses the original Trustworthiness, Quality and Value profiles and CSV column names. The existing `--pillars-dir` option still works.

## Tune the model and cutoff

```bash
python tqv_similarity.py evaluate examples/business/service_proposal.txt \
  --profile Benefits examples/business/benefits.md \
  --profile Features examples/business/features.md \
  --profile Budgetary examples/business/budgetary.md \
  --model models/all-MiniLM-L6-v2 --labels examples/business/labels.csv \
  --thresholds 0.15 0.20 0.25 0.30 0.35 > benchmark.csv
```

Repeat `--model` to compare local models. Omit `--thresholds` to sweep from 0.15 to 0.85 in steps of 0.01. Evaluation ranks settings by exact label-set accuracy, then macro profile F1 and no-match F1. It also reports precision and recall for no matches.

To label a new communication, keep `sentence_id` and `sentence` from the score CSV and add `expected_profiles`. Put the names of all applicable profiles in this field, separated by pipes, or leave the field empty for no match. Terms are matched case-insensitively. The former `expected_pillars` column is also accepted.

The worked score command uses 0.20 as a starting point for the supplied example only. In the full MiniLM sweep, it had the highest-ranked exact label-set accuracy, correctly labelling 9 of 12 sentences, and correctly flagged one of three no-match sentences. Calibrate on material that reflects the communications you intend to analyse and check the chosen setting on separate labelled documents.
