# Offline sentence scoring for Trustworthiness, Quality and Value

`tqv_similarity.py` is a CPU command-line tool. It accepts UTF-8 text, Markdown, DOCX and PDFs with extractable text. Convert other formats to UTF-8 text first. Scanned PDFs need OCR, and complex PDF layouts can affect reading order. The default splitter is English. Use `--language` to select another pySBD language and choose an embedding model suited to the language of the input and the pillar documents.

## Setup

Use Python 3.12 to reproduce the example. In a Python virtual environment on a connected machine, install the dependencies and download the models you want to compare. The following commands use a POSIX shell. Install the CPU build of PyTorch for your platform first if you want to avoid pulling GPU packages. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt

download_model() {
  hf download "$1" config.json config_sentence_transformers.json modules.json \
    sentence_bert_config.json special_tokens_map.json tokenizer.json \
    tokenizer_config.json vocab.txt 1_Pooling/config.json model.safetensors \
    --revision "$2" --local-dir "models/${1##*/}"
}
download_model sentence-transformers/all-MiniLM-L6-v2 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
download_model sentence-transformers/all-mpnet-base-v2 e8c3b32edf5434bc2275fc9bab85f82640a19130
download_model BAAI/bge-small-en-v1.5 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
```

If the target computer has never been online, stage a wheelhouse on a connected machine with the same operating system, architecture and Python version. Run `python -m pip download --only-binary=:all: --dest wheelhouse -r requirements.txt` on the connected machine. Copy the bundle, model directories and wheelhouse to the offline computer, then run `python -m pip install --no-index --find-links=wheelhouse -r requirements.txt` in its virtual environment. The bundle contains the script and examples. Package wheels and model weights are separate downloads.

The script enables offline mode and accepts existing local Sentence Transformers model directories. The three examples use the same embedding procedure for source sentences and pillar text.

## Score a document

Run these commands from the extracted folder. Replace the example input with your document and use the model and cutoff you selected during evaluation.

```bash
python tqv_similarity.py score examples/tqv_sentence_similarity_test.txt \
  --model models/all-mpnet-base-v2 --threshold 0.31 > sentence_scores.csv
```

The CSV contains one row per sentence, all three cosine scores, the pillars at or above the cutoff and a `no_match` flag. When every score falls below the cutoff, `no_match` is `true`. A sentence can match several pillars. Scores range from −1 to 1 and are cosine similarities rather than probabilities.

The script compares each sentence with the explanatory paragraphs and principle rows in the three supplied Markdown files, excluding headings and further reading. The score for each pillar is the highest cosine similarity to its passages. Inputs that exceed the model’s token capacity are scored in overlapping windows. To score against another set of references, pass `--pillars-dir` with a directory containing `trustworthiness.md`, `quality.md` and `value.md`.

## Compare models and tune the cutoff

```bash
python tqv_similarity.py evaluate examples/tqv_sentence_similarity_test.txt \
  --labels examples/labels.csv \
  --model models/all-MiniLM-L6-v2 \
  --model models/all-mpnet-base-v2 \
  --model models/bge-small-en-v1.5 > benchmark.csv
```

Evaluation defaults to thresholds from 0.15 to 0.85 in 0.01 steps. Pass, for example, `--thresholds 0.28 0.30 0.31 0.32 0.34` to try a custom grid. Each model embeds the document and pillar passages once per run. The output ranks results by exact match accuracy, then macro pillar F1 and then no-match F1. Exact match accuracy requires the entire predicted label set, including an empty set, to agree with the reference labels. The CSV also reports F1 per pillar and precision and recall for the no-match flag.

To make a labelled set for a new document, start from the `score` CSV. Keep `sentence_id` and `sentence` and add `expected_pillars`. Use the lowercase pillar names separated by a pipe for multiple matches (for example, `quality|value`), and leave the field empty for no match. Evaluate with the same sentence-splitting options. The script verifies the labelled sentences against the extracted text.

## Results on the supplied 24 sentences

`examples/benchmark.csv` contains the full sweep. These are the highest-ranked settings for each model on the example.

| Model | Cutoff | Exact match accuracy | Macro pillar F1 | No-match F1 |
| --- | ---: | ---: | ---: | ---: |
| all-mpnet-base-v2 | 0.31 | 54.2% | 0.665 | 0.588 |
| bge-small-en-v1.5 | 0.57 | 45.8% | 0.579 | 0.556 |
| all-MiniLM-L6-v2 | 0.36 | 41.7% | 0.556 | 0.500 |

If the main goal is to identify sentences with no pillar match, MiniLM at 0.23 had the highest no-match F1 in this sweep (0.889). It flagged four of the five true no-match sentences with no false no-match flags, but exact match accuracy across all labels dropped to 37.5%.

These results use the same small synthetic set for tuning and reporting. Use labelled documents representative of your work to choose the model and cutoff, then check performance on separate documents. The examples were run with Python 3.12, Sentence Transformers 5.7.0, Transformers 5.27.1 and PyTorch 2.15.0 CPU.
