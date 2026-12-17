#!/usr/bin/env python3
"""Score a document against three configurable profiles using local embeddings."""

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from statistics import mean

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

TQV = ("trustworthiness", "quality", "value")
SUPPORTED = (".txt", ".md", ".markdown", ".pdf", ".docx")
DEFAULT_PILLARS = Path(__file__).resolve().parent / "examples" / "pillars"


def read_document(path):
    extension = path.suffix.lower()
    if extension in (".txt", ".md", ".markdown"):
        return path.read_text(encoding="utf-8-sig")
    if extension == ".pdf":
        from pypdf import PdfReader

        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
        if any(not page.strip() for page in pages):
            print(f"Warning: {path} has pages with no extractable text.", file=sys.stderr)
        return "\n\n".join(pages)
    if extension == ".docx":
        from docx import Document
        from docx.table import Table

        blocks = []
        for block in Document(path).iter_inner_content():
            if isinstance(block, Table):
                blocks.extend(" ".join(cell.text for cell in row.cells) for row in block.rows)
            else:
                blocks.append(block.text)
        return "\n\n".join(blocks)
    raise ValueError(f"Unsupported document format {extension!r}. Choose from {', '.join(SUPPORTED)}.")


def markdown_text(text, keep_headings=False):
    text = re.sub(r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$", "", text)
    heading = r"(?m)^ {0,3}#{1,6}[ \t]+"
    text = re.sub(heading if keep_headings else heading + ".*$", "", text)
    return re.sub(r"!?\[([^\]\n]*)\]\([^\n)]*\)", r"\1", text)


def split_sentences(path, language):
    import pysbd

    text = read_document(path)
    if path.suffix.lower() in (".md", ".markdown"):
        text = markdown_text(text)
    segmenter = pysbd.Segmenter(language=language, clean=False)
    sentences = []
    for paragraph in re.split(r"\n[ \t]*\n", text):
        paragraph = " ".join(paragraph.split())
        if paragraph:
            sentences.extend(sentence.strip() for sentence in segmenter.segment(paragraph))
    if not sentences:
        raise ValueError(f"No extractable sentences in {path}. Scanned PDFs require OCR first.")
    return sentences


def profile_paths(args):
    if not args.profile:
        directory = args.pillars_dir or DEFAULT_PILLARS
        return {name: directory / f"{name}.md" for name in TQV}

    names = [name.strip() for name, _ in args.profile]
    if len(names) != 3:
        raise ValueError("Supply exactly three --profile NAME FILE pairs.")
    if any(not name or "|" in name or any(not char.isprintable() for char in name) for name in names):
        raise ValueError("Profile names must be printable, nonempty and cannot contain a pipe.")
    if len({name.casefold() for name in names}) != 3:
        raise ValueError("Profile names must be unique, ignoring case.")
    return {name: Path(path) for name, (_, path) in zip(names, args.profile)}


def profile_passages(paths, legacy=False):
    passages = {}
    for name, path in paths.items():
        text = read_document(path)
        if path.suffix.lower() in (".md", ".markdown"):
            if legacy:
                text = re.split(r"(?im)^\s*#{1,6}\s+(?:sources?|references|further reading)\b", text, 1)[0]
            text = markdown_text(text, keep_headings=not legacy)

        blocks = []
        for paragraph in re.split(r"\n[ \t]*\n", text):
            lines = paragraph.strip().splitlines()
            if not lines:
                continue
            if len(lines) > 2 and all(line.lstrip().startswith("|") for line in lines) and re.fullmatch(
                r"[|:\- \t]+", lines[1]
            ):
                blocks.extend(
                    ". ".join(cell.strip(" *") for cell in row.strip().strip("|").split("|"))
                    for row in lines[2:]
                )
            else:
                blocks.append(" ".join(paragraph.split()))
        if not blocks:
            raise ValueError(f"No profile text found for {name!r} in {path}.")
        passages[name] = blocks
    return passages


def embedding_windows(model, texts):
    tokenizer = model.tokenizer
    prompt = model.prompts.get(model.default_prompt_name, "")
    prompt_length = len(tokenizer.encode(prompt, add_special_tokens=False, verbose=False))
    capacity = model.max_seq_length - tokenizer.num_special_tokens_to_add() - prompt_length
    if capacity < 16:
        raise ValueError("The selected model has too little input capacity for scoring text.")

    windows, offsets = [], []
    for text in texts:
        offsets.append(len(windows))
        tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        if len(tokens) <= capacity:
            windows.append(text)
            continue
        size = capacity - 8
        stride = size - min(16, size // 4)
        for start in range(0, len(tokens), stride):
            windows.append(tokenizer.decode(tokens[start:start + size]))
            if start + size >= len(tokens):
                break
    return windows, offsets


def similarity_scores(model_path, sentences, passages, batch_size):
    if not model_path.is_dir():
        raise ValueError(f"Model must be an existing local model directory: {model_path}")

    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(model_path.resolve()), device="cpu", local_files_only=True, trust_remote_code=False
    )
    queries, sentence_offsets = embedding_windows(model, sentences)
    references, profile_offsets = [], []
    for blocks in passages.values():
        profile_offsets.append(len(references))
        windows, _ = embedding_windows(model, blocks)
        references.extend(windows)
    embeddings = model.encode(
        queries + references, batch_size=batch_size, normalize_embeddings=True,
        show_progress_bar=False, convert_to_numpy=True,
    )
    similarities = np.clip(embeddings[:len(queries)] @ embeddings[len(queries):].T, -1, 1)
    profile_scores = np.maximum.reduceat(similarities, profile_offsets, axis=1)
    return np.maximum.reduceat(profile_scores, sentence_offsets, axis=0)


def read_labels(path, sentences, names):
    canonical = {name.casefold(): name for name in names}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = set(reader.fieldnames or [])
        label_field = "expected_profiles" if "expected_profiles" in fields else "expected_pillars"
        if not {"sentence_id", "sentence", label_field} <= fields:
            raise ValueError("Labels CSV needs sentence_id, sentence and expected_profiles (or expected_pillars).")
        labels = {}
        for row in reader:
            if any(row[field] is None for field in ("sentence_id", "sentence", label_field)):
                raise ValueError(f"Incomplete labels CSV row at line {reader.line_num}.")
            index = int(row["sentence_id"])
            if index in labels or not 1 <= index <= len(sentences):
                raise ValueError(f"Duplicate or out-of-range sentence ID in labels CSV: {index}")
            if row["sentence"] != sentences[index - 1]:
                raise ValueError(f"Sentence {index} does not match the labels CSV text.")
            raw_names = {name.strip().casefold() for name in row[label_field].split("|") if name.strip()}
            unknown = raw_names.difference(canonical)
            if unknown:
                raise ValueError(f"Unknown profile label at sentence {index}: {', '.join(sorted(unknown))}")
            labels[index] = frozenset(canonical[name] for name in raw_names)
    if len(labels) != len(sentences):
        raise ValueError("Labels CSV must contain one row per sentence, including no-match examples.")
    return [labels[index] for index in range(1, len(sentences) + 1)]


def predictions(scores, threshold, names):
    return [
        frozenset(name for name, score in zip(names, row) if float(score) >= threshold)
        for row in scores
    ]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def binary_metrics(actual, predicted):
    true_positives = sum(a and p for a, p in zip(actual, predicted))
    positives = sum(actual)
    predicted_count = sum(predicted)
    return (
        ratio(true_positives, predicted_count),
        ratio(true_positives, positives),
        ratio(2 * true_positives, positives + predicted_count),
    )


def evaluate(expected, predicted, names):
    profile_f1 = [
        binary_metrics([name in labels for labels in expected], [name in labels for labels in predicted])[2]
        for name in names
    ]
    no_match = binary_metrics([not labels for labels in expected], [not labels for labels in predicted])
    accuracy = mean(a == b for a, b in zip(expected, predicted))
    return (accuracy, mean(profile_f1), *no_match, *profile_f1)


def score_command(args, sentences, passages):
    names = tuple(passages)
    scores = similarity_scores(args.model, sentences, passages, args.batch_size)
    matches = predictions(scores, args.threshold, names)
    writer = csv.writer(sys.stdout)
    if args.profile:
        writer.writerow(("sentence_id", "sentence", *(f"score_{name}" for name in names), "matched_profiles", "no_match"))
    else:
        writer.writerow(("sentence_id", "sentence", *names, "matched_pillars", "no_match"))
    for index, (sentence, row, labels) in enumerate(zip(sentences, scores, matches), 1):
        writer.writerow((
            index, sentence, *(repr(float(score)) for score in row),
            "|".join(name for name in names if name in labels), str(not labels).lower(),
        ))


def summarize_command(args, sentences, passages):
    names = tuple(passages)
    scores = similarity_scores(args.model, sentences, passages, args.batch_size)
    matches = predictions(scores, args.threshold, names)
    writer = csv.writer(sys.stdout)
    writer.writerow(("kind", "profile", "sentences", "share_of_document", "mean_similarity"))
    for name, column in zip(names, scores.T):
        count = sum(name in labels for labels in matches)
        writer.writerow(("profile", name, count, f"{count / len(sentences):.6f}", f"{column.mean():.6f}"))
    count = sum(not labels for labels in matches)
    writer.writerow(("no_match", "", count, f"{count / len(sentences):.6f}", ""))


def evaluate_command(args, sentences, passages):
    names = tuple(passages)
    expected = read_labels(args.labels, sentences, names)
    results = []
    for path in dict.fromkeys(args.model):
        print(f"Scoring with {path}…", file=sys.stderr)
        scores = similarity_scores(path, sentences, passages, args.batch_size)
        for threshold in sorted(set(args.thresholds)):
            results.append((str(path), threshold, *evaluate(expected, predictions(scores, threshold, names), names)))

    results.sort(key=lambda row: (-row[2], -row[3], -row[6], row[0], row[1]))
    writer = csv.writer(sys.stdout)
    macro = "macro_profile_f1" if args.profile else "macro_pillar_f1"
    f1_columns = [f"f1_{name}" if args.profile else f"{name}_f1" for name in names]
    writer.writerow(("model", "threshold", "exact_match_accuracy", macro, "no_match_precision",
                     "no_match_recall", "no_match_f1", *f1_columns))
    writer.writerows((model, threshold, *(f"{metric:.6f}" for metric in metrics))
                     for model, threshold, *metrics in results)


def cosine_threshold(text):
    value = float(text)
    if not -1 <= value <= 1:
        raise argparse.ArgumentTypeError("cosine threshold must be between -1 and 1")
    return value


def positive_integer(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("batch size must be at least 1")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("document", type=Path, help="source document (TXT, Markdown, PDF or DOCX)")
    sources = common.add_mutually_exclusive_group()
    sources.add_argument("--profile", nargs=2, action="append", metavar=("NAME", "FILE"),
                         help="profile name and local document. Supply exactly three pairs.")
    sources.add_argument("--pillars-dir", type=Path,
                         help="legacy TQV directory containing trustworthiness.md, quality.md and value.md")
    common.add_argument("--language", default="en", help="pySBD sentence-splitting language (default: en)")
    common.add_argument("--batch-size", type=positive_integer, default=32)

    score = commands.add_parser("score", parents=[common], help="write sentence scores and flags as CSV")
    summary = commands.add_parser("summarize", parents=[common], help="write profile coverage for the whole document")
    for command, run in ((score, score_command), (summary, summarize_command)):
        command.add_argument("--model", type=Path, required=True, help="local Sentence Transformers model directory")
        command.add_argument("--threshold", type=cosine_threshold, required=True)
        command.set_defaults(run=run)

    benchmark = commands.add_parser("evaluate", parents=[common], help="compare models and thresholds on labelled data")
    benchmark.add_argument("--model", type=Path, action="append", required=True, help="local model directory. Repeat to compare.")
    benchmark.add_argument("--labels", type=Path, required=True)
    benchmark.add_argument("--thresholds", type=cosine_threshold, nargs="+",
                           default=[step / 100 for step in range(15, 86)])
    benchmark.set_defaults(run=evaluate_command)

    args = parser.parse_args()
    try:
        passages = profile_passages(profile_paths(args), legacy=not args.profile)
        args.run(args, split_sentences(args.document, args.language), passages)
    except ImportError as exc:
        parser.exit(2, f"error: a dependency could not be loaded: {exc}. See README.md for setup.\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", newline="")
    main()
