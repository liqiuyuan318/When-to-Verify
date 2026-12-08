import argparse
import json
import os
import random
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple


LABEL_MAP = {"S": 1, "NS": 0}
DEFAULT_FILES = ("ChatGPT.jsonl", "InstructGPT.jsonl", "PerplexityAI.jsonl")


def read_jsonl(path: str) -> Iterable[Dict[str, object]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc


def write_jsonl(path: str, rows: Iterable[Dict[str, object]]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_model_name(filename: str) -> str:
    return os.path.splitext(os.path.basename(filename))[0]


def convert_file(path: str, model_name: str) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    rows: List[Dict[str, object]] = []
    stats = Counter()
    for response_idx, response in enumerate(read_jsonl(path)):
        response_id = f"{model_name}:{response_idx}"
        annotations = response.get("annotations") or []
        stats["responses"] += 1
        if not annotations:
            stats["responses_without_annotations"] += 1

        for sent_idx, ann in enumerate(annotations):
            if not isinstance(ann, dict):
                stats["bad_annotations"] += 1
                continue
            sentence = ann.get("text", "")
            facts = ann.get("human-atomic-facts") or []
            if not facts:
                stats["sentences_without_human_facts"] += 1
            for fact_idx, fact in enumerate(facts):
                if not isinstance(fact, dict):
                    stats["bad_facts"] += 1
                    continue
                raw_label = str(fact.get("label", "")).strip()
                stats[f"raw_label={raw_label}"] += 1
                if raw_label not in LABEL_MAP:
                    stats[f"dropped_label={raw_label}"] += 1
                    continue
                claim = str(fact.get("text", "")).strip()
                if not claim:
                    stats["dropped_empty_claim"] += 1
                    continue
                label = LABEL_MAP[raw_label]
                rows.append(
                    {
                        "id": f"{response_id}:{sent_idx}:{fact_idx}",
                        "response_id": response_id,
                        "model": model_name,
                        "topic": response.get("topic", ""),
                        "question": response.get("input", ""),
                        "output": response.get("output", ""),
                        "cat": response.get("cat", []),
                        "source_sentence_id": sent_idx,
                        "sentence": sentence,
                        "claim_id": fact_idx,
                        "claim": claim,
                        "raw_label": raw_label,
                        "label": label,
                        "claim_label": label,
                    }
                )
                stats[f"kept_label={raw_label}"] += 1
    stats["kept_claims"] = len(rows)
    return rows, dict(stats)


def split_response_ids(rows: List[Dict[str, object]], seed: int, train_ratio: float, dev_ratio: float) -> Dict[str, str]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["model"])].append(str(row["response_id"]))

    split_by_response: Dict[str, str] = {}
    rng = random.Random(seed)
    for model, response_ids in grouped.items():
        unique_ids = sorted(set(response_ids))
        rng.shuffle(unique_ids)
        n = len(unique_ids)
        n_train = int(round(n * train_ratio))
        n_dev = int(round(n * dev_ratio))
        # Keep at least one response in dev/test when possible.
        if n >= 3:
            n_train = min(max(n_train, 1), n - 2)
            n_dev = min(max(n_dev, 1), n - n_train - 1)
        train_ids = unique_ids[:n_train]
        dev_ids = unique_ids[n_train : n_train + n_dev]
        test_ids = unique_ids[n_train + n_dev :]
        for rid in train_ids:
            split_by_response[rid] = "train"
        for rid in dev_ids:
            split_by_response[rid] = "dev"
        for rid in test_ids:
            split_by_response[rid] = "test"
    return split_by_response


def summarize(rows: List[Dict[str, object]]) -> Dict[str, object]:
    stats = Counter()
    for row in rows:
        stats["claims"] += 1
        stats[f"label={row['label']}"] += 1
        stats[f"model={row['model']}"] += 1
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="local/FActScore/data/labeled")
    parser.add_argument("--files", nargs="+", default=list(DEFAULT_FILES))
    parser.add_argument("--output_file", default="local/FActScore/data/factscore_claim_level.jsonl")
    parser.add_argument("--split_dir", default="local/FActScore/data/claim_splits")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--dev_ratio", type=float, default=0.1)
    args = parser.parse_args()

    all_rows: List[Dict[str, object]] = []
    file_stats = {}
    for filename in args.files:
        path = os.path.join(args.input_dir, filename)
        model_name = normalize_model_name(filename)
        rows, stats = convert_file(path, model_name)
        all_rows.extend(rows)
        file_stats[filename] = stats

    all_rows.sort(key=lambda row: str(row["id"]))
    write_jsonl(args.output_file, all_rows)

    split_map = split_response_ids(all_rows, args.seed, args.train_ratio, args.dev_ratio)
    split_rows = {"train": [], "dev": [], "test": []}
    for row in all_rows:
        split = split_map[str(row["response_id"])]
        split_rows[split].append(row)
    for split, rows in split_rows.items():
        write_jsonl(os.path.join(args.split_dir, f"{split}.jsonl"), rows)

    summary = {
        "input_dir": args.input_dir,
        "output_file": args.output_file,
        "split_dir": args.split_dir,
        "file_stats": file_stats,
        "all": summarize(all_rows),
        "splits": {split: summarize(rows) for split, rows in split_rows.items()},
        "response_splits": Counter(split_map.values()),
    }
    summary_path = os.path.join(args.split_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

