import argparse
import json
import os
import random
from typing import Dict, List

import pandas as pd


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_str(x) -> str:
    if x is None:
        return ""
    return str(x).strip()


def bool_to_label(x) -> int:
    """
    FELM labels:
      true  -> supported / factual      -> 1
      false -> unsupported / nonfactual -> 0
    """
    if isinstance(x, bool):
        return 1 if x else 0

    s = str(x).strip().lower()
    if s in {"true", "1", "supported", "factual", "yes"}:
        return 1
    if s in {"false", "0", "unsupported", "nonfactual", "no"}:
        return 0
    return -1


def normalize_list_field(x, n: int, default=""):
    if isinstance(x, list):
        if len(x) == n:
            return x
        if len(x) == 1 and n > 1:
            return x * n
        return (x + [default] * n)[:n]
    return [x if x is not None else default] * n


def convert_one_row(row: Dict, domain: str, row_idx: int) -> List[Dict]:
    prompt = safe_str(row.get("prompt", ""))
    response = safe_str(row.get("response", ""))
    source = safe_str(row.get("source", ""))
    index = row.get("index", row_idx)

    segments = row.get("segmented_response", [])
    labels = row.get("labels", [])

    if not isinstance(segments, list):
        segments = [segments]
    if not isinstance(labels, list):
        labels = [labels]

    n = min(len(segments), len(labels))

    comments = normalize_list_field(row.get("comment", []), n, "")
    types = normalize_list_field(row.get("type", []), n, "")
    refs = row.get("ref", [])
    # FELM ref is sometimes one URL for the whole example.
    if isinstance(refs, list):
        if len(refs) == n:
            refs_list = refs
        elif len(refs) == 1:
            refs_list = refs * n
        else:
            refs_list = ["; ".join([safe_str(r) for r in refs if safe_str(r)])] * n
    else:
        refs_list = [safe_str(refs)] * n

    out = []
    for sid in range(n):
        segment = safe_str(segments[sid])
        label = bool_to_label(labels[sid])
        if not segment or label not in {0, 1}:
            continue

        comment = safe_str(comments[sid])
        err_type = safe_str(types[sid])
        ref = safe_str(refs_list[sid])

        ex_id = f"{domain}:{index}:{sid}"

        out.append(
            {
                "id": ex_id,
                "domain": domain,
                "source": source,
                "index": index,
                "segment_id": sid,
                "question": prompt,
                "prompt": prompt,
                "response": response,
                "sentence": segment,
                "segment": segment,
                # 第一版直接把 FELM segment 当作 claim。
                "claim": segment,
                "label": label,
                "comment": comment,
                "error_type": err_type,
                "ref": ref,
                # D_e 可先用 ref/comment 作为弱 evidence；更严格版本再接检索。
                "evidence": f"Reference: {ref}\nComment: {comment}".strip(),
            }
        )

    return out


def stratified_split(df: pd.DataFrame, dev_size: int, seed: int):
    """
    FELM 只有 test split。这里从整体中抽一个 calibration/dev pool，
    剩下作为 test。按 domain 和 label 尽量分层。
    """
    rng = random.Random(seed)

    groups = []
    for (domain, label), g in df.groupby(["domain", "label"]):
        idxs = list(g.index)
        rng.shuffle(idxs)
        groups.append((domain, label, idxs))

    dev_indices = []
    total = len(df)
    dev_size = min(dev_size, total)

    # 按每个 group 占比分配 dev 样本数
    for domain, label, idxs in groups:
        k = max(1, round(len(idxs) / total * dev_size)) if len(idxs) > 0 else 0
        dev_indices.extend(idxs[:k])

    # 修正到指定大小
    dev_indices = list(dict.fromkeys(dev_indices))
    if len(dev_indices) > dev_size:
        rng.shuffle(dev_indices)
        dev_indices = dev_indices[:dev_size]
    elif len(dev_indices) < dev_size:
        remaining = [i for i in df.index if i not in set(dev_indices)]
        rng.shuffle(remaining)
        dev_indices.extend(remaining[: dev_size - len(dev_indices)])

    dev_set = set(dev_indices)
    dev_df = df[df.index.isin(dev_set)].copy()
    test_df = df[~df.index.isin(dev_set)].copy()

    dev_df = dev_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df = test_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return dev_df, test_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="local/felm_data/jsonl")
    parser.add_argument("--output_dir", default="outputs/felm_transfer/data")
    parser.add_argument("--dev_size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dir(args.output_dir)

    domains = ["math", "reasoning", "science", "wk", "writing_rec"]

    all_rows = []
    for domain in domains:
        path = os.path.join(args.input_dir, f"{domain}_test.jsonl")
        if not os.path.exists(path):
            print("[WARN] missing:", path)
            continue

        raw_rows = read_jsonl(path)
        for i, row in enumerate(raw_rows):
            all_rows.extend(convert_one_row(row, domain=domain, row_idx=i))

    df = pd.DataFrame(all_rows)

    print("=" * 80)
    print("FELM segment conversion")
    print("num segments:", len(df))
    print("columns:", df.columns.tolist())
    print("=" * 80)
    print("label counts:")
    print(df["label"].value_counts(dropna=False))
    print("=" * 80)
    print("domain counts:")
    print(df["domain"].value_counts(dropna=False))
    print("=" * 80)
    print("domain x label:")
    print(pd.crosstab(df["domain"], df["label"]))
    print("=" * 80)

    all_path = os.path.join(args.output_dir, "felm_segments_all.jsonl")
    df.to_json(all_path, orient="records", lines=True, force_ascii=False)

    dev_df, test_df = stratified_split(df, dev_size=args.dev_size, seed=args.seed)

    dev_path = os.path.join(args.output_dir, "felm_segments_dev.jsonl")
    test_path = os.path.join(args.output_dir, "felm_segments_test.jsonl")

    dev_df.to_json(dev_path, orient="records", lines=True, force_ascii=False)
    test_df.to_json(test_path, orient="records", lines=True, force_ascii=False)

    print("Saved:")
    print(all_path, len(df))
    print(dev_path, len(dev_df))
    print(test_path, len(test_df))

    print("=" * 80)
    print("dev domain x label:")
    print(pd.crosstab(dev_df["domain"], dev_df["label"]))
    print("=" * 80)
    print("test domain x label:")
    print(pd.crosstab(test_df["domain"], test_df["label"]))


if __name__ == "__main__":
    main()