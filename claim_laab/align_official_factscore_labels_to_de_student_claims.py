import argparse
import json
import os
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def load_table(path: str) -> pd.DataFrame:
    if path.endswith(".jsonl"):
        return pd.DataFrame(read_jsonl(path))
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        raise ValueError(f"JSON file must contain a list: {path}")
    return pd.read_csv(path)


def normalize_text(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def token_f1(a: str, b: str) -> float:
    ta = tokenize(a)
    tb = tokenize(b)

    if not ta or not tb:
        return 0.0

    ca = Counter(ta)
    cb = Counter(tb)

    overlap = 0
    for tok in ca:
        overlap += min(ca[tok], cb.get(tok, 0))

    if overlap == 0:
        return 0.0

    precision = overlap / len(ta)
    recall = overlap / len(tb)
    return 2.0 * precision * recall / max(precision + recall, 1e-12)


def safe_str(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x).strip()


def safe_float(x, default: float = 0.5) -> float:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def safe_int(x, default: int = -1) -> int:
    try:
        if pd.isna(x):
            return default
        return int(x)
    except Exception:
        return default


def get_first_existing(row: Dict, keys: List[str], default=""):
    for k in keys:
        if k in row:
            v = row.get(k)
            if safe_str(v) != "":
                return v
    return default


def get_topic(row: Dict) -> str:
    return safe_str(
        get_first_existing(
            row,
            ["topic", "summary_topic", "title", "entity"],
            "",
        )
    )


def get_response_id(row: Dict) -> str:
    return safe_str(
        get_first_existing(
            row,
            ["response_id", "summary_response_id", "id_response"],
            "",
        )
    )


def get_claim_text(row: Dict) -> str:
    return safe_str(
        get_first_existing(
            row,
            ["claim", "official_fact", "atomic_fact", "fact", "atom", "text"],
            "",
        )
    )


def get_supported_score(row: Dict) -> float:
    """
    Our D_e-student output score:
      score = P(supported)
    """
    for key in [
        "final_score_supported",
        "fusion_score_supported",
        "normalized_score_supported",
        "de_student_score_supported",
        "de_student_score_positive",
        "our_score_supported",
    ]:
        if key in row:
            return safe_float(row[key], 0.5)

    # If only hallucination score exists.
    for key in [
        "final_score_hallucination",
        "fusion_score_hallucination",
        "normalized_score_hallucination",
        "de_student_score_hallucination",
    ]:
        if key in row:
            return 1.0 - safe_float(row[key], 0.5)

    return 0.5


def infer_our_pred_label(row: Dict, supported_threshold: float) -> int:
    """
    Return:
      1 = supported
      0 = unsupported / hallucinated
    """
    # Prefer score-based threshold.
    score = get_supported_score(row)
    return int(score >= supported_threshold)


def normalize_official_label(x) -> int:
    """
    Return:
      1 = supported
      0 = unsupported
     -1 = unknown / skip
    """
    if isinstance(x, bool):
        return 1 if x else 0

    try:
        if pd.isna(x):
            return -1
    except Exception:
        pass

    if isinstance(x, (int, float)):
        xi = int(x)
        if xi in {0, 1}:
            return xi

    s = str(x).strip().lower()

    if s in {"1", "s", "supported", "true", "yes"}:
        return 1
    if s in {"0", "ns", "unsupported", "not_supported", "not supported", "false", "no"}:
        return 0

    return -1


def get_official_fact(row: Dict) -> str:
    return safe_str(
        get_first_existing(
            row,
            ["official_fact", "atom", "fact", "atomic_fact", "claim", "text", "statement"],
            "",
        )
    )


def preprocess_official_df(off_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, r in off_df.iterrows():
        d = r.to_dict()

        fact = get_official_fact(d)

        if "official_label" in d:
            label = normalize_official_label(d["official_label"])
        elif "official_label_name" in d:
            label = normalize_official_label(d["official_label_name"])
        elif "is_supported" in d:
            label = normalize_official_label(d["is_supported"])
        elif "label" in d:
            label = normalize_official_label(d["label"])
        else:
            label = -1

        if not fact:
            continue

        if label not in {0, 1}:
            continue

        d["official_fact"] = fact
        d["official_label"] = int(label)
        d["official_label_name"] = "SUPPORTED" if label == 1 else "UNSUPPORTED"
        d["response_id"] = get_response_id(d)
        d["topic"] = get_topic(d)
        rows.append(d)

    return pd.DataFrame(rows)


def build_official_groups(off_df: pd.DataFrame) -> Dict[str, List[Dict]]:
    """
    Index official facts by both response_id and topic.

    This is important because our D_e-student detection script may use response_id='new:0'
    while the generated answer file uses response_id such as 'ChatGPT:102'.
    """
    groups = {}

    for _, r in off_df.iterrows():
        d = r.to_dict()

        rid = get_response_id(d)
        topic = get_topic(d)

        if rid:
            groups.setdefault(f"rid::{rid}", []).append(d)
        if topic:
            groups.setdefault(f"topic::{topic}", []).append(d)

    return groups


def get_candidates_for_our_row(row: Dict, groups: Dict[str, List[Dict]]) -> Tuple[List[Dict], str]:
    rid = get_response_id(row)
    topic = get_topic(row)

    if rid and f"rid::{rid}" in groups:
        return groups[f"rid::{rid}"], f"rid::{rid}"

    if topic and f"topic::{topic}" in groups:
        return groups[f"topic::{topic}"], f"topic::{topic}"

    return [], ""


def find_best_match(claim: str, candidates: List[Dict]) -> Tuple[Dict, float]:
    best = None
    best_sim = -1.0

    claim_norm = normalize_text(claim)

    for cand in candidates:
        fact = get_official_fact(cand)
        fact_norm = normalize_text(fact)

        sim = token_f1(claim, fact)

        # Small boost for exact normalized containment.
        if claim_norm and fact_norm:
            if claim_norm == fact_norm:
                sim = max(sim, 1.0)
            elif claim_norm in fact_norm or fact_norm in claim_norm:
                sim = max(sim, 0.90)

        if sim > best_sim:
            best_sim = sim
            best = cand

    return best, float(best_sim)


def evaluate_matched(matched: pd.DataFrame) -> Dict:
    y_true = matched["official_label"].astype(int).to_numpy()
    y_pred = matched["our_pred_label"].astype(int).to_numpy()
    y_score = matched["our_score_supported"].astype(float).to_numpy()

    metrics = {
        "n": int(len(matched)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "supported_f1": float(f1_score(y_true, y_pred, pos_label=1)),
        "hallucination_f1": float(f1_score(y_true, y_pred, pos_label=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["unsupported", "supported"],
            digits=4,
            output_dict=True,
            zero_division=0,
        ),
        "official_label_counts": {
            str(k): int(v) for k, v in matched["official_label"].value_counts().to_dict().items()
        },
        "our_pred_counts": {
            str(k): int(v) for k, v in matched["our_pred_label"].value_counts().to_dict().items()
        },
    }

    try:
        metrics["auroc"] = float(roc_auc_score(y_true, y_score))
    except Exception:
        metrics["auroc"] = None

    try:
        metrics["aupr_supported"] = float(average_precision_score(y_true, y_score))
        metrics["aupr_hallucination"] = float(average_precision_score(1 - y_true, 1 - y_score))
    except Exception:
        metrics["aupr_supported"] = None
        metrics["aupr_hallucination"] = None

    return metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--our_claims_path",
        required=True,
        help=(
            "Our D_e-student claim summary CSV/JSONL. "
            "Usually: .../eval/claim_level_summary.csv"
        ),
    )
    parser.add_argument(
        "--official_labels_path",
        required=True,
        help=(
            "Open-source FActScore-style labels JSONL. "
            "Usually: opensource_factscore_fact_labels.jsonl"
        ),
    )
    parser.add_argument("--output_path", required=True)

    parser.add_argument("--similarity_threshold", type=float, default=0.65)
    parser.add_argument(
        "--supported_threshold",
        type=float,
        default=0.91,
        help="Threshold on our D_e-student P(supported).",
    )

    parser.add_argument(
        "--metrics_output_path",
        default="",
        help="Optional path for metrics JSON. Default: output_path with _metrics.json.",
    )

    args = parser.parse_args()

    our_df = load_table(args.our_claims_path)
    off_df_raw = load_table(args.official_labels_path)
    off_df = preprocess_official_df(off_df_raw)

    if len(off_df) == 0:
        raise ValueError(
            "No usable official labels found. Need official_label in {0,1} "
            "and a fact field such as official_fact/atom/fact."
        )

    groups = build_official_groups(off_df)

    aligned_rows = []

    for _, row in our_df.iterrows():
        row_dict = row.to_dict()

        claim = get_claim_text(row_dict)
        candidates, group_key = get_candidates_for_our_row(row_dict, groups)

        best, best_sim = find_best_match(claim, candidates) if candidates else (None, -1.0)

        out = dict(row_dict)
        out["alignment_group_key"] = group_key
        out["official_match_score"] = float(best_sim)

        if best is not None and best_sim >= args.similarity_threshold:
            out["official_matched_fact"] = get_official_fact(best)
            out["official_label"] = int(best["official_label"])
            out["official_label_name"] = best["official_label_name"]
            out["official_response_id"] = get_response_id(best)
            out["official_topic"] = get_topic(best)
            out["alignment_status"] = "matched"
        else:
            out["official_matched_fact"] = ""
            out["official_label"] = -1
            out["official_label_name"] = "UNMATCHED"
            out["official_response_id"] = ""
            out["official_topic"] = ""
            out["alignment_status"] = "unmatched"

        out["our_score_supported"] = float(get_supported_score(out))
        out["our_score_hallucination"] = float(1.0 - out["our_score_supported"])
        out["our_pred_label"] = int(infer_our_pred_label(out, args.supported_threshold))
        out["our_pred_label_name"] = "SUPPORTED" if out["our_pred_label"] == 1 else "UNSUPPORTED"

        aligned_rows.append(out)

    aligned_df = pd.DataFrame(aligned_rows)
    ensure_dir(os.path.dirname(args.output_path))
    aligned_df.to_csv(args.output_path, index=False)

    matched = aligned_df[aligned_df["official_label"].isin([0, 1])].copy()

    metrics = {
        "our_claims_path": args.our_claims_path,
        "official_labels_path": args.official_labels_path,
        "output_path": args.output_path,
        "similarity_threshold": args.similarity_threshold,
        "supported_threshold": args.supported_threshold,
        "num_our_claims": int(len(aligned_df)),
        "num_official_labels": int(len(off_df)),
        "num_matched_claims": int(len(matched)),
        "match_rate": float(len(matched) / max(len(aligned_df), 1)),
        "alignment_status_counts": {
            str(k): int(v) for k, v in aligned_df["alignment_status"].value_counts().to_dict().items()
        },
        "matched_evaluation": None,
    }

    if len(matched) > 0:
        metrics["matched_evaluation"] = evaluate_matched(matched)

    metrics_path = args.metrics_output_path
    if not metrics_path:
        base, _ = os.path.splitext(args.output_path)
        metrics_path = base + "_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("=" * 80)
    print("Alignment finished")
    print("=" * 80)
    print(f"Saved aligned CSV: {args.output_path}")
    print(f"Saved metrics JSON: {metrics_path}")
    print(f"Our claims: {len(aligned_df)}")
    print(f"Official labels: {len(off_df)}")
    print(f"Matched claims: {len(matched)}")
    print(f"Match rate: {metrics['match_rate']:.4f}")
    print("=" * 80)

    print("Alignment status counts:")
    print(aligned_df["alignment_status"].value_counts(dropna=False))
    print("=" * 80)

    if len(matched) > 0:
        y_true = matched["official_label"].astype(int).tolist()
        y_pred = matched["our_pred_label"].astype(int).tolist()

        print("Official label counts:")
        print(matched["official_label"].value_counts())
        print()
        print("Our prediction counts:")
        print(matched["our_pred_label"].value_counts())
        print()
        print("accuracy:", accuracy_score(y_true, y_pred))
        print("macro_f1:", f1_score(y_true, y_pred, average="macro"))
        print("hallucination_f1:", f1_score(y_true, y_pred, pos_label=0))
        print("confusion matrix [[gold0 pred0,pred1],[gold1 pred0,pred1]]:")
        print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
        print()
        print(
            classification_report(
                y_true,
                y_pred,
                labels=[0, 1],
                target_names=["unsupported", "supported"],
                digits=4,
                zero_division=0,
            )
        )
    else:
        print("No matched claims. Try lowering --similarity_threshold to 0.50.")


if __name__ == "__main__":
    main()