#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import os
import re
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from transformers import AutoModel, AutoTokenizer
except Exception:  # pragma: no cover - optional dependency for encoder features.
    AutoModel = None
    AutoTokenizer = None


BINARY_TARGETS = {
    "hallucination": "target_hallucination",
    "di_error": "target_di_error",
    "verification_benefit": "target_verification_benefit",
}

NET_GAIN_TARGET = {
    "verification_net_gain": "target_verification_net_gain",
}

TARGETS = {**BINARY_TARGETS, **NET_GAIN_TARGET}

ENCODER_PREFIX = "enc_"



def read_csv_robust(path: str) -> pd.DataFrame:
    """
    Robust CSV reader for malformed prediction CSVs.
    """
    try:
        return pd.read_csv(path)
    except pd.errors.ParserError as e:
        print(f"[Warning] Default read_csv failed for {path}")
        print(f"[Warning] {repr(e)}")
        print("[Warning] Retrying with engine='python', on_bad_lines='skip' ...")
        try:
            return pd.read_csv(path, engine="python", on_bad_lines="skip")
        except Exception as e2:
            print(f"[Warning] Python engine also failed for {path}")
            print(f"[Warning] {repr(e2)}")
            print("[Warning] Retrying with quoting=csv.QUOTE_NONE ...")
            return pd.read_csv(
                path,
                engine="python",
                quoting=csv.QUOTE_NONE,
                on_bad_lines="skip",
            )


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def find_score_col(df):
    """
    Return the column that represents P(supported).

    Different detectors use different naming conventions:
    - RAGTruth/FELM intrinsic: score_supported
    - FActScore evidence student: de_student_score_supported
    - Some older scripts: prob_supported / p_supported / score_positive
    """
    candidates = [
        "score_supported",
        "di_score_supported",
        "de_score_supported",
        "de_student_score_supported",
        "student_score_supported",
        "prob_supported",
        "p_supported",
        "score_positive",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Cannot find supported-score column. Columns={df.columns.tolist()}")


def select_threshold(df, score_col, metric="macro_f1"):
    y = df["label"].astype(int).values
    s = df[score_col].astype(float).values

    best_t, best_v = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, 199):
        pred = (s >= t).astype(int)
        if metric == "macro_f1":
            v = f1_score(y, pred, average="macro", zero_division=0)
        elif metric == "hallucination_f1":
            v = f1_score(y, pred, pos_label=0, zero_division=0)
        else:
            raise ValueError(metric)
        if v > best_v:
            best_t, best_v = float(t), float(v)

    return best_t, best_v


def add_text_features(df):
    out = df.copy()

    text_col = None
    for c in ["segment", "claim", "sentence", "source_sentence"]:
        if c in out.columns:
            text_col = c
            break

    if text_col is None:
        text = pd.Series([""] * len(out))
    else:
        text = out[text_col].fillna("").astype(str)

    claim = out["claim"].fillna("").astype(str) if "claim" in out.columns else text

    out["segment_len_chars"] = text.str.len()
    out["segment_len_words"] = text.str.split().map(len)
    out["claim_len_words"] = claim.str.split().map(len)
    out["has_number"] = text.str.contains(r"\d", regex=True).astype(int)
    out["has_unit"] = text.str.contains(
        r"\b(minutes?|hours?|seconds?|degrees?|°F|°C|F|C|percent|%|cups?|tbsp|teaspoons?|pounds?|oz|kg|cm|mm|miles?)\b",
        flags=re.IGNORECASE,
        regex=True,
    ).astype(int)
    out["has_step_marker"] = text.str.contains(
        r"^\s*\d+[\.\)]|step\s+\d+",
        flags=re.IGNORECASE,
        regex=True,
    ).astype(int)
    out["has_modal"] = text.str.contains(
        r"\b(should|must|need|needs|can|could|may|might|typically|usually|about|approximately)\b",
        flags=re.IGNORECASE,
        regex=True,
    ).astype(int)

    if "id" in out.columns:
        out["segment_index"] = out["id"].astype(str).str.split(":").str[-1]
        out["segment_index"] = pd.to_numeric(out["segment_index"], errors="coerce").fillna(0)
    else:
        out["segment_index"] = 0

    return out


def build_encoder_text(row) -> str:
    parts = []
    segment = ""
    for c in ["segment", "sentence", "source_sentence"]:
        if c in row and pd.notna(row[c]) and str(row[c]).strip():
            segment = str(row[c]).strip()
            break
    claim = ""
    if "claim" in row and pd.notna(row["claim"]) and str(row["claim"]).strip():
        claim = str(row["claim"]).strip()

    if segment:
        parts.append(f"Segment: {segment}")
    if claim and claim != segment:
        parts.append(f"Claim: {claim}")
    return "\n".join(parts) if parts else ""


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


def encode_texts(texts, model_dir, batch_size, max_length, pooling, device):
    import torch
    if AutoTokenizer is None or AutoModel is None:
        raise RuntimeError("transformers is required for encoder feature sets.")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True)
    model.to(device)
    model.eval()

    vectors = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            if pooling == "cls":
                pooled = out.last_hidden_state[:, 0, :]
            elif pooling == "mean":
                pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
            else:
                raise ValueError(pooling)
            vectors.append(pooled.detach().cpu().numpy().astype(np.float32))

    return np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)


def add_encoder_features(df, split, args):
    if args.feature_set not in {"encoder_only", "score_encoder", "full_encoder"}:
        return df

    import torch
    out = df.copy()
    cache_dir = os.path.join(args.output_dir, "encoder_feature_cache")
    ensure_dir(cache_dir)
    model_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.encoder_model_dir.strip("/"))
    cache_base = (
        f"{split}_{model_tag}_max{args.encoder_max_length}_"
        f"{args.encoder_pooling}"
    )
    emb_path = os.path.join(cache_dir, cache_base + ".npy")
    ids_path = os.path.join(cache_dir, cache_base + ".ids.json")

    ids = out["id"].astype(str).tolist() if "id" in out.columns else [str(i) for i in range(len(out))]
    embeddings = None
    if os.path.exists(emb_path) and os.path.exists(ids_path):
        with open(ids_path, "r", encoding="utf-8") as f:
            cached_ids = json.load(f)
        if cached_ids == ids:
            embeddings = np.load(emb_path)

    if embeddings is None:
        texts = [build_encoder_text(row) for _, row in out.iterrows()]
        device = args.encoder_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"Encoding {len(texts)} {split} units with {args.encoder_model_dir} "
            f"on {device} (pooling={args.encoder_pooling})"
        )
        embeddings = encode_texts(
            texts,
            args.encoder_model_dir,
            args.encoder_batch_size,
            args.encoder_max_length,
            args.encoder_pooling,
            device,
        )
        np.save(emb_path, embeddings)
        with open(ids_path, "w", encoding="utf-8") as f:
            json.dump(ids, f)

    emb_cols = [f"{ENCODER_PREFIX}{dim:04d}" for dim in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(embeddings, columns=emb_cols, index=out.index)
    return pd.concat([out, emb_df], axis=1)


def build_merged(di_csv, de_csv, di_threshold, de_threshold):
    di = read_csv_robust(di_csv)
    de = read_csv_robust(de_csv)

    di["id"] = di["id"].astype(str)
    de["id"] = de["id"].astype(str)

    di_score_col = find_score_col(di)
    de_score_col = find_score_col(de)

    keep_cols = [
        "id", "label", "group_id", "source_id", "split", "quality", "model",
        "temperature", "task_type", "domain", "source", "question", "prompt",
        "response", "sentence", "segment", "claim"
    ]
    keep_cols = [c for c in keep_cols if c in di.columns]

    merged = di[keep_cols + [di_score_col]].copy()
    merged = merged.rename(columns={di_score_col: "di_score_supported"})

    de_small = de[["id", de_score_col]].copy()
    de_small = de_small.rename(columns={de_score_col: "de_score_supported"})

    merged = merged.merge(de_small, on="id", how="inner", validate="one_to_one")

    merged["label"] = merged["label"].astype(int)

    merged["di_pred"] = (merged["di_score_supported"] >= di_threshold).astype(int)
    merged["de_pred"] = (merged["de_score_supported"] >= de_threshold).astype(int)

    merged["di_correct"] = (merged["di_pred"] == merged["label"]).astype(int)
    merged["de_correct"] = (merged["de_pred"] == merged["label"]).astype(int)

    # Target 1: ordinary hallucination prediction.
    merged["target_hallucination"] = (merged["label"] == 0).astype(int)

    # Target 2: whether D_i is wrong.
    merged["target_di_error"] = (merged["di_pred"] != merged["label"]).astype(int)

    # Target 3: whether D_e can correct D_i.
    # This is the previous learned-benefit target: fix cases are positive,
    # and everything else is negative. It does not distinguish breaks from
    # neutral/no-benefit examples.
    fix_mask = (merged["di_pred"] != merged["label"]) & (merged["de_pred"] == merged["label"])
    break_mask = (merged["di_pred"] == merged["label"]) & (merged["de_pred"] != merged["label"])
    both_correct_mask = (merged["di_pred"] == merged["label"]) & (merged["de_pred"] == merged["label"])
    both_wrong_mask = (merged["di_pred"] != merged["label"]) & (merged["de_pred"] != merged["label"])

    merged["is_fix"] = fix_mask.astype(int)
    merged["is_break"] = break_mask.astype(int)
    merged["is_both_correct"] = both_correct_mask.astype(int)
    merged["is_both_wrong"] = both_wrong_mask.astype(int)

    merged["target_verification_benefit"] = fix_mask.astype(int)

    # Target 4: signed expected net benefit.
    #   +1 = fix:   D_i wrong,   D_e correct
    #   -1 = break: D_i correct, D_e wrong
    #    0 = neutral: both correct or both wrong
    # A router trained on this target can rank by expected net gain
    # E[z | x] = P(fix | x) - P(break | x), rather than only P(fix | x).
    merged["target_verification_net_gain"] = 0
    merged.loc[fix_mask, "target_verification_net_gain"] = 1
    merged.loc[break_mask, "target_verification_net_gain"] = -1

    # D_i routing features.
    p = merged["di_score_supported"].astype(float).clip(1e-6, 1 - 1e-6)
    merged["di_score_hallucination"] = 1.0 - p
    merged["di_risk"] = 1.0 - p
    merged["di_uncertainty"] = 1.0 - np.abs(2.0 * p - 1.0)
    merged["di_confidence"] = np.maximum(p, 1.0 - p)
    merged["di_entropy"] = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))

    merged = add_text_features(merged)

    return merged


def get_features(df, feature_set):
    score_features = [
        "di_score_supported",
        "di_score_hallucination",
        "di_risk",
        "di_uncertainty",
        "di_confidence",
        "di_entropy",
    ]

    text_features = [
        "segment_len_chars",
        "segment_len_words",
        "claim_len_words",
        "has_number",
        "has_unit",
        "has_step_marker",
        "has_modal",
        "segment_index",
    ]

    metadata_features = [
        "task_type",
        "domain",
        "source",
        "model",
        "quality",
    ]

    encoder_features = [c for c in df.columns if c.startswith(ENCODER_PREFIX)]

    if feature_set == "score_only":
        numeric = score_features
        categorical = []
    elif feature_set == "score_text":
        numeric = score_features + text_features
        categorical = []
    elif feature_set == "full":
        numeric = score_features + text_features
        categorical = metadata_features
    elif feature_set == "encoder_only":
        numeric = encoder_features
        categorical = []
    elif feature_set == "score_encoder":
        numeric = score_features + encoder_features
        categorical = []
    elif feature_set == "full_encoder":
        numeric = score_features + text_features + encoder_features
        categorical = metadata_features
    else:
        raise ValueError(feature_set)

    numeric = [c for c in numeric if c in df.columns]
    categorical = [c for c in categorical if c in df.columns]

    if not numeric and not categorical:
        raise ValueError("No valid features found.")

    return numeric, categorical


def build_model(train_df, feature_set, class_weight):
    numeric, categorical = get_features(train_df, feature_set)

    transformers = []

    if numeric:
        transformers.append(
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric,
            )
        )

    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    cw = "balanced" if class_weight == "balanced" else None

    clf = LogisticRegression(
        max_iter=2000,
        class_weight=cw,
        solver="lbfgs",
    )

    model = Pipeline([
        ("features", preprocessor),
        ("clf", clf),
    ])

    return model, numeric, categorical


def threshold_metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])

    out = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "positive_f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "positive_precision": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "positive_recall": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }

    if len(set(y)) > 1:
        out["auroc"] = float(roc_auc_score(y, score))
        out["aupr"] = float(average_precision_score(y, score))
    else:
        out["auroc"] = None
        out["aupr"] = None

    return out


def select_policy_threshold(y, score, metric):
    best_t, best_v = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, 199):
        m = threshold_metrics(y, score, t)
        v = m[metric]
        if v > best_v:
            best_t, best_v = float(t), float(v)
    return best_t, best_v


def topk_metrics(y, score, budgets):
    n = len(y)
    order = np.argsort(-score)
    positives = int((y == 1).sum())

    rows = []
    for b in budgets:
        k = int(round(n * b))
        k = max(0, min(k, n))

        pred = np.zeros(n, dtype=int)
        pred[order[:k]] = 1

        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)

        rows.append({
            "budget": float(b),
            "topk_precision": float(precision),
            "topk_recall": float(recall),
            "topk_f1": float(f1),
            "true_positive": tp,
            "false_positive": fp,
            "num_positive": positives,
            "num_selected": k,
        })

    return rows


def signed_net_gain_topk_metrics(z, score, budgets):
    """
    Evaluate top-k routing quality for signed net-gain labels.

    z = +1: fix, routing to D_e is beneficial.
    z = -1: break, routing to D_e is harmful.
    z =  0: neutral/no net effect.

    The objective is to select many fixes and few breaks, so the main top-k
    quantity is selected_net = selected_fixes - selected_breaks.
    """
    z = np.asarray(z, dtype=int)
    score = np.asarray(score, dtype=float)
    n = len(z)
    order = np.argsort(-score)

    total_fix = int((z == 1).sum())
    total_break = int((z == -1).sum())
    total_neutral = int((z == 0).sum())

    rows = []
    for b in budgets:
        k = int(round(n * b))
        k = max(0, min(k, n))
        selected = np.zeros(n, dtype=bool)
        selected[order[:k]] = True

        selected_fix = int((selected & (z == 1)).sum())
        selected_break = int((selected & (z == -1)).sum())
        selected_neutral = int((selected & (z == 0)).sum())
        selected_net = selected_fix - selected_break

        rows.append({
            "budget": float(b),
            "num_selected": int(k),
            "selected_fix": selected_fix,
            "selected_break": selected_break,
            "selected_neutral": selected_neutral,
            "selected_net": int(selected_net),
            "fix_precision": float(selected_fix / max(k, 1)),
            "break_rate": float(selected_break / max(k, 1)),
            "net_per_selected": float(selected_net / max(k, 1)),
            "fix_recall": float(selected_fix / max(total_fix, 1)),
            "break_avoidance": float(1.0 - selected_break / max(total_break, 1)),
            "total_fix": total_fix,
            "total_break": total_break,
            "total_neutral": total_neutral,
        })

    return rows


def signed_net_gain_ranking_metrics(z, score):
    """Ranking diagnostics for signed net-gain scores."""
    z = np.asarray(z, dtype=int)
    score = np.asarray(score, dtype=float)

    out = {
        "num_examples": int(len(z)),
        "num_fix": int((z == 1).sum()),
        "num_break": int((z == -1).sum()),
        "num_neutral": int((z == 0).sum()),
        "mean_net_label": float(z.mean()) if len(z) else 0.0,
        "mean_score": float(score.mean()) if len(score) else 0.0,
    }

    # How well does the score separate fixes from breaks?
    fb = z != 0
    if int(fb.sum()) > 0 and len(np.unique(z[fb])) == 2:
        out["fix_vs_break_auroc"] = float(roc_auc_score((z[fb] == 1).astype(int), score[fb]))
    else:
        out["fix_vs_break_auroc"] = None

    if len(np.unique((z == 1).astype(int))) == 2:
        out["fix_aupr"] = float(average_precision_score((z == 1).astype(int), score))
    else:
        out["fix_aupr"] = None

    if len(np.unique((z == -1).astype(int))) == 2:
        # A good net-gain score should rank breaks low, so use -score for break AUPR.
        out["break_aupr_with_negative_score"] = float(average_precision_score((z == -1).astype(int), -score))
    else:
        out["break_aupr_with_negative_score"] = None

    return out


def net_gain_scores_from_multiclass_model(model, X):
    """Return E[z|x] = P(fix|x) - P(break|x) for z in {-1, 0, +1}."""
    proba = model.predict_proba(X)
    classes = list(model.named_steps["clf"].classes_)

    def get_prob(label):
        if label not in classes:
            return np.zeros(proba.shape[0], dtype=float)
        return proba[:, classes.index(label)]

    p_fix = get_prob(1)
    p_break = get_prob(-1)
    p_neutral = get_prob(0)

    return p_fix - p_break, p_fix, p_break, p_neutral


def save_policy_scores(df, score, threshold, path):
    out = df[["id"]].copy()
    out["policy_score"] = score
    out["policy_pred_label"] = (score >= threshold).astype(int)
    out.to_csv(path, index=False)


def run_one_target(target_name, target_col, train, dev, test, args):
    out_dir = os.path.join(args.output_dir, target_name)
    ensure_dir(out_dir)

    model, numeric, categorical = build_model(train, args.feature_set, args.class_weight)
    feature_cols = numeric + categorical

    X_train = train[feature_cols]
    y_train = train[target_col].astype(int).values

    model.fit(X_train, y_train)

    scores = {}
    for split, df in [("train", train), ("dev", dev), ("test", test)]:
        scores[split] = model.predict_proba(df[feature_cols])[:, 1]

    y_dev = dev[target_col].astype(int).values
    selected_threshold, selected_value = select_policy_threshold(
        y_dev,
        scores["dev"],
        args.threshold_metric,
    )

    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]

    metrics = {
        "target_name": target_name,
        "target_col": target_col,
        "feature_set": args.feature_set,
        "features": {
            "numeric": numeric,
            "categorical": categorical,
        },
        "selected_threshold": float(selected_threshold),
        "selected_threshold_metric_value": float(selected_value),
        "args": vars(args),
    }

    for split, df in [("train", train), ("dev", dev), ("test", test)]:
        y = df[target_col].astype(int).values
        s = scores[split]

        metrics[split] = {
            "num_examples": int(len(df)),
            "positive_rate": float(y.mean()) if len(y) else 0.0,
            "label_counts": pd.Series(y).value_counts().sort_index().to_dict(),
            "threshold_metrics": threshold_metrics(y, s, selected_threshold),
            "topk": topk_metrics(y, s, budgets),
        }

        save_policy_scores(
            df,
            s,
            selected_threshold,
            os.path.join(out_dir, f"{split}_policy_scores.csv"),
        )

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics


def save_net_gain_policy_scores(df, score, p_fix, p_break, p_neutral, path):
    out = df[["id"]].copy()
    out["policy_score"] = score
    out["policy_score_net_gain"] = score
    out["policy_p_fix"] = p_fix
    out["policy_p_break"] = p_break
    out["policy_p_neutral"] = p_neutral
    out["policy_pred_label"] = (score > 0.0).astype(int)
    out.to_csv(path, index=False)


def run_net_gain_target(target_name, target_col, train, dev, test, args):
    """
    Train a signed net-gain router.

    Instead of learning only whether a verifier call is a fix, this learns
    the three-way outcome of allowing D_e to override D_i:
      +1 = fix, -1 = break, 0 = neutral.
    The routing score is E[z|x] = P(fix|x) - P(break|x).
    Top-k routing then prioritizes examples with largest expected net gain.
    """
    out_dir = os.path.join(args.output_dir, target_name)
    ensure_dir(out_dir)

    model, numeric, categorical = build_model(train, args.feature_set, args.class_weight)
    feature_cols = numeric + categorical

    X_train = train[feature_cols]
    y_train = train[target_col].astype(int).values

    if len(np.unique(y_train)) < 2:
        raise ValueError(f"Net-gain target needs at least two classes in train, got {np.unique(y_train).tolist()}")

    model.fit(X_train, y_train)

    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]

    metrics = {
        "target_name": target_name,
        "target_col": target_col,
        "feature_set": args.feature_set,
        "score_definition": "P(fix|x) - P(break|x)",
        "class_labels": {"fix": 1, "break": -1, "neutral": 0},
        "features": {
            "numeric": numeric,
            "categorical": categorical,
        },
        "selected_threshold": 0.0,
        "args": vars(args),
    }

    for split, df in [("train", train), ("dev", dev), ("test", test)]:
        X = df[feature_cols]
        z = df[target_col].astype(int).values
        net_score, p_fix, p_break, p_neutral = net_gain_scores_from_multiclass_model(model, X)

        metrics[split] = {
            **signed_net_gain_ranking_metrics(z, net_score),
            "label_counts": pd.Series(z).value_counts().sort_index().to_dict(),
            "topk": signed_net_gain_topk_metrics(z, net_score, budgets),
        }

        save_net_gain_policy_scores(
            df,
            net_score,
            p_fix,
            p_break,
            p_neutral,
            os.path.join(out_dir, f"{split}_policy_scores.csv"),
        )

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_di_csv", required=True)
    parser.add_argument("--dev_di_csv", required=True)
    parser.add_argument("--test_di_csv", required=True)

    parser.add_argument("--train_de_csv", required=True)
    parser.add_argument("--dev_de_csv", required=True)
    parser.add_argument("--test_de_csv", required=True)

    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--threshold_metric", default="macro_f1")
    parser.add_argument("--detector_threshold_metric", default="macro_f1", choices=["macro_f1", "hallucination_f1"])
    parser.add_argument(
        "--feature_set",
        default="full",
        choices=["score_only", "score_text", "full", "encoder_only", "score_encoder", "full_encoder"],
    )
    parser.add_argument("--class_weight", default="balanced", choices=["balanced", "none"])
    parser.add_argument("--budgets", default="0.1,0.2,0.3,0.4,0.5,0.7,1.0")
    parser.add_argument(
        "--encoder_model_dir",
        default="local/models/deberta-v3-base",
        help="Local pretrained encoder model path used by encoder feature sets.",
    )
    parser.add_argument("--encoder_batch_size", type=int, default=64)
    parser.add_argument("--encoder_max_length", type=int, default=128)
    parser.add_argument("--encoder_pooling", default="mean", choices=["mean", "cls"])
    parser.add_argument("--encoder_device", default="auto")

    args = parser.parse_args()

    ensure_dir(args.output_dir)

    # Select detector thresholds on dev, then apply to train/dev/test.
    dev_di_tmp = read_csv_robust(args.dev_di_csv)
    dev_de_tmp = read_csv_robust(args.dev_de_csv)
    di_score_col = find_score_col(dev_di_tmp)
    de_score_col = find_score_col(dev_de_tmp)

    di_threshold, di_best = select_threshold(dev_di_tmp, di_score_col, args.detector_threshold_metric)
    de_threshold, de_best = select_threshold(dev_de_tmp, de_score_col, args.detector_threshold_metric)

    print("=" * 100)
    print("Detector thresholds selected on dev")
    print("di_threshold:", di_threshold, "dev_best:", di_best)
    print("de_threshold:", de_threshold, "dev_best:", de_best)
    print("=" * 100)

    train = build_merged(args.train_di_csv, args.train_de_csv, di_threshold, de_threshold)
    dev = build_merged(args.dev_di_csv, args.dev_de_csv, di_threshold, de_threshold)
    test = build_merged(args.test_di_csv, args.test_de_csv, di_threshold, de_threshold)

    train = add_encoder_features(train, "train", args)
    dev = add_encoder_features(dev, "dev", args)
    test = add_encoder_features(test, "test", args)

    for split, df in [("train", train), ("dev", dev), ("test", test)]:
        print(split, df.shape)
        for target_name, target_col in TARGETS.items():
            if target_name == "verification_net_gain":
                vc = df[target_col].value_counts().sort_index().to_dict()
                print(" ", target_name, "mean_net_gain =", df[target_col].mean(), "counts =", vc)
            else:
                print(" ", target_name, "positive_rate =", df[target_col].mean(), "positives =", int(df[target_col].sum()))

    # Save merged data for inspection.
    train.to_csv(os.path.join(args.output_dir, "train_target_ablation_data.csv"), index=False)
    dev.to_csv(os.path.join(args.output_dir, "dev_target_ablation_data.csv"), index=False)
    test.to_csv(os.path.join(args.output_dir, "test_target_ablation_data.csv"), index=False)

    all_metrics = {}
    rows = []

    for target_name, target_col in TARGETS.items():
        print("=" * 100)
        print("Training target:", target_name)

        if target_name == "verification_net_gain":
            m = run_net_gain_target(target_name, target_col, train, dev, test, args)
            all_metrics[target_name] = m

            row = {
                "target": target_name,
                "test_num_fix": m["test"].get("num_fix"),
                "test_num_break": m["test"].get("num_break"),
                "test_num_neutral": m["test"].get("num_neutral"),
                "test_fix_vs_break_auroc": m["test"].get("fix_vs_break_auroc"),
                "test_fix_aupr": m["test"].get("fix_aupr"),
                "test_break_aupr_with_negative_score": m["test"].get("break_aupr_with_negative_score"),
            }

            for top in m["test"]["topk"]:
                b = top["budget"]
                if b in [0.1, 0.2, 0.3, 0.5, 0.7]:
                    prefix = f"top{int(b*100)}"
                    row[f"{prefix}_fix"] = top["selected_fix"]
                    row[f"{prefix}_break"] = top["selected_break"]
                    row[f"{prefix}_net"] = top["selected_net"]
                    row[f"{prefix}_fix_precision"] = top["fix_precision"]
                    row[f"{prefix}_break_rate"] = top["break_rate"]
                    row[f"{prefix}_net_per_selected"] = top["net_per_selected"]
        else:
            m = run_one_target(target_name, target_col, train, dev, test, args)
            all_metrics[target_name] = m

            tm = m["test"]["threshold_metrics"]

            row = {
                "target": target_name,
                "test_positive_rate": m["test"]["positive_rate"],
                "test_macro_f1": tm.get("macro_f1"),
                "test_positive_f1": tm.get("positive_f1"),
                "test_positive_precision": tm.get("positive_precision"),
                "test_positive_recall": tm.get("positive_recall"),
                "test_auroc": tm.get("auroc"),
                "test_aupr": tm.get("aupr"),
            }

            for top in m["test"]["topk"]:
                b = top["budget"]
                if b in [0.1, 0.2, 0.3, 0.5, 0.7]:
                    row[f"top{int(b*100)}_precision"] = top["topk_precision"]
                    row[f"top{int(b*100)}_recall"] = top["topk_recall"]
                    row[f"top{int(b*100)}_f1"] = top["topk_f1"]

        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(os.path.join(args.output_dir, "target_ablation_summary.csv"), index=False)

    with open(os.path.join(args.output_dir, "all_target_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    print("=" * 100)
    print("Target ablation summary")
    print(summary_df.to_string(index=False))
    print("Saved to:", args.output_dir)


if __name__ == "__main__":
    main()
