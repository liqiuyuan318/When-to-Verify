import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_hash_group(row):
    text = f"{row.get('topic','')}\n{row.get('question','')}\n{row.get('output','')}"
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def has_both_classes(df, split_name):
    y = df.loc[df["split"].eq(split_name), "should_retrieve"]
    return y.nunique() == 2


def try_three_way_split(df, group_col, seed, max_try=10000):
    group_pos = df.groupby(group_col)["should_retrieve"].sum()
    pos_groups = np.array(sorted(group_pos[group_pos > 0].index.astype(str)))
    neg_groups = np.array(sorted(group_pos[group_pos == 0].index.astype(str)))

    for offset in range(max_try):
        rng = np.random.default_rng(seed + offset)
        pg = pos_groups.copy()
        ng = neg_groups.copy()
        rng.shuffle(pg)
        rng.shuffle(ng)

        def split_arr(arr):
            n = len(arr)
            n_train = max(1, int(round(0.6 * n)))
            n_dev = max(1, int(round(0.2 * n))) if n >= 3 else 0
            n_train = min(n_train, max(n - n_dev - 1, 1)) if n - n_dev >= 2 else max(n - 1, 1)
            train = arr[:n_train]
            dev = arr[n_train:n_train + n_dev]
            test = arr[n_train + n_dev:]
            if len(test) == 0 and len(dev) > 0:
                test = dev[-1:]
                dev = dev[:-1]
            return train, dev, test

        pos_train, pos_dev, pos_test = split_arr(pg)
        neg_train, neg_dev, neg_test = split_arr(ng)

        train_g = set(pos_train) | set(neg_train)
        dev_g = set(pos_dev) | set(neg_dev)
        test_g = set(pos_test) | set(neg_test)

        if not train_g or not dev_g or not test_g:
            continue

        tmp = df.copy()
        tmp["split"] = "unused"
        tmp.loc[tmp[group_col].astype(str).isin(train_g), "split"] = "train"
        tmp.loc[tmp[group_col].astype(str).isin(dev_g), "split"] = "dev"
        tmp.loc[tmp[group_col].astype(str).isin(test_g), "split"] = "test"

        if has_both_classes(tmp, "train") and has_both_classes(tmp, "dev") and has_both_classes(tmp, "test"):
            return seed + offset, tmp, "train_dev_test"

    return None, None, None


def make_train_test_split(df, group_col, seed):
    group_pos = df.groupby(group_col)["should_retrieve"].sum()
    pos_groups = np.array(sorted(group_pos[group_pos > 0].index.astype(str)))
    neg_groups = np.array(sorted(group_pos[group_pos == 0].index.astype(str)))

    rng = np.random.default_rng(seed)
    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)

    n_test_pos = max(1, int(round(0.2 * len(pos_groups))))
    n_test_neg = max(1, int(round(0.2 * len(neg_groups)))) if len(neg_groups) > 0 else 0

    test_g = set(pos_groups[:n_test_pos]) | set(neg_groups[:n_test_neg])
    train_g = set(pos_groups[n_test_pos:]) | set(neg_groups[n_test_neg:])

    tmp = df.copy()
    tmp["split"] = np.where(tmp[group_col].astype(str).isin(test_g), "test", "train")

    if not has_both_classes(tmp, "train") or not has_both_classes(tmp, "test"):
        raise RuntimeError("Cannot construct train/test split with both benefit classes.")

    return seed, tmp, "train_test"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--di_threshold", type=float, default=0.105)
    parser.add_argument("--de_threshold", type=float, default=0.91)
    args = parser.parse_args()

    base = Path(args.base)
    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(base / "generated_di_de_claims.csv")

    if "response_id" in df.columns and df["response_id"].astype(str).nunique() > 1:
        df["eval_group_id"] = df["response_id"].astype(str)
        group_source = "response_id"
    else:
        df["eval_group_id"] = df.apply(make_hash_group, axis=1)
        group_source = "hash(topic,question,output)"

    group_col = "eval_group_id"

    di_thr = float(args.di_threshold)
    de_thr = float(args.de_threshold)

    df["gold_label"] = df["label"].astype(int)
    df["di_pred_label"] = (df["p_i_supported"] >= di_thr).astype(int)
    df["de_pred_label"] = (df["p_e_supported"] >= de_thr).astype(int)
    df["di_correct"] = (df["di_pred_label"] == df["gold_label"]).astype(int)
    df["de_correct"] = (df["de_pred_label"] == df["gold_label"]).astype(int)
    df["should_retrieve"] = ((df["di_correct"] == 0) & (df["de_correct"] == 1)).astype(int)

    eps = 1e-12
    df["di_score_supported"] = df["p_i_supported"].astype(float)
    df["di_score_hallucination"] = 1.0 - df["di_score_supported"]

    p = np.clip(df["di_score_supported"].values, eps, 1.0 - eps)
    df["di_entropy"] = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    df["di_margin"] = np.abs(2.0 * df["di_score_supported"] - 1.0)
    df["di_uncertainty"] = 1.0 - df["di_margin"]
    df["di_risk"] = 1.0 - df["di_score_supported"]
    df["di_confidence"] = df["di_margin"]

    for col in ["question", "sentence", "claim"]:
        df[col] = df[col].fillna("").astype(str)

    df["question_char_len"] = df["question"].str.len()
    df["question_word_len"] = df["question"].str.split().str.len()
    df["sentence_char_len"] = df["sentence"].str.len()
    df["sentence_word_len"] = df["sentence"].str.split().str.len()
    df["claim_char_len"] = df["claim"].str.len()
    df["claim_word_len"] = df["claim"].str.split().str.len()
    df["claim_len"] = df["claim_char_len"]

    feature_cols = [
        "di_score_supported",
        "di_score_hallucination",
        "di_entropy",
        "di_margin",
        "di_uncertainty",
        "di_risk",
        "di_confidence",
        "question_char_len",
        "question_word_len",
        "sentence_char_len",
        "sentence_word_len",
        "claim_char_len",
        "claim_word_len",
        "claim_len",
    ]

    used_seed, split_df, split_type = try_three_way_split(df, group_col, args.seed)

    if split_df is None:
        used_seed, split_df, split_type = make_train_test_split(df, group_col, args.seed)

    df = split_df

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = df["should_retrieve"].astype(int).values

    if split_type == "train_dev_test":
        train_idx = df["split"].eq("train").values
        dev_idx = df["split"].eq("dev").values
        test_idx = df["split"].eq("test").values

        best_c = None
        best_dev_ap = -1.0
        for C in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=args.seed,
                )),
            ])
            model.fit(X.loc[train_idx], y[train_idx])
            dev_score = model.predict_proba(X.loc[dev_idx])[:, 1]
            dev_ap = average_precision_score(y[dev_idx], dev_score)
            if dev_ap > best_dev_ap:
                best_dev_ap = float(dev_ap)
                best_c = C

        final_train_idx = train_idx | dev_idx
        final_c = best_c
    else:
        test_idx = df["split"].eq("test").values
        final_train_idx = df["split"].eq("train").values
        final_c = 1.0
        best_dev_ap = None

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=final_c,
            class_weight="balanced",
            max_iter=2000,
            solver="liblinear",
            random_state=args.seed,
        )),
    ])

    model.fit(X.loc[final_train_idx], y[final_train_idx])
    df["policy_score"] = model.predict_proba(X)[:, 1]

    diagnostics = {
        "seed": args.seed,
        "used_seed": used_seed,
        "split_type": split_type,
        "group_col": group_col,
        "group_source": group_source,
        "di_threshold": di_thr,
        "de_threshold": de_thr,
        "best_c": final_c,
        "best_dev_ap": best_dev_ap,
        "num_rows": int(len(df)),
        "num_groups": int(df[group_col].nunique()),
        "benefit_positive_rows": int(df["should_retrieve"].sum()),
        "benefit_positive_groups": int((df.groupby(group_col)["should_retrieve"].sum() > 0).sum()),
        "feature_cols": feature_cols,
    }

    for split in sorted(df["split"].unique()):
        idx = df["split"].eq(split).values
        yy = y[idx]
        ss = df.loc[idx, "policy_score"].values
        diagnostics[split] = {
            "rows": int(idx.sum()),
            "groups": int(df.loc[idx, group_col].nunique()),
            "benefit_pos": int(df.loc[idx, "should_retrieve"].sum()),
            "benefit_neg": int((1 - df.loc[idx, "should_retrieve"]).sum()),
            "router_auroc": float(roc_auc_score(yy, ss)) if len(np.unique(yy)) == 2 else None,
            "router_aupr": float(average_precision_score(yy, ss)) if len(np.unique(yy)) == 2 else None,
        }

    all_path = out_dir / "generated_di_de_policy_claims_group_split_all.csv"
    test_path = out_dir / "generated_di_de_policy_claims_group_split_test.csv"

    df.to_csv(all_path, index=False)
    df[df["split"].eq("test")].to_csv(test_path, index=False)

    with open(out_dir / "policy_model.pkl", "wb") as f:
        pickle.dump({"model": model, "feature_cols": feature_cols, "diagnostics": diagnostics}, f)

    with open(out_dir / "group_split_info.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, ensure_ascii=False, indent=2)

    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
    print("saved test:", test_path)


if __name__ == "__main__":
    main()
