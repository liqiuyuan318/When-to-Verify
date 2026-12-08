import argparse
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_label(row: Dict) -> int:
    """
    FActScore claim-level convention:
      label=1 means supported / factual
      label=0 means unsupported / hallucinated
    """
    if "label" not in row:
        raise KeyError("Each row must contain `label`.")
    return int(row["label"])


def get_first(row: Dict, keys: Tuple[str, ...], default: str = "") -> str:
    for k in keys:
        if k in row and row[k] is not None:
            v = str(row[k]).strip()
            if v:
                return v
    return default


def build_evidence_input(row: Dict) -> str:
    """
    Build evidence-view input for D_e.

    For RAGTruth, prompt/question can contain a very long source document.
    We therefore prioritize compact_question and compact_evidence when available,
    and put the target segment/claim before evidence to avoid truncation.
    """
    task_type = get_first(row, ("task_type", "domain", "source"), "")
    question = get_first(
        row,
        ("compact_question", "instruction", "question_short", "question", "prompt", "query"),
        "",
    )
    topic = get_first(row, ("topic", "title", "entity"), "")
    segment = get_first(row, ("segment", "sentence", "source_sentence", "claim"), "")
    claim = get_first(row, ("claim", "atomic_claim", "fact", "segment", "sentence"), segment)
    evidence = get_first(
        row,
        (
            "compact_evidence",
            "evidence",
            "retrieved_evidence",
            "wiki_evidence",
            "context",
            "source_info",
            "reference",
            "ref",
            "source",
        ),
        "",
    )

    parts = [
        "Task: Determine whether the target segment or claim is supported by the evidence.",
    ]

    if task_type:
        parts.append(f"Task type: {task_type}")
    if topic:
        parts.append(f"Topic: {topic}")
    if question:
        # Important for RAGTruth: avoid putting the full source document first.
        parts.append(f"Instruction / Question: {str(question)[:500]}")
    if segment:
        parts.append(f"Target segment: {segment}")
    if claim and claim != segment:
        parts.append(f"Target claim: {claim}")
    if evidence:
        parts.append(f"Evidence: {evidence}")

    return "\n\n".join(parts)


class EvidenceDataset(Dataset):
    def __init__(self, rows: List[Dict]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        text = build_evidence_input(row)
        label = get_label(row)
        return {
            "text": text,
            "label": label,
            "row": row,
        }


def collate_fn(batch, tokenizer, max_length: int):
    texts = [x["text"] for x in batch]
    labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
    rows = [x["row"] for x in batch]

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    return encoded, labels, rows


def make_loader(
    rows: List[Dict],
    tokenizer,
    max_length: int,
    batch_size: int,
    shuffle: bool,
):
    dataset = EvidenceDataset(rows)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_fn(batch, tokenizer, max_length),
    )


def compute_class_weights(rows: List[Dict], device, mode: str):
    if mode == "none":
        return None

    labels = [get_label(x) for x in rows]
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    total = counts.sum()

    if mode == "balanced":
        weights = total / (2.0 * np.maximum(counts, 1.0))
    else:
        raise ValueError(f"Unknown class_weight mode: {mode}")

    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    print(f"class counts: {counts.tolist()}")
    print(f"class weights: {weights.detach().cpu().tolist()}")
    return weights


def classification_metrics(y_true: List[int], y_score: List[float], threshold: float = 0.5) -> Dict:
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_score_arr = np.asarray(y_score, dtype=np.float32)
    y_pred_arr = (y_score_arr >= threshold).astype(np.int64)

    out = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro")),
        "supported_f1": float(f1_score(y_true_arr, y_pred_arr, pos_label=1)),
        "hallucination_f1": float(f1_score(y_true_arr, y_pred_arr, pos_label=0)),
        "supported_precision": float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "supported_recall": float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "hallucination_precision": float(precision_score(y_true_arr, y_pred_arr, pos_label=0, zero_division=0)),
        "hallucination_recall": float(recall_score(y_true_arr, y_pred_arr, pos_label=0, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true_arr,
            y_pred_arr,
            labels=[0, 1],
            target_names=["unsupported", "supported"],
            digits=4,
            output_dict=True,
            zero_division=0,
        ),
    }

    try:
        out["auroc"] = float(roc_auc_score(y_true_arr, y_score_arr))
    except Exception:
        out["auroc"] = None

    try:
        out["aupr_supported"] = float(average_precision_score(y_true_arr, y_score_arr))
        out["aupr_hallucination"] = float(average_precision_score(1 - y_true_arr, 1 - y_score_arr))
    except Exception:
        out["aupr_supported"] = None
        out["aupr_hallucination"] = None

    return out


@torch.no_grad()
def evaluate(model, loader, device, threshold: float = 0.5) -> Tuple[Dict, List[Dict]]:
    model.eval()

    y_true = []
    y_score = []
    pred_rows = []

    for encoded, labels, rows in tqdm(loader, desc="evaluate", leave=False):
        encoded = {k: v.to(device) for k, v in encoded.items()}
        labels = labels.to(device)

        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[:, 1]

        batch_scores = probs.detach().cpu().tolist()
        batch_labels = labels.detach().cpu().tolist()

        y_true.extend(batch_labels)
        y_score.extend(batch_scores)

        for row, score in zip(rows, batch_scores):
            out = dict(row)
            out["de_student_score_positive"] = float(score)
            out["de_student_score_supported"] = float(score)
            out["de_student_score_hallucination"] = float(1.0 - score)
            out["de_student_prediction"] = int(score >= threshold)
            pred_rows.append(out)

    metrics = classification_metrics(y_true, y_score, threshold=threshold)
    return metrics, pred_rows


def find_best_threshold(y_true: List[int], y_score: List[float], metric_name: str = "macro_f1"):
    best_t = 0.5
    best_v = -1.0

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_score_arr = np.asarray(y_score, dtype=np.float32)

    for t in np.linspace(0.05, 0.95, 181):
        y_pred = (y_score_arr >= t).astype(np.int64)

        if metric_name == "macro_f1":
            v = f1_score(y_true_arr, y_pred, average="macro")
        elif metric_name == "hallucination_f1":
            v = f1_score(y_true_arr, y_pred, pos_label=0)
        else:
            raise ValueError(metric_name)

        if v > best_v:
            best_v = float(v)
            best_t = float(t)

    return best_t, best_v


@torch.no_grad()
def collect_scores(model, loader, device) -> Tuple[List[int], List[float]]:
    model.eval()
    y_true = []
    y_score = []

    for encoded, labels, rows in tqdm(loader, desc="collect_scores", leave=False):
        encoded = {k: v.to(device) for k, v in encoded.items()}
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[:, 1]

        y_true.extend(labels.tolist())
        y_score.extend(probs.detach().cpu().tolist())

    return y_true, y_score


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def train(args):
    set_seed(args.seed)
    ensure_dir(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)

    print("=" * 80)
    print("Training D_e-student evidence-view detector")
    print(f"train_path: {args.train_path}")
    print(f"dev_path:   {args.dev_path}")
    print(f"test_path:  {args.test_path}")
    print(f"model:      {args.model_name_or_path}")
    print(f"output_dir: {args.output_dir}")
    print(f"device:     {device}")
    print("=" * 80)

    train_rows = read_jsonl(args.train_path)
    dev_rows = read_jsonl(args.dev_path)
    test_rows = read_jsonl(args.test_path)

    print(f"train examples: {len(train_rows)}")
    print(f"dev examples:   {len(dev_rows)}")
    print(f"test examples:  {len(test_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=2,
    )
    model.to(device)

    if args.data_parallel and device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using DataParallel with {torch.cuda.device_count()} GPUs.")
        model = torch.nn.DataParallel(model)

    train_loader = make_loader(
        train_rows,
        tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        shuffle=True,
    )
    dev_loader = make_loader(
        dev_rows,
        tokenizer,
        max_length=args.max_length,
        batch_size=args.eval_batch_size,
        shuffle=False,
    )
    test_loader = make_loader(
        test_rows,
        tokenizer,
        max_length=args.max_length,
        batch_size=args.eval_batch_size,
        shuffle=False,
    )

    class_weights = compute_class_weights(train_rows, device, args.class_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    total_steps = len(train_loader) * args.num_train_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    use_amp = args.amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_dev_macro = -1.0
    best_epoch = -1
    best_dir = os.path.join(args.output_dir, "best_model")

    patience_counter = 0
    history = []

    for epoch in range(1, args.num_train_epochs + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for step, (encoded, labels, rows) in enumerate(pbar, start=1):
            encoded = {k: v.to(device) for k, v in encoded.items()}
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(**encoded).logits
                loss = F.cross_entropy(logits, labels, weight=class_weights)

            scaler.scale(loss).backward()

            if args.max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += float(loss.detach().cpu())
            pbar.set_postfix({"loss": total_loss / step})

        avg_train_loss = total_loss / max(len(train_loader), 1)

        dev_metrics, _ = evaluate(model, dev_loader, device, threshold=0.5)
        current_dev_macro = dev_metrics["macro_f1"]

        epoch_record = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "dev": dev_metrics,
        }
        history.append(epoch_record)

        print("=" * 80)
        print(f"Epoch {epoch}")
        print(f"train_loss: {avg_train_loss:.6f}")
        print(json.dumps(dev_metrics, indent=2, ensure_ascii=False))
        print("=" * 80)

        if current_dev_macro > best_dev_macro:
            best_dev_macro = current_dev_macro
            best_epoch = epoch
            patience_counter = 0

            ensure_dir(best_dir)
            model_to_save = unwrap_model(model)
            model_to_save.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

            print(f"New best model saved to: {best_dir}")
        else:
            patience_counter += 1
            print(f"No improvement. patience_counter={patience_counter}/{args.patience}")

        if args.patience > 0 and patience_counter >= args.patience:
            print("Early stopping triggered.")
            break

    print("=" * 80)
    print(f"Training finished. best_epoch={best_epoch}, best_dev_macro={best_dev_macro:.6f}")
    print("=" * 80)

    # Reload best checkpoint.
    tokenizer = AutoTokenizer.from_pretrained(best_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(best_dir)
    model.to(device)

    if args.data_parallel and device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using DataParallel for final evaluation with {torch.cuda.device_count()} GPUs.")
        model = torch.nn.DataParallel(model)

    train_loader_eval = make_loader(
        train_rows,
        tokenizer,
        max_length=args.max_length,
        batch_size=args.eval_batch_size,
        shuffle=False,
    )
    dev_loader = make_loader(
        dev_rows,
        tokenizer,
        max_length=args.max_length,
        batch_size=args.eval_batch_size,
        shuffle=False,
    )
    test_loader = make_loader(
        test_rows,
        tokenizer,
        max_length=args.max_length,
        batch_size=args.eval_batch_size,
        shuffle=False,
    )

    # Select optional threshold on dev.
    dev_y_true, dev_y_score = collect_scores(model, dev_loader, device)

    best_t_macro, best_dev_macro_t = find_best_threshold(dev_y_true, dev_y_score, "macro_f1")
    best_t_hallu, best_dev_hallu_t = find_best_threshold(dev_y_true, dev_y_score, "hallucination_f1")

    if args.threshold_metric == "fixed_0.5":
        selected_threshold = 0.5
    elif args.threshold_metric == "macro_f1":
        selected_threshold = best_t_macro
    elif args.threshold_metric == "hallucination_f1":
        selected_threshold = best_t_hallu
    else:
        raise ValueError(args.threshold_metric)

    final_train_metrics, train_preds = evaluate(model, train_loader_eval, device, threshold=selected_threshold)
    final_dev_metrics, dev_preds = evaluate(model, dev_loader, device, threshold=selected_threshold)
    final_test_metrics, test_preds = evaluate(model, test_loader, device, threshold=selected_threshold)

    # Skip saving train_predictions.csv to avoid excessive disk usage on large datasets.
    pd.DataFrame(train_preds).to_csv(os.path.join(args.output_dir, "train_predictions.csv"), index=False)
    pd.DataFrame(dev_preds).to_csv(os.path.join(args.output_dir, "dev_predictions.csv"), index=False)
    pd.DataFrame(test_preds).to_csv(os.path.join(args.output_dir, "test_predictions.csv"), index=False)

    result = {
        "best_epoch": best_epoch,
        "best_dev_macro_at_0.5": best_dev_macro,
        "threshold_metric": args.threshold_metric,
        "selected_threshold": selected_threshold,
        "best_dev_macro_threshold": best_t_macro,
        "best_dev_macro_f1": best_dev_macro_t,
        "best_dev_hallucination_threshold": best_t_hallu,
        "best_dev_hallucination_f1": best_dev_hallu_t,
        "train": final_train_metrics,
        "dev": final_dev_metrics,
        "test": final_test_metrics,
        "history": history,
        "args": vars(args),
    }

    write_json(os.path.join(args.output_dir, "metrics.json"), result)

    print("=" * 80)
    print("Final results")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_path",
        default="local/FActScore/data/claim_splits/train_with_evidence.jsonl",
    )
    parser.add_argument(
        "--dev_path",
        default="local/FActScore/data/claim_splits/dev_with_evidence.jsonl",
    )
    parser.add_argument(
        "--test_path",
        default="local/FActScore/data/claim_splits/test_with_evidence.jsonl",
    )

    parser.add_argument(
        "--model_name_or_path",
        default="microsoft/deberta-v3-large",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/factscore_evidence_view_student",
    )

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=16)

    parser.add_argument("--num_train_epochs", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--class_weight", choices=["none", "balanced"], default="none")
    parser.add_argument("--threshold_metric", choices=["fixed_0.5", "macro_f1", "hallucination_f1"], default="macro_f1")

    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--data_parallel", action="store_true")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()