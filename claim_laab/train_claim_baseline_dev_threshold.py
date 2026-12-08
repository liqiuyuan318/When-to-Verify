#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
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

GLOBAL_INPUT_MODE = "wrapped_claim"
GLOBAL_INPUT_FIELD = "input_text"


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def read_jsonl(path: str) -> List[Dict[str, object]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_first(row: Dict[str, object], keys: Tuple[str, ...], default: str = "") -> str:
    for k in keys:
        if k in row and row[k] is not None:
            v = str(row[k]).strip()
            if v:
                return v
    return default


def find_label(row: Dict[str, object]) -> int:
    for k in ["label", "gold_supported", "supported", "y", "gold"]:
        if k in row and row[k] is not None:
            x = row[k]
            if isinstance(x, str):
                s = x.strip().lower()
                if s in {"1", "supported", "support", "true", "factual"}:
                    return 1
                if s in {
                    "0",
                    "unsupported",
                    "not_supported",
                    "not supported",
                    "false",
                    "hallucinated",
                    "hallucination",
                    "not_enough_info",
                    "nei",
                }:
                    return 0
            return int(float(x))
    raise ValueError(f"Cannot find label in row keys: {list(row.keys())}")


def claim_input_text(row: Dict[str, object]) -> str:
    """
    Strict no-evidence intrinsic input.

    Important for RAGTruth:
    - Do NOT use question, prompt, evidence, context, compact_evidence, source, or source document.
    - RAGTruth stores the source document inside question/prompt-like fields, so those fields are excluded.
    """
    topic = get_first(row, ("topic", "title", "entity", "domain", "task_type"), "")
    sentence = get_first(row, ("sentence", "source_sentence", "segment"), "")
    claim = get_first(row, ("claim", "atomic_claim", "fact"), "")

    if not claim:
        claim = sentence

    parts = [
        "Task: Estimate whether the target statement is factually supported, without using external evidence or source documents."
    ]

    if topic:
        parts.append(f"Topic or domain: {topic}")

    if sentence and sentence != claim:
        parts.append(f"Local sentence: {sentence}")

    parts.append(f"Target statement: {claim}")
    parts.append("Label meaning: supported = 1, unsupported or hallucinated = 0.")

    return "\n".join(parts)


def judgment_input_text(row: Dict[str, object]) -> str:
    text = get_first(row, ("text", "input"), "")
    if not text:
        raise ValueError("judgment task requires a text/input field.")
    return text


def raw_input_text(row: Dict[str, object], input_field: str = "input_text") -> str:
    """
    Use pre-built input text directly.

    This is needed for evidence-view training, where the jsonl file already
    contains a complete input such as:
      Target triplet + Verbalized claim + Question + Model response + Reference evidence

    It avoids wrapping the input with the no-evidence prompt in claim_input_text().
    """
    keys = (input_field, "input_text", "text", "input", "claim", "sentence", "segment")
    text = get_first(row, keys, "")
    if not text:
        raise ValueError(f"raw input mode cannot find a non-empty input field from keys: {keys}")
    return text


def classification_metrics(y_true, y_score, threshold: float = 0.5):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    # labels: 1 = supported, 0 = hallucinated/unsupported
    hallucination_gold = 1 - y_true
    hallucination_pred = 1 - y_pred
    num_hallu = int(hallucination_gold.sum())
    miss_rate = float(
        ((hallucination_gold == 1) & (hallucination_pred == 0)).sum() / max(num_hallu, 1)
    )

    out = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "supported_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "hallucination_f1": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "supported_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "supported_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "hallucination_precision": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "hallucination_recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "miss_rate": miss_rate,
        "num_hallucination": num_hallu,
        "num_supported": int(y_true.sum()),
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
    }

    try:
        out["auroc"] = float(roc_auc_score(y_true, y_score))
    except Exception:
        out["auroc"] = None

    try:
        out["aupr_supported"] = float(average_precision_score(y_true, y_score))
        out["aupr_hallucination"] = float(average_precision_score(1 - y_true, 1 - y_score))
    except Exception:
        out["aupr_supported"] = None
        out["aupr_hallucination"] = None

    return out


class TextDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, object]],
        task: str,
        input_mode: Optional[str] = None,
        input_field: Optional[str] = None,
    ):
        self.rows = rows
        self.task = task
        self.input_mode = input_mode or GLOBAL_INPUT_MODE
        self.input_field = input_field or GLOBAL_INPUT_FIELD

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.rows[idx]

        if self.task == "claim":
            if self.input_mode == "raw":
                text = raw_input_text(row, self.input_field)
            elif self.input_mode == "wrapped_claim":
                text = claim_input_text(row)
            else:
                raise ValueError(f"Unknown input_mode: {self.input_mode}")
            label = find_label(row)

        elif self.task == "judgment":
            text = judgment_input_text(row)
            label = int(row["judgment_label"])
        else:
            raise ValueError(f"Unknown task: {self.task}")

        return {
            "text": text,
            "label": int(label),
            "row": row,
        }

def collate_fn(batch, tokenizer, max_length: int):
    texts = [item["text"] for item in batch]
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    rows = [item["row"] for item in batch]

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    return encoded, labels, rows


def make_loader(
    rows: List[Dict[str, object]],
    task: str,
    tokenizer,
    max_length: int,
    batch_size: int,
    shuffle: bool,
):
    dataset = TextDataset(rows, task)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_fn(batch, tokenizer, max_length),
    )


def resolve_split_paths(args) -> Tuple[str, str, str]:
    if args.train_path and args.dev_path and args.test_path:
        return args.train_path, args.dev_path, args.test_path

    train_path = os.path.join(args.data_dir, args.train_name)
    dev_path = os.path.join(args.data_dir, args.dev_name)
    test_path = os.path.join(args.data_dir, args.test_name)
    return train_path, dev_path, test_path


def compute_class_weights(
    rows: List[Dict[str, object]],
    task: str,
    mode: str,
) -> Optional[torch.Tensor]:
    if mode == "none":
        return None

    labels = []
    for row in rows:
        if task == "claim":
            labels.append(int(find_label(row)))
        elif task == "judgment":
            labels.append(int(row["judgment_label"]))
        else:
            raise ValueError(f"Unknown task: {task}")

    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=2)
    counts = np.maximum(counts, 1)
    total = len(labels)

    if mode == "balanced":
        weights = total / (2.0 * counts)
    else:
        raise ValueError(f"Unsupported class_weight mode: {mode}")

    print("class counts:", counts.tolist())
    print("class weights:", weights.tolist())
    return torch.tensor(weights, dtype=torch.float)


@torch.no_grad()
def evaluate(model, loader, device, threshold: float = 0.5):
    model.eval()

    y_true: List[int] = []
    y_score: List[float] = []
    rows_out: List[Dict[str, object]] = []

    for encoded, labels, rows in tqdm(loader, desc="eval", leave=False):
        encoded = {k: v.to(device) for k, v in encoded.items()}

        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()

        y_score.extend(probs)
        y_true.extend(labels.tolist())

        for row, score in zip(rows, probs):
            out = dict(row)
            out["score_positive"] = float(score)
            out["score_supported"] = float(score)
            out["score_hallucination"] = float(1.0 - score)
            out["prediction"] = int(score >= threshold)
            rows_out.append(out)

    return classification_metrics(y_true, y_score, threshold=threshold), rows_out


@torch.no_grad()
def collect_scores(model, loader, device) -> Tuple[List[int], List[float]]:
    """Collect gold labels and supported-class probabilities without thresholding."""
    model.eval()

    y_true: List[int] = []
    y_score: List[float] = []

    for encoded, labels, _ in tqdm(loader, desc="collect_scores", leave=False):
        encoded = {k: v.to(device) for k, v in encoded.items()}
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()

        y_score.extend(probs)
        y_true.extend(labels.tolist())

    return y_true, y_score


def find_best_threshold(
    y_true: List[int],
    y_score: List[float],
    metric_name: str = "macro_f1",
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    num_thresholds: int = 181,
) -> Tuple[float, float]:
    """Sweep thresholds on dev scores and return the best threshold/value."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)

    best_t = 0.5
    best_v = -1.0

    for t in np.linspace(min_threshold, max_threshold, num_thresholds):
        y_pred = (y_score_arr >= t).astype(int)

        if metric_name == "macro_f1":
            v = f1_score(y_true_arr, y_pred, average="macro", zero_division=0)
        elif metric_name == "hallucination_f1":
            v = f1_score(y_true_arr, y_pred, pos_label=0, zero_division=0)
        elif metric_name == "accuracy":
            v = accuracy_score(y_true_arr, y_pred)
        else:
            raise ValueError(f"Unsupported threshold metric: {metric_name}")

        if float(v) > best_v:
            best_v = float(v)
            best_t = float(t)

    return best_t, best_v


def select_threshold_from_dev(
    y_true: List[int],
    y_score: List[float],
    threshold_metric: str,
) -> Tuple[float, Dict[str, float]]:
    """Select the operating threshold using only dev scores."""
    best_t_macro, best_v_macro = find_best_threshold(y_true, y_score, "macro_f1")
    best_t_hallu, best_v_hallu = find_best_threshold(y_true, y_score, "hallucination_f1")
    best_t_acc, best_v_acc = find_best_threshold(y_true, y_score, "accuracy")

    if threshold_metric == "fixed_0.5":
        selected_threshold = 0.5
    elif threshold_metric == "macro_f1":
        selected_threshold = best_t_macro
    elif threshold_metric == "hallucination_f1":
        selected_threshold = best_t_hallu
    elif threshold_metric == "accuracy":
        selected_threshold = best_t_acc
    else:
        raise ValueError(f"Unsupported threshold_metric: {threshold_metric}")

    info = {
        "threshold_metric": threshold_metric,
        "selected_threshold": float(selected_threshold),
        "best_dev_macro_threshold": float(best_t_macro),
        "best_dev_macro_f1": float(best_v_macro),
        "best_dev_hallucination_threshold": float(best_t_hallu),
        "best_dev_hallucination_f1": float(best_v_hallu),
        "best_dev_accuracy_threshold": float(best_t_acc),
        "best_dev_accuracy": float(best_v_acc),
    }
    return float(selected_threshold), info


def save_model(model, tokenizer, output_dir: str):
    ensure_dir(output_dir)
    save_model_obj = model.module if hasattr(model, "module") else model
    save_model_obj.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


def train(args):
    set_seed(args.seed)

    global GLOBAL_INPUT_MODE, GLOBAL_INPUT_FIELD
    GLOBAL_INPUT_MODE = args.input_mode
    GLOBAL_INPUT_FIELD = args.input_field

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ensure_dir(args.output_dir)
    train_path, dev_path, test_path = resolve_split_paths(args)

    print("=" * 80)
    print("Training baseline")
    print(f"task:          {args.task}")
    print(f"train_path:    {train_path}")
    print(f"dev_path:      {dev_path}")
    print(f"test_path:     {test_path}")
    print(f"model:         {args.model_name_or_path}")
    print(f"output_dir:    {args.output_dir}")
    print(f"device:        {device}")
    print(f"data_parallel: {args.data_parallel}")
    print("=" * 80)

    train_rows = read_jsonl(train_path)
    dev_rows = read_jsonl(dev_path)
    test_rows = read_jsonl(test_path)

    print(f"train examples: {len(train_rows)}")
    print(f"dev examples:   {len(dev_rows)}")
    print(f"test examples:  {len(test_rows)}")

    if train_rows:
        print("=" * 80)
        print(f"Example input mode: {args.input_mode}")
        if args.input_mode == "raw":
            print(raw_input_text(train_rows[0], args.input_field)[:1500])
        else:
            print(claim_input_text(train_rows[0])[:1500])
        print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=2,
    )
    model.to(device)

    if torch.cuda.device_count() > 1 and device.type == "cuda" and args.data_parallel:
        print(f"Using DataParallel with {torch.cuda.device_count()} visible GPUs.")
        model = torch.nn.DataParallel(model)

    train_loader = make_loader(
        train_rows,
        args.task,
        tokenizer,
        args.max_length,
        args.batch_size,
        shuffle=True,
    )
    dev_loader = make_loader(
        dev_rows,
        args.task,
        tokenizer,
        args.max_length,
        args.eval_batch_size,
        shuffle=False,
    )
    test_loader = make_loader(
        test_rows,
        args.task,
        tokenizer,
        args.max_length,
        args.eval_batch_size,
        shuffle=False,
    )

    class_weights = compute_class_weights(train_rows, args.task, args.class_weight)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_dev = -1.0
    best_epoch = -1
    best_dir = os.path.join(args.output_dir, "best_model")
    ensure_dir(best_dir)

    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        progress = tqdm(train_loader, desc=f"epoch {epoch}")

        for step, (encoded, labels, _) in enumerate(progress, start=1):
            encoded = {k: v.to(device) for k, v in encoded.items()}
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(**encoded).logits

                if class_weights is None:
                    loss = torch.nn.functional.cross_entropy(logits, labels)
                else:
                    loss = torch.nn.functional.cross_entropy(
                        logits,
                        labels,
                        weight=class_weights,
                    )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_value = float(loss.detach().cpu())
            total_loss += loss_value
            progress.set_postfix(loss=total_loss / step)

        avg_train_loss = total_loss / max(len(train_loader), 1)

        # Tune the operating threshold on the development split for this epoch.
        dev_y_true, dev_y_score = collect_scores(model, dev_loader, device)
        epoch_threshold, epoch_threshold_info = select_threshold_from_dev(
            dev_y_true,
            dev_y_score,
            args.threshold_metric,
        )
        dev_metrics = classification_metrics(dev_y_true, dev_y_score, threshold=epoch_threshold)

        epoch_result = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "dev": dev_metrics,
            "dev_threshold_info": epoch_threshold_info,
        }
        history.append(epoch_result)

        print("=" * 80)
        print(json.dumps(epoch_result, indent=2, ensure_ascii=False))
        print("=" * 80)

        if args.threshold_metric == "hallucination_f1":
            current_score = dev_metrics.get("hallucination_f1", 0.0)
        elif args.threshold_metric == "accuracy":
            current_score = dev_metrics.get("accuracy", 0.0)
        else:
            current_score = dev_metrics.get("macro_f1", 0.0)

        if current_score > best_dev:
            best_dev = current_score
            best_epoch = epoch
            save_model(model, tokenizer, best_dir)
            print(
                f"Saved best model to {best_dir} with "
                f"dev_{args.threshold_metric}={best_dev:.6f} "
                f"at threshold={epoch_threshold:.4f}"
            )

    print("=" * 80)
    print(f"Loading best model from epoch {best_epoch}: {best_dir}")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(best_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(best_dir)
    model.to(device)

    if torch.cuda.device_count() > 1 and device.type == "cuda" and args.data_parallel:
        print(f"Using DataParallel for final evaluation with {torch.cuda.device_count()} visible GPUs.")
        model = torch.nn.DataParallel(model)

    train_eval_loader = make_loader(
        train_rows,
        args.task,
        tokenizer,
        args.max_length,
        args.eval_batch_size,
        shuffle=False,
    )
    dev_loader = make_loader(
        dev_rows,
        args.task,
        tokenizer,
        args.max_length,
        args.eval_batch_size,
        shuffle=False,
    )
    test_loader = make_loader(
        test_rows,
        args.task,
        tokenizer,
        args.max_length,
        args.eval_batch_size,
        shuffle=False,
    )

    # Recompute the selected threshold on the dev split using the best checkpoint,
    # then fix this threshold for train/dev/test outputs.
    dev_y_true, dev_y_score = collect_scores(model, dev_loader, device)
    selected_threshold, threshold_info = select_threshold_from_dev(
        dev_y_true,
        dev_y_score,
        args.threshold_metric,
    )

    train_metrics, train_predictions = evaluate(
        model, train_eval_loader, device, threshold=selected_threshold
    )
    dev_metrics, dev_predictions = evaluate(
        model, dev_loader, device, threshold=selected_threshold
    )
    test_metrics, test_predictions = evaluate(
        model, test_loader, device, threshold=selected_threshold
    )

    metrics = {
        "task": args.task,
        "best_epoch": best_epoch,
        "best_dev_selection_score": best_dev,
        "threshold_metric": args.threshold_metric,
        "selected_threshold": selected_threshold,
        "threshold_info": threshold_info,
        "train": train_metrics,
        "dev": dev_metrics,
        "test": test_metrics,
        "history": history,
        "args": vars(args),
        "train_path": train_path,
        "dev_path": dev_path,
        "test_path": test_path,
    }

    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    pd.DataFrame(train_predictions).to_csv(
        os.path.join(args.output_dir, "train_predictions.csv"),
        index=False,
    )
    pd.DataFrame(dev_predictions).to_csv(
        os.path.join(args.output_dir, "dev_predictions.csv"),
        index=False,
    )
    pd.DataFrame(test_predictions).to_csv(
        os.path.join(args.output_dir, "test_predictions.csv"),
        index=False,
    )

    print("=" * 80)
    print("Final metrics")
    print("=" * 80)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved outputs to: {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_path", default=None)
    parser.add_argument("--dev_path", default=None)
    parser.add_argument("--test_path", default=None)

    parser.add_argument("--data_dir", default="local/FActScore/data/claim_splits")
    parser.add_argument("--train_name", default="train.jsonl")
    parser.add_argument("--dev_name", default="dev.jsonl")
    parser.add_argument("--test_name", default="test.jsonl")

    parser.add_argument("--output_dir", default="outputs/factscore_claim_baseline")
    parser.add_argument("--task", choices=["claim", "judgment"], default="claim")
    parser.add_argument(
        "--input_mode",
        choices=["wrapped_claim", "raw"],
        default="wrapped_claim",
        help="wrapped_claim uses claim_input_text(); raw directly uses --input_field from jsonl.",
    )
    parser.add_argument(
        "--input_field",
        default="input_text",
        help="Field used when --input_mode raw. Usually input_text or claim.",
    )
    parser.add_argument("--model_name_or_path", default="microsoft/deberta-v3-large")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=43)

    parser.add_argument("--epochs", "--num_train_epochs", dest="epochs", type=int, default=3)
    parser.add_argument("--lr", "--learning_rate", dest="lr", type=float, default=2e-5)

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument(
        "--class_weight",
        choices=["none", "balanced"],
        default="none",
        help="Use 'balanced' to upweight the minority class.",
    )
    parser.add_argument(
        "--threshold_metric",
        choices=["fixed_0.5", "macro_f1", "hallucination_f1", "accuracy"],
        default="macro_f1",
        help=(
            "How to select the binary decision threshold on the development split. "
            "Use fixed_0.5 for the old behavior."
        ),
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use mixed precision training on CUDA.",
    )
    parser.add_argument(
        "--data_parallel",
        action="store_true",
        help="Use torch.nn.DataParallel on all visible GPUs.",
    )

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
