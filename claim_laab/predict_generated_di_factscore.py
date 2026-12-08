#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def get_first(row, keys, default=""):
    for k in keys:
        if k in row and pd.notna(row[k]):
            v = str(row[k]).strip()
            if v:
                return v
    return default


def claim_input_text(row):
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


class ClaimDataset(Dataset):
    def __init__(self, df):
        self.rows = df.to_dict("records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return claim_input_text(row), row


def collate(batch, tokenizer, max_length):
    texts = [x[0] for x in batch]
    rows = [x[1] for x in batch]
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return enc, rows


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    ds = ClaimDataset(df)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate(b, tokenizer, args.max_length),
    )

    scores = []
    for enc, rows in tqdm(dl, desc="predict Di"):
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits
        prob = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        scores.extend(prob.tolist())

    out = df.copy()
    out["p_i_supported"] = np.asarray(scores, dtype=float)
    out["h_i"] = 1.0 - out["p_i_supported"]
    out["di_score_supported"] = out["p_i_supported"]
    out["di_score_hallucination"] = out["h_i"]
    out["di_prediction_supported"] = (out["p_i_supported"] >= 0.5).astype(int)

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print("saved:", args.output_csv)
    print("shape:", out.shape)
    print(out[["id", "label", "claim", "p_i_supported", "p_e_supported"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
