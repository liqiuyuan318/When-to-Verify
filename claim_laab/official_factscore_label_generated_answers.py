import argparse
from tqdm import tqdm
import inspect
import sys
from pathlib import Path
import json
import os
from typing import Any, Dict, List, Optional


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def filter_kwargs(fn, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    FActScore versions may have slightly different signatures.
    Keep only kwargs accepted by the current installed version.
    """
    try:
        sig = inspect.signature(fn)
        allowed = set(sig.parameters.keys())
        return {k: v for k, v in kwargs.items() if k in allowed}
    except Exception:
        return kwargs


def normalize_label_from_decision(decision: Any) -> int:
    """
    Return:
      1 = supported
      0 = unsupported
     -1 = unknown / cannot parse
    """
    if isinstance(decision, bool):
        return 1 if decision else 0

    if isinstance(decision, (int, float)):
        if int(decision) == 1:
            return 1
        if int(decision) == 0:
            return 0

    s = str(decision).strip().lower()

    if s in {"s", "supported", "true", "yes", "1"}:
        return 1
    if s in {"ns", "not_supported", "not supported", "unsupported", "false", "no", "0"}:
        return 0

    return -1


def extract_fact_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj.strip()

    if isinstance(obj, dict):
        for key in [
            "fact",
            "atom",
            "atomic_fact",
            "atomic claim",
            "claim",
            "text",
            "statement",
        ]:
            if key in obj and obj[key]:
                return str(obj[key]).strip()

    return ""


def extract_label_from_obj(obj: Any) -> int:
    if isinstance(obj, dict):
        for key in [
            "label",
            "is_supported",
            "supported",
            "decision",
            "is_supported_by_evidence",
            "output",
        ]:
            if key in obj:
                return normalize_label_from_decision(obj[key])
    return -1


def flatten_official_outputs(
    raw_output: Dict[str, Any],
    input_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Try to robustly extract official FActScore atomic facts and labels.

    Different FActScore versions may return slightly different schemas.
    This function handles common patterns:
      - output["decisions"]
      - output["facts"]
      - nested list of dicts containing fact/label fields
    """
    flat_rows = []

    decisions = raw_output.get("decisions", None)
    facts = raw_output.get("facts", None)

    # Common case: decisions is list per generation.
    if isinstance(decisions, list):
        for i, item in enumerate(decisions):
            if i >= len(input_rows):
                break

            meta = input_rows[i]

            if isinstance(item, list):
                for j, d in enumerate(item):
                    fact = extract_fact_text(d)
                    label = extract_label_from_obj(d)

                    # Some versions may store a tuple/list: [fact, label]
                    if not fact and isinstance(d, (list, tuple)) and len(d) >= 1:
                        fact = extract_fact_text(d[0])
                    if label == -1 and isinstance(d, (list, tuple)) and len(d) >= 2:
                        label = normalize_label_from_decision(d[1])

                    if fact:
                        flat_rows.append(
                            {
                                "response_id": meta.get("response_id", f"gen_{i}"),
                                "topic": meta.get("topic", ""),
                                "question": meta.get("question", ""),
                                "generated_answer": meta.get("generated_answer", ""),
                                "official_fact_id": j,
                                "official_fact": fact,
                                "official_label": label,
                                "official_label_name": "SUPPORTED" if label == 1 else "UNSUPPORTED" if label == 0 else "UNKNOWN",
                                "raw_decision": d,
                            }
                        )

            elif isinstance(item, dict):
                fact = extract_fact_text(item)
                label = extract_label_from_obj(item)
                if fact:
                    flat_rows.append(
                        {
                            "response_id": meta.get("response_id", f"gen_{i}"),
                            "topic": meta.get("topic", ""),
                            "question": meta.get("question", ""),
                            "generated_answer": meta.get("generated_answer", ""),
                            "official_fact_id": 0,
                            "official_fact": fact,
                            "official_label": label,
                            "official_label_name": "SUPPORTED" if label == 1 else "UNSUPPORTED" if label == 0 else "UNKNOWN",
                            "raw_decision": item,
                        }
                    )

    # Fallback: facts only, no labels.
    if not flat_rows and isinstance(facts, list):
        for i, item in enumerate(facts):
            if i >= len(input_rows):
                break

            meta = input_rows[i]

            if isinstance(item, list):
                for j, f in enumerate(item):
                    fact = extract_fact_text(f)
                    label = extract_label_from_obj(f)
                    if fact:
                        flat_rows.append(
                            {
                                "response_id": meta.get("response_id", f"gen_{i}"),
                                "topic": meta.get("topic", ""),
                                "question": meta.get("question", ""),
                                "generated_answer": meta.get("generated_answer", ""),
                                "official_fact_id": j,
                                "official_fact": fact,
                                "official_label": label,
                                "official_label_name": "SUPPORTED" if label == 1 else "UNSUPPORTED" if label == 0 else "UNKNOWN",
                                "raw_decision": f,
                            }
                        )

    return flat_rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--generated_path",
        default="outputs/factscore_generated_answers/test_generated_answers.jsonl",
        help="JSONL with topic, question, generated_answer.",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/factscore_official_silver",
    )

    parser.add_argument(
        "--model_name",
        default="retrieval+ChatGPT",
        help="Official FActScore model_name, e.g. retrieval+ChatGPT or retrieval+llama+npm.",
    )
    parser.add_argument(
        "--data_dir",
        default="local/factscore_data",
    )
    parser.add_argument(
        "--cache_dir",
        default="local/factscore_data/cache",
    )
    parser.add_argument(
        "--hf_model_path",
        default="local/models/LLM-Research/Meta-Llama-3-8B-Instruct",
        help="HF/local model path used by OpenSourceFactScorer for retrieval+hf or retrieval+hf+npm.",
    )
    parser.add_argument(
        "--af_model_path",
        default="",
        help="Optional atomic-fact generation model path. If empty, use hf_model_path.",
    )
    parser.add_argument(
        "--model_dir",
        default="local/factscore_data",
        help="Model/cache directory for OpenSourceFactScorer.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device for OpenSourceFactScorer.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--torch_dtype",
        default="float16",
    )
    parser.add_argument(
        "--scorer_batch_size",
        type=int,
        default=4,
        help="Internal batch size for OpenSourceFactScorer.",
    )
    parser.add_argument(
        "--openai_key",
        default="",
        help="Path to OpenAI key file or key string if using retrieval+ChatGPT.",
    )
    parser.add_argument(
        "--gamma",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10,
        help="Run official scorer in chunks to reduce failure risk.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--cost_estimate",
        action="store_true",
        help="If supported by installed factscore version, estimate cost instead of running full scoring.",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    rows = read_jsonl(args.generated_path)
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    topics = [str(x.get("topic", "")) for x in rows]
    generations = [str(x.get("generated_answer", "")) for x in rows]

    print("=" * 80)
    print("Official FActScore silver labeling")
    print(f"generated_path: {args.generated_path}")
    print(f"num generations: {len(rows)}")
    print(f"model_name: {args.model_name}")
    print(f"data_dir: {args.data_dir}")
    print(f"cache_dir: {args.cache_dir}")
    print("=" * 80)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party"))
    from factscore.factscorer_open_source import OpenSourceFactScorer as FactScorer

    init_kwargs = {
        "model_name": args.model_name,
        "data_dir": args.data_dir,
        "model_dir": args.model_dir,
        "cache_dir": args.cache_dir,
        "hf_model_path": args.hf_model_path,
        "af_model_path": args.af_model_path if args.af_model_path else "",
        "device": args.device,
        "max_length": args.max_length,
        "torch_dtype": args.torch_dtype,
        "batch_size": args.scorer_batch_size,
        "openai_key": args.openai_key if args.openai_key else None,
    }
    init_kwargs = {k: v for k, v in init_kwargs.items() if v is not None}
    init_kwargs = filter_kwargs(FactScorer, init_kwargs)

    fs = FactScorer(**init_kwargs)

    all_raw_outputs = []
    all_flat_rows = []

    for start in range(0, len(rows), args.batch_size):
        end = min(start + args.batch_size, len(rows))
        batch_rows = rows[start:end]
        batch_topics = topics[start:end]
        batch_generations = generations[start:end]

        print(f"[Official FActScore] scoring {start}:{end} / {len(generations)} ({100.0 * end / max(1, len(generations)):.1f}%)", flush=True)

        score_kwargs = {
            "topics": batch_topics,
            "generations": batch_generations,
            "gamma": args.gamma,
            "cost_estimate": args.cost_estimate,
        }
        score_kwargs = filter_kwargs(fs.get_score, score_kwargs)

        raw = fs.get_score(**score_kwargs)

        raw_record = {
            "start": start,
            "end": end,
            "raw_output": raw,
        }
        all_raw_outputs.append(raw_record)

        flat = flatten_official_outputs(raw, batch_rows)
        all_flat_rows.extend(flat)

        write_json(
            os.path.join(args.output_dir, "official_factscore_raw_outputs.json"),
            all_raw_outputs,
        )
        write_jsonl(
            os.path.join(args.output_dir, "official_factscore_fact_labels.jsonl"),
            all_flat_rows,
        )

    print("=" * 80)
    print(f"Saved raw outputs: {os.path.join(args.output_dir, 'official_factscore_raw_outputs.json')}")
    print(f"Saved fact labels: {os.path.join(args.output_dir, 'official_factscore_fact_labels.jsonl')}")
    print(f"Extracted official facts: {len(all_flat_rows)}")
    print("=" * 80)


if __name__ == "__main__":
    main()