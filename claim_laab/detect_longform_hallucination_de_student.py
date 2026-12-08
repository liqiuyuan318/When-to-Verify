import argparse
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# =========================
# Basic IO
# =========================

def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def write_jsonl(path: str, rows: List[Dict]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# =========================
# Text preprocessing
# =========================

def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []

    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def tokenize_simple(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+", str(text or "").lower())


def extract_numbers(text: str) -> List[str]:
    return re.findall(r"\b\d+(?:\.\d+)?\b", str(text or ""))


def extract_years(text: str) -> List[str]:
    return re.findall(r"\b(?:18|19|20|21)\d{2}\b", str(text or ""))


def extract_capitalized_entities(text: str) -> List[str]:
    pattern = r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b"
    ents = re.findall(pattern, str(text or ""))
    stop = {
        "Question", "Answer", "Evidence", "Claim", "Topic",
        "Supported", "Unsupported", "Not Enough Info",
    }
    return [e for e in ents if e not in stop]


def normalize_for_dedup(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# =========================
# Llama loading / generation
# Only used for claim extraction
# =========================

def load_llama(model_name_or_path: str, device: str = "auto"):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
    }

    if device == "auto":
        kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)

    if device != "auto":
        model.to(device)

    model.eval()
    return tokenizer, model


def model_device(model):
    device = getattr(model, "device", None)
    if device is None:
        device = next(model.parameters()).device
    return device


@torch.no_grad()
def llama_generate_batch(
    tokenizer,
    model,
    prompts: List[str],
    max_new_tokens: int = 128,
    max_length: int = 4096,
    temperature: float = 0.0,
    top_p: float = 1.0,
    do_sample: bool = False,
) -> List[str]:
    rendered_prompts = []

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            rendered_prompts.append(rendered)
    else:
        rendered_prompts = prompts

    encoded = tokenizer(
        rendered_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    encoded = {k: v.to(model_device(model)) for k, v in encoded.items()}
    input_len = encoded["input_ids"].shape[1]

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": do_sample,
    }

    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    output_ids = model.generate(**encoded, **gen_kwargs)

    decoded = tokenizer.batch_decode(
        output_ids[:, input_len:],
        skip_special_tokens=True,
    )
    return [x.strip() for x in decoded]


# =========================
# Claim extraction
# =========================

def build_claim_extraction_prompt(question: str, answer: str) -> str:
    return (
        "You are a precise atomic fact extractor for factuality evaluation.\n\n"
        "Task:\n"
        "Given a question and a generated answer, decompose the answer into atomic factual claims.\n"
        "Each claim must contain exactly one verifiable factual statement.\n\n"
        "Rules:\n"
        "1. Preserve the original sentence text in the `sentence` field.\n"
        "2. Resolve pronouns using the topic or main entity when possible. For example, replace `He` with the person's name.\n"
        "3. Split conjunctions into separate claims. For example, `won A and B` becomes two claims.\n"
        "4. Split bundled facts involving dates, locations, occupations, awards, family relations, and numbers.\n"
        "5. Do not include subjective or vague claims such as `he is well known`, `he is talented`, or `he loves music` unless they are directly verifiable.\n"
        "6. Do not infer new facts that are not stated in the answer.\n"
        "7. Keep claims short and self-contained.\n\n"
        "Output format:\n"
        "Return ONLY a valid JSON array. Do not output markdown. Do not output explanations.\n"
        "Each item must have exactly these fields:\n"
        "{\n"
        '  "sentence_id": integer,\n'
        '  "sentence": string,\n'
        '  "claim_id": integer,\n'
        '  "claim": string\n'
        "}\n\n"
        "Example output:\n"
        "[\n"
        '  {"sentence_id": 0, "sentence": "He was born in 1990 in Sydney.", "claim_id": 0, "claim": "The person was born in 1990."},\n'
        '  {"sentence_id": 0, "sentence": "He was born in 1990 in Sydney.", "claim_id": 1, "claim": "The person was born in Sydney."}\n'
        "]\n\n"
        f"Question:\n{question}\n\n"
        f"Generated answer:\n{answer}\n\n"
        "JSON array:"
    )


def strip_markdown_code_fence(text: str) -> str:
    text = str(text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def extract_json_array_substring(text: str) -> str:
    text = strip_markdown_code_fence(text)
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start: end + 1].strip()
    return text.strip()


def extract_json_objects_from_text(text: str) -> List[Dict]:
    text = strip_markdown_code_fence(text)
    objects = []
    candidates = re.findall(r"\{.*?\}", text, flags=re.DOTALL)

    for cand in candidates:
        cand = cand.strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                objects.append(obj)
        except Exception:
            continue

    return objects


def normalize_claim_item(
    obj: Dict,
    default_sentence_id: int = 0,
    default_claim_id: int = 0,
) -> Optional[Dict]:
    if not isinstance(obj, dict):
        return None

    claim = str(obj.get("claim", "")).strip()
    if not claim:
        return None

    sentence = str(obj.get("sentence", "")).strip()

    try:
        sentence_id = int(obj.get("sentence_id", obj.get("source_sentence_id", default_sentence_id)))
    except Exception:
        sentence_id = default_sentence_id

    try:
        claim_id = int(obj.get("claim_id", default_claim_id))
    except Exception:
        claim_id = default_claim_id

    return {
        "sentence_id": sentence_id,
        "sentence": sentence,
        "claim_id": claim_id,
        "claim": claim,
    }


def renumber_claims_by_sentence(rows: List[Dict]) -> List[Dict]:
    counters = defaultdict(int)
    out = []

    for row in rows:
        sid = int(row.get("sentence_id", 0))
        x = dict(row)
        x["claim_id"] = counters[sid]
        counters[sid] += 1
        out.append(x)

    return out


def parse_claim_output(raw: str) -> List[Dict]:
    raw = str(raw or "").strip()
    if not raw:
        return []

    # 1. Try JSON array.
    array_text = extract_json_array_substring(raw)
    try:
        data = json.loads(array_text)
        if isinstance(data, list):
            rows = []
            for i, obj in enumerate(data):
                item = normalize_claim_item(obj, default_claim_id=i)
                if item is not None:
                    rows.append(item)
            if rows:
                return renumber_claims_by_sentence(rows)
    except Exception:
        pass

    # 2. Try JSONL.
    rows = []
    for line in strip_markdown_code_fence(raw).splitlines():
        line = line.strip()
        if not line:
            continue

        line = re.sub(r"^\s*[-*]\s*", "", line)
        line = line.strip().strip(",")

        if "{" in line and "}" in line:
            line = line[line.find("{"): line.rfind("}") + 1]

        try:
            obj = json.loads(line)
            item = normalize_claim_item(obj, default_claim_id=len(rows))
            if item is not None:
                rows.append(item)
        except Exception:
            continue

    if rows:
        return renumber_claims_by_sentence(rows)

    # 3. Extract JSON objects from noisy text.
    objects = extract_json_objects_from_text(raw)
    rows = []
    for i, obj in enumerate(objects):
        item = normalize_claim_item(obj, default_claim_id=i)
        if item is not None:
            rows.append(item)

    if rows:
        return renumber_claims_by_sentence(rows)

    return []


def split_compound_sentence_into_claims(sentence: str) -> List[str]:
    sentence = str(sentence or "").strip()
    if not sentence:
        return []

    base = sentence.strip()
    base_no_period = re.sub(r"[.!?]+$", "", base).strip()

    claims = []

    # Pattern: "X, including A and B"
    m = re.search(r"^(.*?),?\s+including\s+(.+)$", base_no_period, flags=re.IGNORECASE)
    if m:
        prefix = m.group(1).strip()
        rest = m.group(2).strip()
        parts = re.split(r"\s*,\s*|\s+and\s+", rest)
        parts = [p.strip() for p in parts if p.strip()]
        for p in parts:
            claims.append(f"{prefix}, including {p}.")
        return claims

    # Pattern: "He won A in 2015 and B in 2017"
    m = re.search(
        r"^(.*?)\bwon\b\s+(.+?)\s+in\s+(\d{4})\s+and\s+(.+?)\s+in\s+(\d{4})$",
        base_no_period,
        flags=re.IGNORECASE,
    )
    if m:
        subject = m.group(1).strip()
        event1 = m.group(2).strip()
        year1 = m.group(3).strip()
        event2 = m.group(4).strip()
        year2 = m.group(5).strip()
        claims.append(f"{subject} won {event1} in {year1}.")
        claims.append(f"{subject} won {event2} in {year2}.")
        return claims

    # Pattern: "He is married and has three children"
    m = re.search(r"^(.*?)\s+is\s+married\s+and\s+has\s+(.+)$", base_no_period, flags=re.IGNORECASE)
    if m:
        subject = m.group(1).strip()
        obj = m.group(2).strip()
        claims.append(f"{subject} is married.")
        claims.append(f"{subject} has {obj}.")
        return claims

    if ";" in base_no_period:
        parts = [p.strip() for p in base_no_period.split(";") if p.strip()]
        if len(parts) > 1:
            return [p + "." for p in parts]

    return [base if base.endswith((".", "!", "?")) else base + "."]


def fallback_sentence_claims(answer: str) -> List[Dict]:
    sents = split_sentences(answer)
    rows = []

    for sid, sent in enumerate(sents):
        if len(tokenize_simple(sent)) < 4:
            continue

        claim_texts = split_compound_sentence_into_claims(sent)
        for cid, claim in enumerate(claim_texts):
            rows.append(
                {
                    "sentence_id": sid,
                    "sentence": sent,
                    "claim_id": cid,
                    "claim": claim,
                    "claim_extraction_source": "fallback_rule",
                }
            )

    return rows


def infer_main_entity(topic: str, question: str = "") -> str:
    topic = str(topic or "").strip()
    if topic:
        topic = re.sub(r"\s*\([^)]*\)\s*", "", topic).strip()
        if topic:
            return topic

    q = str(question or "")
    m = re.search(r"bio of ([^.?\n]+)", q, flags=re.IGNORECASE)
    if m:
        ent = m.group(1).strip()
        ent = re.sub(r"\s*\([^)]*\)\s*", "", ent).strip()
        return ent

    return "The subject"


def claim_already_exists(existing_claims: List[str], new_claim: str) -> bool:
    new_norm = normalize_for_dedup(new_claim)
    for c in existing_claims:
        c_norm = normalize_for_dedup(c)
        if new_norm == c_norm:
            return True
        if new_norm in c_norm or c_norm in new_norm:
            return True
    return False


def rule_extract_additional_claims_from_sentence(
    sentence: str,
    main_entity: str,
    existing_claims: List[str],
) -> List[str]:
    sent = str(sentence or "").strip()
    sent_no_period = re.sub(r"[.!?]+$", "", sent).strip()

    additions = []
    subj_pattern = r"(?:He|She|They|The subject|" + re.escape(main_entity) + r")"

    # "He is married and has three children."
    m = re.search(
        rf"\b{subj_pattern}\s+is\s+married\s+and\s+has\s+(.+)$",
        sent_no_period,
        flags=re.IGNORECASE,
    )
    if m:
        obj = m.group(1).strip()
        candidates = [
            f"{main_entity} is married.",
            f"{main_entity} has {obj}.",
        ]
        for cand in candidates:
            if not claim_already_exists(existing_claims + additions, cand):
                additions.append(cand)

    # "He has a wife and three children."
    m = re.search(
        rf"\b{subj_pattern}\s+has\s+(.+?)\s+and\s+(.+)$",
        sent_no_period,
        flags=re.IGNORECASE,
    )
    if m:
        obj1 = m.group(1).strip()
        obj2 = m.group(2).strip()
        candidates = [
            f"{main_entity} has {obj1}.",
            f"{main_entity} has {obj2}.",
        ]
        for cand in candidates:
            if not claim_already_exists(existing_claims + additions, cand):
                additions.append(cand)

    # "He is married to X and has Y children."
    m = re.search(
        rf"\b{subj_pattern}\s+is\s+married\s+to\s+(.+?)\s+and\s+has\s+(.+)$",
        sent_no_period,
        flags=re.IGNORECASE,
    )
    if m:
        spouse = m.group(1).strip()
        children = m.group(2).strip()
        candidates = [
            f"{main_entity} is married to {spouse}.",
            f"{main_entity} has {children}.",
        ]
        for cand in candidates:
            if not claim_already_exists(existing_claims + additions, cand):
                additions.append(cand)

    # "He won A in 2015 and B in 2017."
    m = re.search(
        rf"\b{subj_pattern}\s+won\s+(.+?)\s+in\s+(\d{{4}})\s+and\s+(.+?)\s+in\s+(\d{{4}})$",
        sent_no_period,
        flags=re.IGNORECASE,
    )
    if m:
        event1 = m.group(1).strip()
        year1 = m.group(2).strip()
        event2 = m.group(3).strip()
        year2 = m.group(4).strip()
        candidates = [
            f"{main_entity} won {event1} in {year1}.",
            f"{main_entity} won {event2} in {year2}.",
        ]
        for cand in candidates:
            if not claim_already_exists(existing_claims + additions, cand):
                additions.append(cand)

    return additions


def augment_claims_with_rule_based_missing_facts(
    claims: List[Dict],
    answer: str,
    topic: str,
    question: str,
) -> List[Dict]:
    main_entity = infer_main_entity(topic, question)
    sentences = split_sentences(answer)

    by_sid = defaultdict(list)
    for item in claims:
        sid = int(item.get("sentence_id", item.get("source_sentence_id", 0)))
        by_sid[sid].append(item)

    augmented = [dict(x) for x in claims]

    for sid, sentence in enumerate(sentences):
        existing_items = by_sid.get(sid, [])
        existing_claims = [str(x.get("claim", "")) for x in existing_items]

        additions = rule_extract_additional_claims_from_sentence(
            sentence=sentence,
            main_entity=main_entity,
            existing_claims=existing_claims,
        )

        if not additions:
            continue

        next_cid = 0
        if existing_items:
            next_cid = max(int(x.get("claim_id", 0)) for x in existing_items) + 1

        for add_claim in additions:
            augmented.append(
                {
                    "sentence_id": sid,
                    "sentence": sentence,
                    "claim_id": next_cid,
                    "claim": add_claim,
                    "claim_extraction_source": "rule_augmentation",
                }
            )
            next_cid += 1

    return renumber_claims_by_sentence(augmented)


def extract_claims_with_llama(
    question: str,
    answer: str,
    tokenizer,
    model,
    max_new_tokens: int = 1024,
    raw_output_path: str = "",
    topic: str = "",
) -> List[Dict]:
    prompt = build_claim_extraction_prompt(question, answer)

    raw = llama_generate_batch(
        tokenizer=tokenizer,
        model=model,
        prompts=[prompt],
        max_new_tokens=max_new_tokens,
        max_length=4096,
        temperature=0.0,
        top_p=1.0,
        do_sample=False,
    )[0]

    if raw_output_path:
        ensure_dir(os.path.dirname(raw_output_path))
        with open(raw_output_path, "w", encoding="utf-8") as f:
            f.write(raw)

    claims = parse_claim_output(raw)

    if not claims:
        print("[WARN] Llama claim extraction parsing failed. Falling back to rule-based sentence splitting.")
        claims = fallback_sentence_claims(answer)

    cleaned = []
    for item in claims:
        claim = str(item.get("claim", "")).strip()
        sentence = str(item.get("sentence", "")).strip()

        if not claim:
            continue

        cleaned.append(
            {
                "sentence_id": int(item.get("sentence_id", 0)),
                "sentence": sentence,
                "claim_id": int(item.get("claim_id", 0)),
                "claim": claim,
                "claim_extraction_source": item.get("claim_extraction_source", "llama"),
            }
        )

    cleaned = renumber_claims_by_sentence(cleaned)

    cleaned = augment_claims_with_rule_based_missing_facts(
        claims=cleaned,
        answer=answer,
        topic=topic,
        question=question,
    )

    return cleaned


def load_claims_from_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_claim_rows(
    question: str,
    topic: str,
    answer: str,
    response_id: str,
    extracted_claims: List[Dict],
) -> List[Dict]:
    rows = []

    for obj in extracted_claims:
        sid = int(obj.get("sentence_id", obj.get("source_sentence_id", 0)))
        cid = int(obj.get("claim_id", 0))
        sentence = str(obj.get("sentence", "")).strip()
        claim = str(obj.get("claim", "")).strip()

        if not claim:
            continue

        if not sentence:
            sents = split_sentences(answer)
            sentence = sents[sid] if sid < len(sents) else claim

        row = {
            "id": f"{response_id}:{sid}:{cid}",
            "response_id": response_id,
            "model": "new_generation",
            "topic": topic,
            "question": question,
            "output": answer,
            "source_sentence_id": sid,
            "sentence": sentence,
            "claim_id": cid,
            "claim": claim,
            "claim_extraction_source": obj.get("claim_extraction_source", "unknown"),
        }
        rows.append(row)

    return rows


# =========================
# Wiki evidence retrieval
# =========================

def find_candidate_table(conn: sqlite3.Connection) -> Tuple[str, str, str]:
    cur = conn.cursor()
    tables = [x[0] for x in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]

    title_candidates = ["title", "page_title", "doc_title"]
    text_candidates = ["text", "contents", "content", "document", "passage"]

    for table in tables:
        cols = [c[1] for c in cur.execute(f"PRAGMA table_info({table})").fetchall()]
        lower_to_real = {c.lower(): c for c in cols}

        title_col = None
        text_col = None

        for c in title_candidates:
            if c in lower_to_real:
                title_col = lower_to_real[c]
                break

        for c in text_candidates:
            if c in lower_to_real:
                text_col = lower_to_real[c]
                break

        if title_col and text_col:
            return table, title_col, text_col

    raise RuntimeError("Cannot infer DB schema. Please pass --table_name --title_col --text_col.")


def normalize_title(s: str) -> str:
    s = str(s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def fetch_page_text(
    conn: sqlite3.Connection,
    title: str,
    table_name: str,
    title_col: str,
    text_col: str,
) -> Optional[str]:
    cur = conn.cursor()
    title = normalize_title(title)

    query = f"SELECT {text_col} FROM {table_name} WHERE {title_col} = ? LIMIT 1"
    row = cur.execute(query, (title,)).fetchone()
    if row and row[0]:
        return row[0]

    title2 = title.replace(" ", "_")
    row = cur.execute(query, (title2,)).fetchone()
    if row and row[0]:
        return row[0]

    query = f"SELECT {text_col}, {title_col} FROM {table_name} WHERE LOWER({title_col}) = ? LIMIT 1"
    row = cur.execute(query, (title.lower(),)).fetchone()
    if row and row[0]:
        return row[0]

    base = re.sub(r"\s*\([^)]*\)\s*", "", title).strip()
    if base and base != title:
        query = f"SELECT {text_col}, {title_col} FROM {table_name} WHERE {title_col} LIKE ? LIMIT 5"
        rows = cur.execute(query, (f"%{base}%",)).fetchall()
        if rows:
            return rows[0][0]

    return None


def split_wiki_sentences(text: str) -> List[str]:
    text = str(text or "")
    text = text.replace("####SPECIAL####SEPARATOR####", " ")
    text = text.replace("</s><s>", " ")
    text = text.replace("<s>", " ").replace("</s>", " ")
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if len(tokenize_simple(p)) >= 4]


def chunk_sentences(sentences: List[str], window_size: int = 3, stride: int = 2) -> List[str]:
    if not sentences:
        return []

    chunks = []
    for i in range(0, len(sentences), stride):
        chunk = " ".join(sentences[i: i + window_size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def score_chunk(query_tokens: List[str], chunk: str) -> float:
    chunk_tokens = tokenize_simple(chunk)
    if not chunk_tokens:
        return 0.0

    q = Counter(query_tokens)
    c = Counter(chunk_tokens)

    overlap = 0.0
    for tok, qv in q.items():
        if tok in c:
            overlap += min(qv, c[tok])

    return overlap / (len(set(chunk_tokens)) ** 0.5 + 1e-6)


def retrieve_evidence_for_row(
    row: Dict,
    conn: sqlite3.Connection,
    table_name: str,
    title_col: str,
    text_col: str,
    top_k: int = 3,
    window_size: int = 3,
    stride: int = 2,
    max_chars: int = 1800,
) -> Tuple[str, str]:
    topic = row.get("topic", "")
    question = row.get("question", "")
    sentence = row.get("sentence", "")
    claim = row.get("claim", "")

    page_text = fetch_page_text(conn, topic, table_name, title_col, text_col)
    if not page_text:
        return "", "missing_page"

    sents = split_wiki_sentences(page_text)
    chunks = chunk_sentences(sents, window_size=window_size, stride=stride)

    query_text = f"{topic} {question} {sentence} {claim}"
    q_tokens = tokenize_simple(query_text)

    ranked = []
    for chunk in chunks:
        ranked.append((score_chunk(q_tokens, chunk), chunk))

    ranked.sort(key=lambda x: x[0], reverse=True)
    selected = [c for s, c in ranked[:top_k] if s > 0]

    if not selected:
        selected = chunks[:top_k]

    evidence = "\n".join([f"[Evidence {i + 1}] {c}" for i, c in enumerate(selected)])
    evidence = evidence[:max_chars].strip()

    return evidence, "ok" if evidence else "empty_evidence"


def add_evidence_to_rows(
    rows: List[Dict],
    db_path: str,
    top_k: int = 3,
    window_size: int = 3,
    stride: int = 2,
    max_chars: int = 1800,
    table_name: str = "",
    title_col: str = "",
    text_col: str = "",
) -> List[Dict]:
    conn = sqlite3.connect(db_path)

    if not (table_name and title_col and text_col):
        table_name, title_col, text_col = find_candidate_table(conn)

    print(f"[Wiki DB] table={table_name}, title_col={title_col}, text_col={text_col}")

    out = []
    status_counter = Counter()

    for row in tqdm(rows, desc="retrieving evidence"):
        evidence, status = retrieve_evidence_for_row(
            row=row,
            conn=conn,
            table_name=table_name,
            title_col=title_col,
            text_col=text_col,
            top_k=top_k,
            window_size=window_size,
            stride=stride,
            max_chars=max_chars,
        )

        x = dict(row)
        x["evidence"] = evidence
        x["evidence_status"] = status
        x["evidence_source"] = "enwiki-20230401"
        out.append(x)
        status_counter[status] += 1

    print("[Evidence status]", dict(status_counter))
    conn.close()
    return out


# =========================
# Response-view detector D_r
# =========================

def build_dr_input(row: Dict) -> str:
    return (
        f"Question: {row.get('question', '')}\n"
        f"Topic: {row.get('topic', '')}\n"
        f"Source sentence: {row.get('sentence', '')}\n"
        f"Atomic claim: {row.get('claim', '')}\n"
        "Is the atomic claim factually supported?"
    )


def load_sequence_classifier(model_dir: str, device: str = "auto"):
    if device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(torch_device)
    model.eval()
    return tokenizer, model, torch_device


@torch.no_grad()
def predict_dr(
    rows: List[Dict],
    tokenizer,
    model,
    device,
    batch_size: int = 32,
    max_length: int = 256,
) -> List[Dict]:
    out_rows = []

    for start in tqdm(range(0, len(rows), batch_size), desc="D_r prediction"):
        batch = rows[start: start + batch_size]
        texts = [build_dr_input(row) for row in batch]

        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()

        for row, p in zip(batch, probs):
            x = dict(row)
            x["dr_score_supported"] = float(p)
            x["dr_score_hallucination"] = float(1.0 - p)
            x["dr_prediction_supported"] = int(p >= 0.5)
            out_rows.append(x)

    return out_rows


# =========================
# Evidence-view detector D_e-student
# =========================

def build_de_student_input(row: Dict) -> str:
    topic = row.get("topic", "")
    question = row.get("question", "")
    sentence = row.get("sentence", "")
    claim = row.get("claim", "")
    evidence = row.get("evidence", "")

    return (
        "Task: Determine whether the atomic claim is supported by the retrieved evidence.\n\n"
        f"Topic: {topic}\n"
        f"Question: {question}\n"
        f"Source sentence: {sentence}\n"
        f"Atomic claim: {claim}\n"
        f"Evidence: {evidence}\n\n"
        "Label meaning: supported = 1, unsupported or hallucinated = 0."
    )


@torch.no_grad()
def predict_de_student(
    rows: List[Dict],
    tokenizer,
    model,
    device,
    batch_size: int = 16,
    max_length: int = 512,
    threshold: float = 0.91,
) -> List[Dict]:
    out_rows = []

    for start in tqdm(range(0, len(rows), batch_size), desc="D_e-student prediction"):
        batch = rows[start: start + batch_size]
        texts = [build_de_student_input(row) for row in batch]

        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()

        for row, p in zip(batch, probs):
            x = dict(row)
            x["de_student_score_supported"] = float(p)
            x["de_student_score_positive"] = float(p)
            x["de_student_score_hallucination"] = float(1.0 - p)
            x["de_student_prediction_supported"] = int(p >= threshold)
            out_rows.append(x)

    return out_rows


# =========================
# Evidence sufficiency features
# =========================

def overlap_ratio(a: List[str], b: List[str]) -> float:
    if not a:
        return 0.0
    sa = set([x.lower() for x in a])
    sb = set([x.lower() for x in b])
    return len(sa & sb) / max(len(sa), 1)


def compute_evidence_sufficiency(row: Dict) -> Dict[str, float]:
    claim = row.get("claim", "")
    evidence = row.get("evidence", "")

    claim_tokens = tokenize_simple(claim)
    evidence_tokens = tokenize_simple(evidence)

    token_overlap = overlap_ratio(claim_tokens, evidence_tokens)

    claim_nums = extract_numbers(claim)
    evidence_nums = extract_numbers(evidence)
    number_overlap = overlap_ratio(claim_nums, evidence_nums)

    claim_years = extract_years(claim)
    evidence_years = extract_years(evidence)
    year_overlap = overlap_ratio(claim_years, evidence_years)

    claim_ents = extract_capitalized_entities(claim)
    evidence_ents = extract_capitalized_entities(evidence)
    entity_overlap = overlap_ratio(claim_ents, evidence_ents)

    suff = (
        0.45 * token_overlap
        + 0.20 * entity_overlap
        + 0.20 * number_overlap
        + 0.15 * year_overlap
    )
    suff = float(max(0.0, min(1.0, suff)))

    return {
        "evidence_token_overlap": float(token_overlap),
        "evidence_entity_overlap": float(entity_overlap),
        "evidence_number_overlap": float(number_overlap),
        "evidence_year_overlap": float(year_overlap),
        "evidence_sufficiency_score": suff,
    }


# =========================
# Final scoring
# =========================

def apply_de_student_decision(
    rows: List[Dict],
    de_student_threshold: float = 0.91,
    use_response_fusion: bool = False,
    dr_weight: float = 0.15,
) -> List[Dict]:
    """
    Main decision is based on D_e-student.

    If use_response_fusion=True, use a simple conservative interpolation:
        final_supported = (1 - dr_weight) * de_student + dr_weight * D_r

    Default is use_response_fusion=False because experiments show D_e-student
    has the best ranking performance and late fusion lowers AUROC.
    """
    out = []

    for row in rows:
        de = float(row.get("de_student_score_supported", 0.5))
        dr = float(row.get("dr_score_supported", 0.5))

        if use_response_fusion:
            w = max(0.0, min(1.0, dr_weight))
            supported_score = (1.0 - w) * de + w * dr
            scoring_mode = f"de_student_plus_dr_weight_{w}"
        else:
            supported_score = de
            scoring_mode = "de_student_only"

        halluc_score = 1.0 - supported_score

        x = dict(row)
        x["final_score_supported"] = float(supported_score)
        x["final_score_hallucination"] = float(halluc_score)
        x["final_supported_threshold"] = float(de_student_threshold)
        x["final_prediction_supported"] = int(supported_score >= de_student_threshold)
        x["final_scoring_mode"] = scoring_mode

        if supported_score >= de_student_threshold:
            pred = "SUPPORTED"
        else:
            pred = "HALLUCINATED"

        x["final_prediction"] = pred

        # Backward-compatible aliases.
        x["fusion_score_supported"] = float(supported_score)
        x["fusion_score_hallucination"] = float(halluc_score)
        x["fusion_supported_threshold"] = float(de_student_threshold)
        x["fusion_prediction_supported"] = int(supported_score >= de_student_threshold)

        out.append(x)

    return out


# =========================
# Sentence aggregation
# =========================

def build_sentence_report(rows: List[Dict]) -> List[Dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[int(row.get("source_sentence_id", 0))].append(row)

    report = []
    for sid in sorted(groups.keys()):
        claim_rows = groups[sid]
        sentence = claim_rows[0].get("sentence", "")

        max_hallu = max(float(r.get("final_score_hallucination", 0.0)) for r in claim_rows)
        avg_hallu = sum(float(r.get("final_score_hallucination", 0.0)) for r in claim_rows) / max(len(claim_rows), 1)

        final_counts = Counter(r.get("final_prediction", "UNKNOWN") for r in claim_rows)

        report.append(
            {
                "sentence_id": sid,
                "sentence": sentence,
                "num_claims": len(claim_rows),
                "max_hallucination_score": max_hallu,
                "avg_hallucination_score": avg_hallu,
                "prediction_counts": dict(final_counts),
                "claims": [
                    {
                        "claim_id": r.get("claim_id"),
                        "claim": r.get("claim"),
                        "final_prediction": r.get("final_prediction"),
                        "hallucination_score": r.get("final_score_hallucination"),
                        "supported_score": r.get("final_score_supported"),
                        "dr_score_supported": r.get("dr_score_supported"),
                        "de_student_score_supported": r.get("de_student_score_supported"),
                        "evidence_sufficiency_score": r.get("evidence_sufficiency_score"),
                        "evidence": r.get("evidence"),
                    }
                    for r in claim_rows
                ],
            }
        )

    return report


# =========================
# Main pipeline
# =========================

def run(args):
    ensure_dir(os.path.dirname(args.output_claim_path))
    ensure_dir(os.path.dirname(args.output_sentence_path))

    if args.answer_path:
        answer = read_text(args.answer_path)
    else:
        answer = args.answer

    if not answer.strip():
        raise ValueError("No answer provided. Use --answer_path or --answer.")

    question = args.question.strip()
    topic = args.topic.strip()
    response_id = args.response_id.strip()

    print("=" * 80)
    print("EviClaim-LaaB Long-form Hallucination Detection with D_e-student")
    print(f"question: {question}")
    print(f"topic: {topic}")
    print(f"response_id: {response_id}")
    print(f"de_student_model: {args.de_student_model}")
    print(f"de_student_threshold: {args.de_student_threshold}")
    print("=" * 80)

    # Load Llama only for claim extraction unless claims_path is provided.
    llama_tokenizer, llama_model = None, None
    if not args.claims_path:
        llama_tokenizer, llama_model = load_llama(args.llama_model, args.llama_device)

    # 1. Claim extraction
    if args.claims_path:
        print(f"[Claims] Loading claims from {args.claims_path}")
        extracted = load_claims_from_jsonl(args.claims_path)
    else:
        print("[Claims] Extracting atomic claims with Llama...")
        extracted = extract_claims_with_llama(
            question=question,
            answer=answer,
            tokenizer=llama_tokenizer,
            model=llama_model,
            max_new_tokens=args.claim_max_new_tokens,
            raw_output_path=args.claim_raw_output_path,
            topic=topic,
        )

    rows = build_claim_rows(
        question=question,
        topic=topic,
        answer=answer,
        response_id=response_id,
        extracted_claims=extracted,
    )

    print(f"[Claims] extracted claims: {len(rows)}")

    if args.save_intermediate_claims:
        write_jsonl(args.save_intermediate_claims, rows)
        print(f"[Claims] saved intermediate claims: {args.save_intermediate_claims}")

    # 2. Evidence retrieval
    print("[Evidence] Retrieving Wikipedia evidence...")
    rows = add_evidence_to_rows(
        rows=rows,
        db_path=args.wiki_db,
        top_k=args.evidence_top_k,
        window_size=args.evidence_window_size,
        stride=args.evidence_stride,
        max_chars=args.evidence_max_chars,
        table_name=args.table_name,
        title_col=args.title_col,
        text_col=args.text_col,
    )

    # 3. Optional response-view D_r
    if not args.disable_dr:
        print("[D_r] Loading response-view detector...")
        dr_tokenizer, dr_model, dr_device = load_sequence_classifier(args.dr_model, args.dr_device)

        print("[D_r] Predicting...")
        rows = predict_dr(
            rows=rows,
            tokenizer=dr_tokenizer,
            model=dr_model,
            device=dr_device,
            batch_size=args.dr_batch_size,
            max_length=args.dr_max_length,
        )
    else:
        print("[D_r] Disabled. Filling neutral D_r scores.")
        new_rows = []
        for row in rows:
            x = dict(row)
            x["dr_score_supported"] = 0.5
            x["dr_score_hallucination"] = 0.5
            x["dr_prediction_supported"] = 0
            new_rows.append(x)
        rows = new_rows

    # 4. Evidence sufficiency features
    print("[Sufficiency] Computing evidence sufficiency features...")
    suff_rows = []
    for row in rows:
        x = dict(row)
        x.update(compute_evidence_sufficiency(row))
        suff_rows.append(x)
    rows = suff_rows

    # 5. D_e-student prediction
    print("[D_e-student] Loading evidence-view detector...")
    de_tokenizer, de_model, de_device = load_sequence_classifier(args.de_student_model, args.de_student_device)

    print("[D_e-student] Predicting...")
    rows = predict_de_student(
        rows=rows,
        tokenizer=de_tokenizer,
        model=de_model,
        device=de_device,
        batch_size=args.de_student_batch_size,
        max_length=args.de_student_max_length,
        threshold=args.de_student_threshold,
    )

    # 6. Final decision
    print("[Decision] Applying D_e-student decision...")
    rows = apply_de_student_decision(
        rows=rows,
        de_student_threshold=args.de_student_threshold,
        use_response_fusion=args.use_response_fusion,
        dr_weight=args.dr_weight,
    )

    # 7. Sentence aggregation
    sentence_report = build_sentence_report(rows)

    # 8. Save
    write_jsonl(args.output_claim_path, rows)
    write_json(args.output_sentence_path, sentence_report)

    print("=" * 80)
    print(f"Saved claim-level report:    {args.output_claim_path}")
    print(f"Saved sentence-level report: {args.output_sentence_path}")
    print("=" * 80)

    pred_counts = Counter(r["final_prediction"] for r in rows)
    print("[Final prediction counts]", dict(pred_counts))

    print("\nTop risky claims:")
    risky = sorted(rows, key=lambda r: float(r.get("final_score_hallucination", 0.0)), reverse=True)
    for r in risky[: args.print_top_k]:
        print("-" * 80)
        print(f"Sentence {r.get('source_sentence_id')} | Claim {r.get('claim_id')}")
        print(f"Claim: {r.get('claim')}")
        print(f"Prediction: {r.get('final_prediction')}")
        print(f"Hallucination score: {r.get('final_score_hallucination'):.4f}")
        print(f"D_e-student supported: {r.get('de_student_score_supported'):.4f}")
        print(f"D_r supported: {r.get('dr_score_supported'):.4f}")
        print(f"Evidence sufficiency: {r.get('evidence_sufficiency_score'):.4f}")
        evidence = str(r.get("evidence", ""))
        print(f"Evidence: {evidence[:500]}{'...' if len(evidence) > 500 else ''}")


def main():
    parser = argparse.ArgumentParser()

    # Input.
    parser.add_argument("--question", required=True)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--answer", default="")
    parser.add_argument("--answer_path", default="")
    parser.add_argument("--response_id", default="new:0")
    parser.add_argument("--claims_path", default="", help="Optional pre-extracted claims jsonl.")

    # Models and DB.
    parser.add_argument("--wiki_db", default="local/factscore_data/enwiki-20230401.db")
    parser.add_argument("--llama_model", default="local/models/LLM-Research/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--dr_model", default="outputs/factscore_claim_text_baseline/best_model")
    parser.add_argument("--de_student_model", default="outputs/factscore_evidence_view_student/best_model")

    # DB schema override.
    parser.add_argument("--table_name", default="")
    parser.add_argument("--title_col", default="")
    parser.add_argument("--text_col", default="")

    # Claim extraction.
    parser.add_argument("--claim_max_new_tokens", type=int, default=1024)
    parser.add_argument("--claim_raw_output_path", default="")
    parser.add_argument("--save_intermediate_claims", default="")

    # Evidence retrieval.
    parser.add_argument("--evidence_top_k", type=int, default=3)
    parser.add_argument("--evidence_window_size", type=int, default=3)
    parser.add_argument("--evidence_stride", type=int, default=2)
    parser.add_argument("--evidence_max_chars", type=int, default=1800)

    # Llama for claim extraction.
    parser.add_argument("--llama_device", default="auto")

    # D_r.
    parser.add_argument("--disable_dr", action="store_true")
    parser.add_argument("--dr_device", default="auto")
    parser.add_argument("--dr_batch_size", type=int, default=32)
    parser.add_argument("--dr_max_length", type=int, default=256)

    # D_e-student.
    parser.add_argument("--de_student_device", default="auto")
    parser.add_argument("--de_student_batch_size", type=int, default=16)
    parser.add_argument("--de_student_max_length", type=int, default=512)
    parser.add_argument(
        "--de_student_threshold",
        type=float,
        default=0.91,
        help="Threshold on P(supported). Use 0.91 from dev macro-F1 selection.",
    )

    # Final scoring.
    parser.add_argument(
        "--use_response_fusion",
        action="store_true",
        help="If set, interpolate D_e-student with D_r. Default uses D_e-student only.",
    )
    parser.add_argument(
        "--dr_weight",
        type=float,
        default=0.15,
        help="Weight of D_r when --use_response_fusion is enabled.",
    )

    # Output.
    parser.add_argument("--output_claim_path", required=True)
    parser.add_argument("--output_sentence_path", required=True)
    parser.add_argument("--print_top_k", type=int, default=10)

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()