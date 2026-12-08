import argparse
import json
import os
import re
from pathlib import Path
import sqlite3
from collections import Counter
from typing import Dict, List, Optional, Tuple


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_title(s: str) -> str:
    s = str(s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_for_match(s: str) -> str:
    s = normalize_title(s).lower()
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def tokenize(s: str) -> List[str]:
    s = str(s or "").lower()
    return re.findall(r"[a-z0-9]+", s)


def split_sentences(text: str) -> List[str]:
    text = str(text or "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    # Lightweight sentence splitter.
    parts = re.split(r"(?<=[.!?])\s+", text)
    parts = [p.strip() for p in parts if len(p.strip()) > 0]

    # Avoid extremely short fragments.
    return [p for p in parts if len(tokenize(p)) >= 4]


def chunk_sentences(sentences: List[str], window_size: int = 3, stride: int = 2) -> List[str]:
    if not sentences:
        return []

    chunks = []
    for i in range(0, len(sentences), stride):
        chunk = " ".join(sentences[i : i + window_size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def inspect_db(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    tables = cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    print("Tables:")
    for (t,) in tables:
        print(" ", t)
        cols = cur.execute(f"PRAGMA table_info({t})").fetchall()
        print("   Columns:", [c[1] for c in cols])


def find_candidate_table(conn: sqlite3.Connection) -> Tuple[str, str, str]:
    """
    Try to infer the table / title column / text column from the FActScore Wikipedia DB.
    Common expected schema: table with title and text columns.
    """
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

    raise RuntimeError(
        "Cannot infer DB schema. Run with --inspect_db to see tables/columns, "
        "then pass --table_name --title_col --text_col manually."
    )


def fetch_page_text(
    conn: sqlite3.Connection,
    title: str,
    table_name: str,
    title_col: str,
    text_col: str,
) -> Optional[str]:
    cur = conn.cursor()
    title = normalize_title(title)

    # Exact title match.
    query = f"SELECT {text_col} FROM {table_name} WHERE {title_col} = ? LIMIT 1"
    row = cur.execute(query, (title,)).fetchone()
    if row and row[0]:
        return row[0]

    # Underscore variant.
    title2 = title.replace(" ", "_")
    row = cur.execute(query, (title2,)).fetchone()
    if row and row[0]:
        return row[0]

    # Case-insensitive exact-ish fallback.
    query = f"SELECT {text_col}, {title_col} FROM {table_name} WHERE LOWER({title_col}) = ? LIMIT 1"
    row = cur.execute(query, (title.lower(),)).fetchone()
    if row and row[0]:
        return row[0]

    # LIKE fallback. This is slower but useful for parenthesized topics.
    base = re.sub(r"\s*\([^)]*\)\s*", "", title).strip()
    if base and base != title:
        query = f"SELECT {text_col}, {title_col} FROM {table_name} WHERE {title_col} LIKE ? LIMIT 5"
        rows = cur.execute(query, (f"%{base}%",)).fetchall()
        if rows:
            return rows[0][0]

    return None


def score_chunk(query_tokens: List[str], chunk: str) -> float:
    chunk_tokens = tokenize(chunk)
    if not chunk_tokens:
        return 0.0

    q = Counter(query_tokens)
    c = Counter(chunk_tokens)

    overlap = 0.0
    for tok, qv in q.items():
        if tok in c:
            overlap += min(qv, c[tok])

    # Slight length normalization.
    return overlap / (len(set(chunk_tokens)) ** 0.5 + 1e-6)


def build_evidence_for_row(
    row: Dict,
    conn: sqlite3.Connection,
    table_name: str,
    title_col: str,
    text_col: str,
    top_k: int,
    window_size: int,
    stride: int,
    max_chars: int,
) -> Tuple[str, str]:
    topic = row.get("topic") or row.get("title") or row.get("entity") or ""
    claim = row.get("claim") or ""
    sentence = row.get("sentence") or ""
    question = row.get("question") or ""

    page_text = fetch_page_text(conn, topic, table_name, title_col, text_col)
    if not page_text:
        return "", "missing_page"

    sentences = split_sentences(page_text)
    chunks = chunk_sentences(sentences, window_size=window_size, stride=stride)

    query_text = f"{topic} {question} {sentence} {claim}"
    query_tokens = tokenize(query_text)

    ranked = []
    for chunk in chunks:
        s = score_chunk(query_tokens, chunk)
        ranked.append((s, chunk))

    ranked.sort(key=lambda x: x[0], reverse=True)
    selected = [c for s, c in ranked[:top_k] if s > 0]

    if not selected:
        selected = chunks[:top_k]

    evidence = "\n".join([f"[Evidence {i+1}] {c}" for i, c in enumerate(selected)])
    evidence = evidence[:max_chars].strip()

    return evidence, "ok" if evidence else "empty_evidence"


def add_evidence(args) -> None:
    conn = sqlite3.connect(Path(args.db_path).resolve().as_uri() + "?mode=ro", uri=True)

    if args.inspect_db:
        inspect_db(conn)

    if args.table_name and args.title_col and args.text_col:
        table_name = args.table_name
        title_col = args.title_col
        text_col = args.text_col
    else:
        table_name, title_col, text_col = find_candidate_table(conn)

    print("=" * 80)
    print("Using DB schema:")
    print(f"db_path:    {args.db_path}")
    print(f"table:      {table_name}")
    print(f"title_col:  {title_col}")
    print(f"text_col:   {text_col}")
    print("=" * 80)

    rows = read_jsonl(args.input_path)
    out_rows = []

    status_counter = Counter()

    for idx, row in enumerate(rows):
        evidence, status = build_evidence_for_row(
            row=row,
            conn=conn,
            table_name=table_name,
            title_col=title_col,
            text_col=text_col,
            top_k=args.top_k,
            window_size=args.window_size,
            stride=args.stride,
            max_chars=args.max_chars,
        )

        new_row = dict(row)
        new_row[args.evidence_key] = evidence
        new_row["evidence_status"] = status
        new_row["evidence_source"] = "enwiki-20230401"
        out_rows.append(new_row)
        status_counter[status] += 1

        if (idx + 1) % 500 == 0:
            print(f"Processed {idx+1}/{len(rows)} | {dict(status_counter)}")

    write_jsonl(args.output_path, out_rows)

    print("=" * 80)
    print(f"Saved to: {args.output_path}")
    print(f"Rows: {len(out_rows)}")
    print(f"Status counts: {dict(status_counter)}")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--db_path", default="local/factscore_data/enwiki-20230401.db")
    parser.add_argument("--evidence_key", default="evidence")

    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--window_size", type=int, default=3)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max_chars", type=int, default=1800)

    # Optional manual DB schema.
    parser.add_argument("--table_name", default="")
    parser.add_argument("--title_col", default="")
    parser.add_argument("--text_col", default="")
    parser.add_argument("--inspect_db", action="store_true")

    args = parser.parse_args()
    add_evidence(args)


if __name__ == "__main__":
    main()