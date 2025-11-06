#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# index_documents.py
# Single-file module:
# 1) Read PDF/DOCX/TXT
# 2) Clean text
# 3) Split into chunks (fixed/sentence/paragraph)
# 4) Gemini embeddings (models/text-embedding-004)
# 5) Store in PostgreSQL (pgvector or float[] fallback)
#
# Env (.env):
#   GEMINI_API_KEY=...
#   POSTGRES_URL=postgresql://user:pass@host:5432/dbname

import os, sys, argparse, re, uuid
from typing import List, Iterable

def load_env(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k,v = line.split("=",1)
            os.environ.setdefault(k.strip(), v.strip())

load_env()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY","").strip()
POSTGRES_URL  = os.getenv("POSTGRES_URL","").strip()

def _require(name: str):
    try:
        return __import__(name)
    except ImportError:
        sys.stderr.write(f"[!] Missing dependency: {name}. Install from requirements.txt\n")
        raise

# -------- File readers --------
def read_pdf(path: str) -> str:
    pypdf = _require("pypdf")
    text = []
    with open(path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for page in reader.pages:
            content = page.extract_text() or ""
            text.append(content)
    return "\n".join(text)

def read_docx(path: str) -> str:
    docx = _require("docx")
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def read_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return read_pdf(path)
    elif ext == ".docx":
        return read_docx(path)
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

# -------- Cleaning --------
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTINEWLINE_RE = re.compile(r"\n{3,}")

def clean_text(s: str) -> str:
    s = s.replace("\u00a0", " ")
    s = MULTISPACE_RE.sub(" ", s)
    s = s.replace("\r", "")
    s = MULTINEWLINE_RE.sub("\n\n", s)
    return s.strip()

# -------- Chunking --------
def split_fixed(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    if chunk_size <= 0:
        chunk_size = 800
    if overlap < 0:
        overlap = 0
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        j = min(i + chunk_size, n)
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j == n:
            break
        i = max(0, j - overlap)
    return chunks

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…\u05C3])\s+(?=[^\s])")

def split_sentences(text: str, max_merge: int = 4, max_len: int = 1200) -> List[str]:
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    chunks = []
    buf = ""
    counter = 0
    for s in sentences:
        if len(buf) + 1 + len(s) <= max_len and counter < max_merge:
            buf = (buf + " " + s).strip()
            counter += 1
        else:
            if buf:
                chunks.append(buf)
            buf = s
            counter = 1
    if buf:
        chunks.append(buf)
    return chunks

def split_paragraphs(text: str, max_len: int = 1200) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    buf = ""
    for p in paras:
        if len(buf) + 2 + len(p) <= max_len:
            buf = (buf + "\n\n" + p).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks

def make_chunks(text: str, strategy: str, chunk_size: int, overlap: int) -> List[str]:
    strategy = (strategy or "fixed").lower()
    if strategy in ("fixed","fixed-size","fixed_size"):
        return split_fixed(text, chunk_size=chunk_size, overlap=overlap)
    elif strategy in ("sentence","sentences","sentence-based"):
        return split_sentences(text)
    elif strategy in ("paragraph","paragraphs","paragraph-based"):
        return split_paragraphs(text)
    else:
        raise ValueError(f"Unknown split strategy: {strategy}")

# -------- Embeddings (Gemini) --------
def embed_chunks(chunks: List[str], model: str = "models/text-embedding-004") -> List[list]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set. Put it in .env")
    genai = _require("google.generativeai")
    genai.configure(api_key=GEMINI_API_KEY)
    vectors = []
    BATCH = 100
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i+BATCH]
        resp = genai.embed_content(model=model, content=batch)
        if hasattr(resp, "embeddings"):
            items = resp.embeddings
            for e in items:
                vectors.append(list(e.values))
        elif isinstance(resp, dict) and "embeddings" in resp:
            for e in resp["embeddings"]:
                vectors.append(list(e.get("values", [])))
        elif isinstance(resp, dict) and "embedding" in resp:
            vectors.append(list(resp["embedding"]["values"]))
        else:
            raise RuntimeError("Unexpected embedding response shape from Gemini SDK")
    if len(vectors) != len(chunks):
        raise RuntimeError(f"Embedding count mismatch: got {len(vectors)} for {len(chunks)} chunks")
    return vectors

# -------- PostgreSQL --------
def get_conn():
    psycopg2 = _require("psycopg2")
    return psycopg2.connect(POSTGRES_URL)

CREATE_TABLE_SQL = "CREATE EXTENSION IF NOT EXISTS vector; "\
                   "CREATE TABLE IF NOT EXISTS document_chunks ("\
                   "id UUID PRIMARY KEY, "\
                   "chunk_text TEXT NOT NULL, "\
                   "embedding VECTOR(768) NOT NULL, "\
                   "filename TEXT NOT NULL, "\
                   "split_strategy TEXT NOT NULL, "\
                   "created_at TIMESTAMPTZ DEFAULT NOW());"

CREATE_TABLE_FALLBACK_SQL = "CREATE TABLE IF NOT EXISTS document_chunks ("\
                            "id UUID PRIMARY KEY, "\
                            "chunk_text TEXT NOT NULL, "\
                            "embedding DOUBLE PRECISION[] NOT NULL, "\
                            "filename TEXT NOT NULL, "\
                            "split_strategy TEXT NOT NULL, "\
                            "created_at TIMESTAMPTZ DEFAULT NOW());"

def ensure_table(cur) -> None:
    try:
        cur.execute(CREATE_TABLE_SQL)
    except Exception:
        cur.connection.rollback()
        cur.execute(CREATE_TABLE_FALLBACK_SQL)

def insert_rows(cur, rows):
    sql = "INSERT INTO document_chunks (id, chunk_text, embedding, filename, split_strategy) VALUES (%s, %s, %s, %s, %s)"
    cur.executemany(sql, rows)
    return len(rows)

# -------- Pipeline --------
def process_file(path: str, strategy: str, chunk_size: int, overlap: int) -> int:
    text = clean_text(read_file(path))
    chunks = make_chunks(text, strategy=strategy, chunk_size=chunk_size, overlap=overlap)
    vectors = embed_chunks(chunks)
    with get_conn() as conn:
        with conn.cursor() as cur:
            ensure_table(cur)
            filename = os.path.basename(path)
            rows = []
            for chunk, vec in zip(chunks, vectors):
                rows.append((str(uuid.uuid4()), chunk, vec, filename, strategy))
            n = insert_rows(cur, rows)
        conn.commit()
    return n

def walk_files(root: str) -> Iterable[str]:
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith((".pdf", ".docx", ".txt")):
                yield os.path.join(dirpath, fn)

def main():
    parser = argparse.ArgumentParser(description="Index PDF/DOCX/TXT into PostgreSQL with Gemini embeddings.")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--file", help="Single file to index (.pdf/.docx/.txt)")
    g.add_argument("--dir", help="Directory to index recursively")
    parser.add_argument("--split-strategy", default="fixed", choices=["fixed","sentence","paragraph"], help="Chunking strategy")
    parser.add_argument("--chunk-size", type=int, default=800, help="For 'fixed' strategy: characters per chunk")
    parser.add_argument("--overlap", type=int, default=120, help="For 'fixed' strategy: overlapping characters")
    args = parser.parse_args()

    if not GEMINI_API_KEY:
        sys.exit("ERROR: GEMINI_API_KEY is not set (.env)")
    if not POSTGRES_URL:
        sys.exit("ERROR: POSTGRES_URL is not set (.env)")

    paths = [args.file] if args.file else list(walk_files(args.dir))

    total = 0
    for p in paths:
        n = process_file(p, strategy=args.split_strategy, chunk_size=args.chunk_size, overlap=args.overlap)
        print(f"[OK] {p}: inserted {n} chunks")
        total += n
    print(f"Done. Inserted {total} chunks total.")

if __name__ == "__main__":
    main()
