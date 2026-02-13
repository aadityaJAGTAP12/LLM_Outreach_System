import json
import sqlite3
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import DB_PATH, EMBEDDING_MODEL, FAISS_INDEX_PATH

# Global resources loaded once per process
EMBEDDING_DIM = 384
embed_model = SentenceTransformer(EMBEDDING_MODEL)

DB_PATH = Path(DB_PATH)
FAISS_INDEX_PATH = Path(FAISS_INDEX_PATH)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(str(DB_PATH))
cursor = conn.cursor()
cursor.execute(
    """CREATE TABLE IF NOT EXISTS personas
       (id INTEGER PRIMARY KEY AUTOINCREMENT, persona_json TEXT)"""
)
conn.commit()


def _empty_index() -> faiss.Index:
    return faiss.IndexFlatL2(EMBEDDING_DIM)


def _extract_summary(persona: Dict) -> str:
    if not isinstance(persona, dict):
        return ""
    if persona.get("persona_summary"):
        return str(persona["persona_summary"])

    basic = persona.get("basic_info", {})
    prof = persona.get("professional", {})
    name = basic.get("name", "Unknown")
    role = prof.get("primary_role", "professional")
    company = prof.get("primary_company", "an organization")
    return f"{name}, {role} at {company}"


def _rebuild_index_from_db() -> tuple[faiss.Index, List[int]]:
    cursor.execute("SELECT id, persona_json FROM personas ORDER BY id ASC")
    rows = cursor.fetchall()

    idx = _empty_index()
    id_map: List[int] = []

    if not rows:
        return idx, id_map

    summaries: List[str] = []
    for row_id, persona_json in rows:
        try:
            persona = json.loads(persona_json)
            summaries.append(_extract_summary(persona))
            id_map.append(int(row_id))
        except json.JSONDecodeError:
            continue

    if summaries:
        vectors = embed_model.encode(summaries)
        idx.add(np.array(vectors, dtype=np.float32))

    return idx, id_map


def _load_index() -> tuple[faiss.Index, List[int]]:
    if FAISS_INDEX_PATH.exists():
        try:
            # Use on-disk index only if vector count matches DB rows.
            on_disk = faiss.read_index(str(FAISS_INDEX_PATH))
            cursor.execute("SELECT COUNT(*) FROM personas")
            db_count = int(cursor.fetchone()[0])
            if on_disk.ntotal == db_count:
                cursor.execute("SELECT id FROM personas ORDER BY id ASC")
                ids = [int(row[0]) for row in cursor.fetchall()]
                return on_disk, ids
        except Exception:
            pass

    return _rebuild_index_from_db()


index, _id_map = _load_index()


def _persist_index() -> None:
    faiss.write_index(index, str(FAISS_INDEX_PATH))


def store_persona(persona: Dict) -> None:
    summary = _extract_summary(persona)
    if not summary.strip():
        return

    cursor.execute("INSERT INTO personas (persona_json) VALUES (?)", (json.dumps(persona),))
    conn.commit()
    row_id = int(cursor.lastrowid)

    vector = embed_model.encode([summary])
    index.add(np.array(vector, dtype=np.float32))
    _id_map.append(row_id)
    _persist_index()


def retrieve_similar(query: str, top_k: int = 3) -> List[Dict]:
    if not query or index.ntotal == 0:
        return []

    k = max(1, min(int(top_k), int(index.ntotal)))
    vector = embed_model.encode([query])
    _distances, indices = index.search(np.array(vector, dtype=np.float32), k)

    results: List[Dict] = []
    for pos in indices[0]:
        if pos < 0 or pos >= len(_id_map):
            continue

        row_id = _id_map[pos]
        cursor.execute("SELECT persona_json FROM personas WHERE id=?", (row_id,))
        row = cursor.fetchone()
        if not row:
            continue

        try:
            results.append(json.loads(row[0]))
        except json.JSONDecodeError:
            continue

    return results
