# src/memory.py
import sqlite3
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import json

# embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# SQLite setup
conn = sqlite3.connect("memory.db", check_same_thread=False)
c = conn.cursor()
c.execute("""CREATE TABLE IF NOT EXISTS personas
             (id INTEGER PRIMARY KEY AUTOINCREMENT, persona_json TEXT)""")
conn.commit()

# FAISS setup
embedding_dim = 384  # matches all-MiniLM-L6-v2
flat_index = faiss.IndexFlatL2(embedding_dim)
index = faiss.IndexIDMap(flat_index)  # allows us to use DB ids as vector ids

def store_persona(persona):
    summary = persona.get("persona_summary", "")
    vec = embed_model.encode([summary])  # returns shape (1, dim)
    vec = np.array(vec, dtype=np.float32)

    # insert into DB first to get its id
    c.execute("INSERT INTO personas (persona_json) VALUES (?)", (json.dumps(persona),))
    conn.commit()
    db_id = c.lastrowid

    # add vector to FAISS with the DB id
    index.add_with_ids(vec, np.array([db_id], dtype=np.int64))

def retrieve_similar(query, top_k=3):
    vec = embed_model.encode([query]).astype(np.float32)
    D, I = index.search(vec, top_k)  # I contains DB ids (or -1)
    results = []
    for id_ in I[0]:
        if id_ == -1:
            continue
        c.execute("SELECT persona_json FROM personas WHERE id=?", (int(id_),))
        row = c.fetchone()
        if row:
            results.append(json.loads(row[0]))
    return results