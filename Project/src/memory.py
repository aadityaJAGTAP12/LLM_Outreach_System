import sqlite3
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import json

# Initialize embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# SQLite setup
conn = sqlite3.connect("memory.db")
c = conn.cursor()
c.execute("""CREATE TABLE IF NOT EXISTS personas
             (id INTEGER PRIMARY KEY, persona_json TEXT)""")
conn.commit()

# FAISS index
embedding_dim = 384
index = faiss.IndexFlatL2(embedding_dim)

def store_persona(persona):
    vec = embed_model.encode([persona["persona_summary"]])
    index.add(np.array(vec, dtype=np.float32))
    c.execute("INSERT INTO personas (persona_json) VALUES (?)", (json.dumps(persona),))
    conn.commit()

def retrieve_similar(query, top_k=3):
    vec = embed_model.encode([query])
    D, I = index.search(np.array(vec, dtype=np.float32), top_k)
    results = []
    for idx in I[0]:
        c.execute("SELECT persona_json FROM personas WHERE id=?", (idx+1,))
        row = c.fetchone()
        if row:
            results.append(json.loads(row[0]))
    return results
