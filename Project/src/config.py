from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "mistral"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DB_PATH = BASE_DIR / "Project" / "memory.db"
FAISS_INDEX_PATH = BASE_DIR / "Project" / "memory.index"
