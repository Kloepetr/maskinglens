import os
from pathlib import Path
from dotenv import load_dotenv

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load API credentials
load_dotenv(BASE_DIR / ".env")

# OpenAI settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "text-embedding-3-small"
)

# File locations
PAPERS_DIR = BASE_DIR / "adhd-agent" / "papers"
VECTOR_DB_DIR = BASE_DIR / "vector_db"

# Document processing settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 50

# Retrieval settings
TOP_K = 5
COLLECTION_NAME = "adhd_research"

# Agent settings
MAX_RETRIES = 3
