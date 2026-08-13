# src/config.py

import os
from dotenv import load_dotenv


# Load variables from .env
load_dotenv()


# =========================
# API
# =========================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. "
        "Please add it to your .env file."
    )



# =========================
# Models
# =========================

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

LLM_MODEL = "gemini-2.5-flash"


# =========================
# RAG settings
# =========================

# Number of words in each chunk
CHUNK_SIZE = 500

# Number of overlapping words
CHUNK_OVERLAP = 100

# Number of chunks FAISS initially retrieves
TOP_K = 5

# Minimum similarity score
SIMILARITY_THRESHOLD = 0.35


# =========================
# File paths
# =========================

PDF_PATH = "data/Paper_Viva_Prep_QA.pdf"

FAISS_INDEX_PATH = "index/faiss.index"

METADATA_PATH = "metadata/chunks.json"