import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Model Configuration
EMBEDDING_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-2.0-flash"
EMBEDDING_DIMENSION = 3072  # Gemini embedding dimension

# Chunking Configuration
CHUNK_SIZE = 700  # Characters per chunk (500-800 range)
CHUNK_OVERLAP = 125  # Character overlap between chunks (100-150 range)

# Retrieval Configuration
DEFAULT_TOP_K = 4  # Number of chunks to retrieve
DEFAULT_SIMILARITY_THRESHOLD = 1.0  # L2 distance threshold (higher allows more results)

# File Upload Configuration
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB in bytes
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx"}

# Storage Paths
BASE_DIR = Path(__file__).parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
FAISS_INDEX_DIR = STORAGE_DIR / "faiss_index"

# Ensure directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

# FAISS Files
FAISS_INDEX_FILE = FAISS_INDEX_DIR / "index.faiss"
FAISS_METADATA_FILE = FAISS_INDEX_DIR / "metadata.json"

# API Rate Limiting
GEMINI_RATE_LIMIT = 60  # requests per minute
RETRY_MAX_ATTEMPTS = 3
RETRY_BACKOFF_FACTOR = 2  # Exponential backoff multiplier

# Token Limits
MAX_CONTEXT_TOKENS = 28000  # Stay under 30k to leave room for response
