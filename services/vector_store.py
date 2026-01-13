import faiss
import numpy as np
import json
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import logging
from threading import Lock
from config import (
    EMBEDDING_DIMENSION,
    FAISS_INDEX_FILE,
    FAISS_METADATA_FILE,
    DEFAULT_TOP_K,
    DEFAULT_SIMILARITY_THRESHOLD
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """Manages FAISS index and metadata for document chunks"""

    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict] = []
        self.lock = Lock()  # Thread safety for concurrent operations
        self.is_loaded = False

    def initialize_index(self):
        """Create a new empty FAISS index"""
        logger.info(f"Initializing new FAISS index with dimension {EMBEDDING_DIMENSION}")
        self.index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)
        self.metadata = []
        self.is_loaded = True
        logger.info("FAISS index initialized successfully")

    def add_documents(
        self,
        embeddings: List[np.ndarray],
        metadata_list: List[Dict]
    ):
        """
        Add document embeddings and metadata to the index

        Args:
            embeddings: List of embedding vectors
            metadata_list: List of metadata dictionaries for each embedding
        """
        if not self.is_loaded:
            raise RuntimeError("Index not initialized. Call initialize_index() or load_index() first")

        if len(embeddings) != len(metadata_list):
            raise ValueError("Number of embeddings must match number of metadata entries")

        with self.lock:
            # Convert embeddings to numpy array
            embeddings_array = np.array(embeddings, dtype=np.float32)

            # Add to FAISS index
            self.index.add(embeddings_array)

            # Store metadata
            self.metadata.extend(metadata_list)

            logger.info(f"Added {len(embeddings)} embeddings to index. Total: {self.index.ntotal}")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = DEFAULT_TOP_K,
        threshold: Optional[float] = DEFAULT_SIMILARITY_THRESHOLD
    ) -> List[Dict]:
        """
        Search for similar embeddings in the index

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            threshold: Maximum L2 distance threshold (lower = more similar)

        Returns:
            List of search results with metadata and similarity scores
        """
        if not self.is_loaded or self.index.ntotal == 0:
            logger.warning("Index is empty or not loaded")
            return []

        # Ensure query embedding is 2D array
        query_array = np.array([query_embedding], dtype=np.float32)

        # Search FAISS index
        distances, indices = self.index.search(query_array, min(top_k, self.index.ntotal))

        # Process results
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            # FAISS returns -1 for empty slots
            if idx == -1:
                continue

            # Filter by threshold (L2 distance - lower is better)
            if threshold is not None and distance > threshold:
                continue

            # Get metadata for this result
            if 0 <= idx < len(self.metadata):
                result = self.metadata[idx].copy()
                result["similarity_score"] = float(distance)
                result["index"] = int(idx)
                results.append(result)

        logger.info(f"Search returned {len(results)} results (out of {top_k} requested)")
        return results

    def save_index(self):
        """Save FAISS index and metadata to disk"""
        if not self.is_loaded:
            logger.warning("No index to save")
            return

        with self.lock:
            # Save FAISS index
            faiss.write_index(self.index, str(FAISS_INDEX_FILE))
            logger.info(f"FAISS index saved to {FAISS_INDEX_FILE}")

            # Save metadata as JSON
            with open(FAISS_METADATA_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)
            logger.info(f"Metadata saved to {FAISS_METADATA_FILE}")

    def load_index(self) -> bool:
        """
        Load FAISS index and metadata from disk

        Returns:
            True if loaded successfully, False otherwise
        """
        if not FAISS_INDEX_FILE.exists() or not FAISS_METADATA_FILE.exists():
            logger.info("No existing index found. Initialize a new one.")
            return False

        try:
            with self.lock:
                # Load FAISS index
                self.index = faiss.read_index(str(FAISS_INDEX_FILE))
                logger.info(f"FAISS index loaded from {FAISS_INDEX_FILE}")

                # Load metadata
                with open(FAISS_METADATA_FILE, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
                logger.info(f"Metadata loaded from {FAISS_METADATA_FILE}")

                self.is_loaded = True
                logger.info(f"Index loaded successfully. Total vectors: {self.index.ntotal}")
                return True

        except Exception as e:
            logger.error(f"Failed to load index: {str(e)}")
            return False

    def get_metadata(self, indices: List[int]) -> List[Dict]:
        """
        Retrieve metadata for specific indices

        Args:
            indices: List of indices to retrieve

        Returns:
            List of metadata dictionaries
        """
        results = []
        for idx in indices:
            if 0 <= idx < len(self.metadata):
                results.append(self.metadata[idx])
        return results

    def get_stats(self) -> Dict:
        """Get statistics about the index"""
        if not self.is_loaded:
            return {
                "is_loaded": False,
                "total_chunks": 0,
                "total_documents": 0
            }

        # Count unique documents
        unique_docs = set()
        for meta in self.metadata:
            if "doc_id" in meta:
                unique_docs.add(meta["doc_id"])

        return {
            "is_loaded": True,
            "total_chunks": self.index.ntotal if self.index else 0,
            "total_documents": len(unique_docs)
        }

    def get_all_documents(self) -> List[Dict]:
        """
        Get list of all unique documents in the index

        Returns:
            List of document metadata
        """
        if not self.metadata:
            return []

        # Group metadata by doc_id
        docs_map = {}
        for meta in self.metadata:
            doc_id = meta.get("doc_id")
            if doc_id and doc_id not in docs_map:
                docs_map[doc_id] = {
                    "doc_id": doc_id,
                    "filename": meta.get("filename", "Unknown"),
                    "chunk_count": 0
                }

            if doc_id:
                docs_map[doc_id]["chunk_count"] += 1

        return list(docs_map.values())


# Global vector store instance
vector_store = FAISSVectorStore()
