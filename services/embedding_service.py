from google import genai
import numpy as np
from typing import List, Union
import time
import logging
from config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    RETRY_MAX_ATTEMPTS,
    RETRY_BACKOFF_FACTOR
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)


def generate_embedding(text: str) -> np.ndarray:
    """
    Generate embedding for a single text using Gemini

    Args:
        text: Input text to embed

    Returns:
        numpy array of embedding vector (768 dimensions)
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty")

    attempt = 0
    last_error = None

    while attempt < RETRY_MAX_ATTEMPTS:
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text
            )

            # Extract embedding from result
            if hasattr(result, 'embeddings') and len(result.embeddings) > 0:
                embedding = result.embeddings[0]
                if hasattr(embedding, 'values'):
                    return np.array(embedding.values, dtype=np.float32)

            raise ValueError("Unexpected embedding response format")

        except Exception as e:
            last_error = e
            attempt += 1

            if attempt < RETRY_MAX_ATTEMPTS:
                wait_time = RETRY_BACKOFF_FACTOR ** attempt
                logger.warning(
                    f"Embedding generation failed (attempt {attempt}/{RETRY_MAX_ATTEMPTS}). "
                    f"Retrying in {wait_time}s... Error: {str(e)}"
                )
                time.sleep(wait_time)
            else:
                logger.error(f"Embedding generation failed after {RETRY_MAX_ATTEMPTS} attempts")

    raise Exception(f"Failed to generate embedding after {RETRY_MAX_ATTEMPTS} attempts: {last_error}")


def batch_generate_embeddings(texts: List[str]) -> List[np.ndarray]:
    """
    Generate embeddings for multiple texts

    Args:
        texts: List of input texts to embed

    Returns:
        List of numpy arrays (embeddings)
    """
    if not texts:
        return []

    embeddings = []
    total = len(texts)

    logger.info(f"Generating embeddings for {total} chunks...")

    for idx, text in enumerate(texts):
        try:
            embedding = generate_embedding(text)
            embeddings.append(embedding)

            if (idx + 1) % 10 == 0:
                logger.info(f"Progress: {idx + 1}/{total} embeddings generated")

        except Exception as e:
            logger.error(f"Failed to generate embedding for chunk {idx}: {str(e)}")
            # Continue with other chunks rather than failing completely
            # Use zero vector as placeholder for failed embeddings
            embeddings.append(np.zeros(768, dtype=np.float32))

    logger.info(f"Completed: {len(embeddings)}/{total} embeddings generated")

    return embeddings


def generate_query_embedding(query: str) -> np.ndarray:
    """
    Generate embedding for a user query

    Args:
        query: User's search query

    Returns:
        numpy array of embedding vector
    """
    return generate_embedding(query)


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """
    Normalize embedding vector to unit length (for cosine similarity)

    Args:
        embedding: Input embedding vector

    Returns:
        Normalized embedding vector
    """
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    return embedding / norm
