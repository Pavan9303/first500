from google import genai
from typing import List, Dict
import logging
import time
from config import (
    GEMINI_API_KEY,
    LLM_MODEL,
    RETRY_MAX_ATTEMPTS,
    RETRY_BACKOFF_FACTOR,
    MAX_CONTEXT_TOKENS
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)


def format_conversation_history(history: List[Dict]) -> str:
    """
    Format conversation history for the prompt

    Args:
        history: List of conversation messages with role and content

    Returns:
        Formatted string of conversation history
    """
    if not history:
        return "No previous conversation."

    formatted = []
    for msg in history:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        formatted.append(f"{role.capitalize()}: {content}")

    return "\n".join(formatted)


def format_context(retrieved_chunks: List[Dict]) -> str:
    """
    Format retrieved document chunks as context

    Args:
        retrieved_chunks: List of retrieved chunks with metadata

    Returns:
        Formatted context string
    """
    if not retrieved_chunks:
        return "No relevant context found."

    context_parts = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        filename = chunk.get("filename", "Unknown")
        page = chunk.get("page_number")
        text = chunk.get("text", "")

        # Format header
        if page:
            header = f"[Document: {filename}, Page: {page}]"
        else:
            header = f"[Document: {filename}]"

        context_parts.append(f"{header}\n{text}")

    return "\n\n---\n\n".join(context_parts)


def build_prompt(
    context: str,
    conversation_history: str,
    query: str
) -> str:
    """
    Build the complete prompt for the LLM

    Args:
        context: Formatted context from retrieved documents
        conversation_history: Formatted conversation history
        query: User's current question

    Returns:
        Complete prompt string
    """
    prompt = f"""You are a helpful AI assistant. Answer questions based on the provided context from documents.

Important Instructions:
- Answer ONLY based on the provided context
- If the context doesn't contain relevant information to answer the question, say "I don't have enough information in the documents to answer that question."
- Always cite which document your answer comes from
- Be concise and accurate
- Maintain conversation context when relevant

Context from Documents:
{context}

Conversation History:
{conversation_history}

User Question: {query}

Answer:"""

    return prompt


def generate_answer(
    context: str,
    conversation_history: List[Dict],
    query: str
) -> str:
    """
    Generate answer using Gemini LLM

    Args:
        context: Context from retrieved document chunks
        conversation_history: Previous conversation messages
        query: User's current question

    Returns:
        Generated answer from LLM
    """
    # Format conversation history
    formatted_history = format_conversation_history(conversation_history)

    # Build complete prompt
    prompt = build_prompt(context, formatted_history, query)

    # Generate response with retry logic
    attempt = 0
    last_error = None

    while attempt < RETRY_MAX_ATTEMPTS:
        try:
            logger.info(f"Generating answer using {LLM_MODEL}...")

            response = client.models.generate_content(
                model=LLM_MODEL,
                contents=prompt
            )

            # Extract text from response
            if hasattr(response, 'text'):
                answer = response.text
            elif hasattr(response, 'candidates') and len(response.candidates) > 0:
                candidate = response.candidates[0]
                if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts'):
                    answer = candidate.content.parts[0].text
                else:
                    raise ValueError("Unexpected response format")
            else:
                raise ValueError("No valid response from LLM")

            logger.info("Answer generated successfully")
            return answer.strip()

        except Exception as e:
            last_error = e
            attempt += 1

            if attempt < RETRY_MAX_ATTEMPTS:
                wait_time = RETRY_BACKOFF_FACTOR ** attempt
                logger.warning(
                    f"LLM generation failed (attempt {attempt}/{RETRY_MAX_ATTEMPTS}). "
                    f"Retrying in {wait_time}s... Error: {str(e)}"
                )
                time.sleep(wait_time)
            else:
                logger.error(f"LLM generation failed after {RETRY_MAX_ATTEMPTS} attempts")

    raise Exception(f"Failed to generate answer after {RETRY_MAX_ATTEMPTS} attempts: {last_error}")


def truncate_conversation_history(
    history: List[Dict],
    max_messages: int = 10
) -> List[Dict]:
    """
    Truncate conversation history to prevent token overflow

    Args:
        history: Full conversation history
        max_messages: Maximum number of messages to keep

    Returns:
        Truncated conversation history
    """
    if len(history) <= max_messages:
        return history

    # Keep only the most recent messages
    return history[-max_messages:]
