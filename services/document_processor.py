import pdfplumber
from docx import Document
from typing import List, Dict, Optional
import re
from pathlib import Path
from config import CHUNK_SIZE, CHUNK_OVERLAP


class DocumentChunk:
    """Represents a chunk of document text with metadata"""
    def __init__(
        self,
        text: str,
        chunk_index: int,
        doc_id: str,
        filename: str,
        page_number: Optional[int] = None
    ):
        self.text = text
        self.chunk_index = chunk_index
        self.doc_id = doc_id
        self.filename = filename
        self.page_number = page_number

    def to_dict(self) -> Dict:
        return {
            "text": self.text,
            "chunk_index": self.chunk_index,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_number": self.page_number
        }


def extract_text_from_pdf(file_path: str) -> tuple[str, Dict]:
    """
    Extract text from PDF file using pdfplumber
    Returns: (full_text, metadata_dict)
    """
    full_text = ""
    page_map = {}  # Map character positions to page numbers

    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                start_pos = len(full_text)
                full_text += text + "\n\n"
                end_pos = len(full_text)
                page_map[(start_pos, end_pos)] = page_num

    return full_text, {"page_map": page_map, "total_pages": len(pdf.pages)}


def extract_text_from_docx(file_path: str) -> tuple[str, Dict]:
    """
    Extract text from DOCX file using python-docx
    Returns: (full_text, metadata_dict)
    """
    doc = Document(file_path)
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    full_text = "\n\n".join(paragraphs)

    return full_text, {"total_paragraphs": len(paragraphs)}


def extract_text_from_txt(file_path: str) -> tuple[str, Dict]:
    """
    Extract text from TXT file with UTF-8 encoding
    Returns: (full_text, metadata_dict)
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            full_text = f.read()
    except UnicodeDecodeError:
        # Fallback to latin-1 if UTF-8 fails
        with open(file_path, 'r', encoding='latin-1') as f:
            full_text = f.read()

    line_count = full_text.count('\n') + 1
    return full_text, {"line_count": line_count}


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    page_map: Optional[Dict] = None
) -> List[Dict]:
    """
    Split text into overlapping chunks while preserving sentence boundaries

    Args:
        text: Full text to chunk
        chunk_size: Target size of each chunk in characters
        overlap: Number of characters to overlap between chunks
        page_map: Optional mapping of character positions to page numbers

    Returns:
        List of chunk dictionaries with text and metadata
    """
    if not text or not text.strip():
        return []

    # Split into sentences (basic regex-based approach)
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current_chunk = ""
    current_start_pos = 0

    for sentence in sentences:
        # If adding this sentence exceeds chunk size and we have content
        if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
            # Save current chunk
            page_num = get_page_number(current_start_pos, page_map) if page_map else None
            chunks.append({
                "text": current_chunk.strip(),
                "char_start": current_start_pos,
                "char_end": current_start_pos + len(current_chunk),
                "page_number": page_num
            })

            # Start new chunk with overlap
            # Take last 'overlap' characters from current chunk
            overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            current_chunk = overlap_text + " " + sentence
            current_start_pos = current_start_pos + len(current_chunk) - len(overlap_text) - len(sentence) - 1
        else:
            if current_chunk:
                current_chunk += " " + sentence
            else:
                current_chunk = sentence

    # Add the last chunk if it has content
    if current_chunk.strip():
        page_num = get_page_number(current_start_pos, page_map) if page_map else None
        chunks.append({
            "text": current_chunk.strip(),
            "char_start": current_start_pos,
            "char_end": current_start_pos + len(current_chunk),
            "page_number": page_num
        })

    return chunks


def get_page_number(char_position: int, page_map: Dict) -> Optional[int]:
    """Get page number for a character position using the page map"""
    if not page_map:
        return None

    for (start, end), page_num in page_map.items():
        if start <= char_position < end:
            return page_num

    return None


def process_document(
    file_path: str,
    doc_id: str,
    filename: str
) -> List[DocumentChunk]:
    """
    Main pipeline: Extract text and chunk it based on file type

    Args:
        file_path: Path to the document file
        doc_id: Unique document identifier
        filename: Original filename

    Returns:
        List of DocumentChunk objects
    """
    file_extension = Path(file_path).suffix.lower()

    # Extract text based on file type
    if file_extension == ".pdf":
        full_text, metadata = extract_text_from_pdf(file_path)
        page_map = metadata.get("page_map")
    elif file_extension == ".docx":
        full_text, metadata = extract_text_from_docx(file_path)
        page_map = None
    elif file_extension == ".txt":
        full_text, metadata = extract_text_from_txt(file_path)
        page_map = None
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")

    # Chunk the text
    chunks_data = chunk_text(full_text, page_map=page_map)

    # Create DocumentChunk objects
    document_chunks = []
    for idx, chunk_data in enumerate(chunks_data):
        chunk = DocumentChunk(
            text=chunk_data["text"],
            chunk_index=idx,
            doc_id=doc_id,
            filename=filename,
            page_number=chunk_data.get("page_number")
        )
        document_chunks.append(chunk)

    return document_chunks
