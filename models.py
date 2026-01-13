from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class ConversationMessage(BaseModel):
    """Single message in conversation history"""
    role: str = Field(..., description="Role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    query: str = Field(..., description="User's question")
    conversation_history: List[ConversationMessage] = Field(
        default=[],
        description="Previous conversation messages"
    )
    top_k: Optional[int] = Field(
        default=4,
        ge=1,
        le=10,
        description="Number of document chunks to retrieve"
    )
    similarity_threshold: Optional[float] = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum similarity threshold for retrieval"
    )


class DocumentSource(BaseModel):
    """Source document chunk information"""
    filename: str = Field(..., description="Source document filename")
    chunk_index: int = Field(..., description="Chunk position in document")
    text: str = Field(..., description="Chunk text content")
    page_number: Optional[int] = Field(
        default=None,
        description="Page number (for PDFs)"
    )
    similarity_score: float = Field(..., description="Relevance score")


class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    answer: str = Field(..., description="Generated answer from LLM")
    sources: List[DocumentSource] = Field(
        default=[],
        description="Retrieved document sources used for answer"
    )
    metadata: dict = Field(
        default={},
        description="Additional processing metadata"
    )


class UploadResponse(BaseModel):
    """Response model for document upload"""
    doc_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    chunk_count: int = Field(..., description="Number of chunks created")
    status: str = Field(..., description="Upload status")
    message: Optional[str] = Field(
        default=None,
        description="Additional message"
    )


class DocumentMetadata(BaseModel):
    """Document metadata for listing"""
    doc_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    upload_date: str = Field(..., description="Upload timestamp")
    chunk_count: int = Field(..., description="Number of chunks")
    file_size: int = Field(..., description="File size in bytes")


class DocumentListResponse(BaseModel):
    """Response model for listing documents"""
    documents: List[DocumentMetadata] = Field(
        default=[],
        description="List of uploaded documents"
    )
    total_count: int = Field(..., description="Total number of documents")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    faiss_index_loaded: bool = Field(..., description="Whether FAISS index is loaded")
    total_chunks: int = Field(..., description="Total chunks in index")
    total_documents: int = Field(..., description="Total documents stored")
