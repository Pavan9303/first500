from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pathlib import Path
import uuid
import logging
from datetime import datetime
import json

# Import models
from models import (
    ChatRequest,
    ChatResponse,
    UploadResponse,
    DocumentListResponse,
    DocumentMetadata,
    HealthResponse,
    DocumentSource
)

# Import services
from services.document_processor import process_document
from services.embedding_service import batch_generate_embeddings, generate_query_embedding
from services.vector_store import vector_store
from services.llm_service import generate_answer, format_context, truncate_conversation_history

# Import config
from config import (
    MAX_FILE_SIZE,
    ALLOWED_EXTENSIONS,
    UPLOADS_DIR
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="RAG Chatbot API",
    description="A Retrieval-Augmented Generation chatbot with document upload and Q&A capabilities",
    version="1.0.0"
)


@app.on_event("startup")
async def startup_event():
    """Initialize FAISS index on startup"""
    logger.info("Starting up RAG Chatbot API...")

    # Try to load existing index
    if vector_store.load_index():
        logger.info("Existing FAISS index loaded successfully")
    else:
        logger.info("No existing index found. Initializing new index...")
        vector_store.initialize_index()

    stats = vector_store.get_stats()
    logger.info(f"Index stats: {stats}")


@app.post("/api/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document (PDF, TXT, DOCX) and add it to the knowledge base

    Args:
        file: Uploaded file

    Returns:
        UploadResponse with document ID and status
    """
    try:
        # Validate file extension
        file_extension = Path(file.filename).suffix.lower()
        if file_extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"File type {file_extension} not supported. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
            )

        # Read file content
        file_content = await file.read()
        file_size = len(file_content)

        # Validate file size
        if file_size > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File size ({file_size} bytes) exceeds maximum allowed size ({MAX_FILE_SIZE} bytes)"
            )

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="File is empty"
            )

        # Generate unique document ID
        doc_id = str(uuid.uuid4())

        # Save file to storage
        file_path = UPLOADS_DIR / f"{doc_id}_{file.filename}"
        with open(file_path, "wb") as f:
            f.write(file_content)

        logger.info(f"File saved: {file_path}")

        # Process document (extract text and chunk)
        logger.info("Processing document...")
        chunks = process_document(str(file_path), doc_id, file.filename)

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="Could not extract any text from the document"
            )

        logger.info(f"Document chunked into {len(chunks)} pieces")

        # Generate embeddings for all chunks
        logger.info("Generating embeddings...")
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = batch_generate_embeddings(chunk_texts)

        # Prepare metadata for each chunk
        metadata_list = []
        for chunk in chunks:
            metadata_list.append({
                "doc_id": chunk.doc_id,
                "filename": chunk.filename,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "page_number": chunk.page_number
            })

        # Add to FAISS index
        logger.info("Adding to vector store...")
        vector_store.add_documents(embeddings, metadata_list)

        # Save index to disk
        vector_store.save_index()

        # Save document metadata
        doc_metadata = {
            "doc_id": doc_id,
            "filename": file.filename,
            "upload_date": datetime.now().isoformat(),
            "file_size": file_size,
            "chunk_count": len(chunks)
        }

        # Store in a metadata file
        metadata_file = UPLOADS_DIR / "metadata.json"
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                all_metadata = json.load(f)
        else:
            all_metadata = {}

        all_metadata[doc_id] = doc_metadata

        with open(metadata_file, 'w') as f:
            json.dump(all_metadata, f, indent=2)

        logger.info(f"Document uploaded successfully: {doc_id}")

        return UploadResponse(
            doc_id=doc_id,
            filename=file.filename,
            chunk_count=len(chunks),
            status="success",
            message=f"Document processed into {len(chunks)} chunks"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading document: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process document: {str(e)}"
        )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Query the knowledge base and get an answer

    Args:
        request: ChatRequest with query and conversation history

    Returns:
        ChatResponse with answer and sources
    """
    try:
        # Check if index is loaded
        if not vector_store.is_loaded or vector_store.index.ntotal == 0:
            raise HTTPException(
                status_code=400,
                detail="No documents uploaded yet. Please upload documents first."
            )

        # Truncate conversation history if too long
        conversation_history = truncate_conversation_history(
            [msg.dict() for msg in request.conversation_history]
        )

        logger.info(f"Processing query: {request.query}")

        # Generate query embedding
        query_embedding = generate_query_embedding(request.query)

        # Search vector store
        retrieved_chunks = vector_store.search(
            query_embedding,
            top_k=request.top_k,
            threshold=request.similarity_threshold
        )

        logger.info(f"Retrieved {len(retrieved_chunks)} relevant chunks")

        if not retrieved_chunks:
            return ChatResponse(
                answer="I couldn't find any relevant information in the uploaded documents to answer your question.",
                sources=[],
                metadata={
                    "chunks_retrieved": 0,
                    "query_length": len(request.query)
                }
            )

        # Format context from retrieved chunks
        context = format_context(retrieved_chunks)

        # Generate answer using LLM
        answer = generate_answer(context, conversation_history, request.query)

        # Format sources
        sources = []
        for chunk in retrieved_chunks:
            source = DocumentSource(
                filename=chunk.get("filename", "Unknown"),
                chunk_index=chunk.get("chunk_index", 0),
                text=chunk.get("text", "")[:200] + "...",  # Truncate for response
                page_number=chunk.get("page_number"),
                similarity_score=chunk.get("similarity_score", 0.0)
            )
            sources.append(source)

        return ChatResponse(
            answer=answer,
            sources=sources,
            metadata={
                "chunks_retrieved": len(retrieved_chunks),
                "query_length": len(request.query),
                "conversation_length": len(conversation_history)
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing chat request: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process query: {str(e)}"
        )


@app.get("/api/documents", response_model=DocumentListResponse)
async def list_documents():
    """
    List all uploaded documents

    Returns:
        DocumentListResponse with list of documents
    """
    try:
        metadata_file = UPLOADS_DIR / "metadata.json"

        if not metadata_file.exists():
            return DocumentListResponse(
                documents=[],
                total_count=0
            )

        with open(metadata_file, 'r') as f:
            all_metadata = json.load(f)

        documents = []
        for doc_id, meta in all_metadata.items():
            doc = DocumentMetadata(
                doc_id=doc_id,
                filename=meta.get("filename", "Unknown"),
                upload_date=meta.get("upload_date", ""),
                chunk_count=meta.get("chunk_count", 0),
                file_size=meta.get("file_size", 0)
            )
            documents.append(doc)

        return DocumentListResponse(
            documents=documents,
            total_count=len(documents)
        )

    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list documents: {str(e)}"
        )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint

    Returns:
        HealthResponse with service status
    """
    try:
        stats = vector_store.get_stats()

        return HealthResponse(
            status="healthy",
            faiss_index_loaded=stats["is_loaded"],
            total_chunks=stats["total_chunks"],
            total_documents=stats["total_documents"]
        )

    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            faiss_index_loaded=False,
            total_chunks=0,
            total_documents=0
        )


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "RAG Chatbot API",
        "version": "1.0.0",
        "endpoints": {
            "upload": "/api/documents/upload",
            "chat": "/api/chat",
            "list_documents": "/api/documents",
            "health": "/health"
        }
    }
