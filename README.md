# RAG-Based LLM Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload documents and ask questions about them using Google Gemini AI.

## Features

- Upload documents (PDF, TXT, DOCX)
- Automatic document chunking and embedding generation
- FAISS vector search for fast retrieval
- Conversation history support
- Source citations in responses
- Stateless API design

## Prerequisites

- Python 3.10+
- Google Gemini API key

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Set up your API key:**
   - Make sure `.env` file exists with your Gemini API key:
   ```
   GEMINI_API_KEY=your_api_key_here
   ```

## How to Run

**Start the server:**
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

The server will start at `http://localhost:8000`

**Or run with auto-reload (for development):**
```bash
uvicorn app:app --reload
```

## API Endpoints

### 1. Upload Document
```bash
curl -X POST "http://localhost:8000/api/documents/upload" \
  -F "file=@your_document.pdf"
```

**Response:**
```json
{
  "doc_id": "uuid",
  "filename": "your_document.pdf",
  "chunk_count": 15,
  "status": "success"
}
```

### 2. Ask Questions (Chat)
```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is this document about?",
    "conversation_history": []
  }'
```

**Response:**
```json
{
  "answer": "The document is about...",
  "sources": [
    {
      "filename": "your_document.pdf",
      "chunk_index": 0,
      "text": "...",
      "page_number": 1,
      "similarity_score": 0.45
    }
  ],
  "metadata": {
    "chunks_retrieved": 4,
    "query_length": 30
  }
}
```

### 3. Chat with Conversation History
```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Tell me more about that",
    "conversation_history": [
      {"role": "user", "content": "What is this about?"},
      {"role": "assistant", "content": "This document is about..."}
    ]
  }'
```

### 4. List All Documents
```bash
curl http://localhost:8000/api/documents
```

### 5. Health Check
```bash
curl http://localhost:8000/health
```

## Configuration

Edit `config.py` to adjust:
- `CHUNK_SIZE`: Size of text chunks (default: 700 characters)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 125 characters)
- `DEFAULT_TOP_K`: Number of chunks to retrieve (default: 4)
- `DEFAULT_SIMILARITY_THRESHOLD`: Similarity threshold (default: 1.0)
- `MAX_FILE_SIZE`: Maximum upload size (default: 10MB)

## Project Structure

```
FIRST500DAYS-PROJECT/
├── app.py                      # Main FastAPI application
├── config.py                   # Configuration settings
├── models.py                   # Pydantic data models
├── requirements.txt            # Python dependencies
├── services/
│   ├── __init__.py
│   ├── document_processor.py   # Document parsing & chunking
│   ├── embedding_service.py    # Gemini embedding generation
│   ├── vector_store.py         # FAISS vector database
│   └── llm_service.py          # Gemini LLM interaction
└── storage/
    ├── uploads/                # Uploaded documents
    └── faiss_index/            # Vector database files
```

## How It Works

1. **Upload**: Document is uploaded and split into chunks
2. **Embed**: Each chunk is converted to a 3072-dimensional vector using Gemini embeddings
3. **Index**: Vectors are stored in FAISS for fast similarity search
4. **Query**: User questions are also embedded
5. **Retrieve**: Top-K most similar chunks are found using L2 distance
6. **Generate**: Gemini LLM generates answers based on retrieved context

## API Documentation

Once the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Troubleshooting

**Server won't start:**
- Check if port 8000 is already in use: `netstat -ano | findstr :8000`
- Try a different port: `uvicorn app:app --port 8001`

**Embedding errors:**
- Verify your Gemini API key is correct in `.env`
- Check your internet connection

**No results returned:**
- Try adjusting `similarity_threshold` in the request (higher = more results)
- Check if documents were uploaded successfully: `GET /api/documents`

## Clean Up

**Delete uploaded documents and index:**
```bash
rm -rf storage/uploads/* storage/faiss_index/*
```

**Stop the server:**
- Press `Ctrl+C` in the terminal
- Or: `taskkill /F /IM python.exe` (Windows)
