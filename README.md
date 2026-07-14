# PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) system that lets you ask natural language questions about any PDF. Answers are generated strictly from the PDF content using Groq LLM.

## Tech Stack
| Layer | Tool |
|---|---|
| PDF Extraction | PyMuPDF |
| Chunking | Custom sentence-based chunker |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 (local) |
| Vector Store | ChromaDB (local) |
| LLM | Groq API + LLaMA 3.3 70B |
| Config | python-dotenv |
| Testing | pytest + unittest.mock |

## Setup

1. Install dependencies:
```bash
pip install -r requirement.txt
```

2. Create a `.env` file:
```
PDF_PATH=data/scraper.pdf
CHROMA_PATH=chroma_db
COLLECTION_NAME=scraper_pdf
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
GROQ_API_KEY=<your_groq_api_key>
GROQ_MODEL=llama-3.3-70b-versatile
SENTENCES_PER_CHUNK=12
OVERLAP_SENTENCES=3
TOP_K=8
DISTANCE_THRESHOLD=0.9
```

3. Add your PDF to `data/` folder.

4. Run:
```bash
python app.py
```
The app auto-ingests the PDF on first run.

## Project Structure
```
├── app.py                  # Chatbot entry point
├── ingest.py               # PDF ingestion pipeline
├── src/
│   ├── config.py           # All settings
│   ├── extract_text.py     # PDF text extraction
│   ├── chunk_text.py       # Sentence-based chunking
│   ├── embedding_model.py  # Vector embeddings
│   ├── embed_store.py      # ChromaDB storage
│   ├── retrieve.py         # Semantic retrieval + query expansion
│   ├── generate_answer.py  # Groq LLM answer generation
│   └── rag_pipeline.py     # Pipeline orchestration
├── tests/
│   └── test_rag.py         # 26 unit tests
└── data/                   # Place your PDF here (gitignored)
```

## Running Tests
```bash
python -m pytest tests/test_rag.py -v
```
