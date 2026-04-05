# RAG Pipeline

A modular Retrieval-Augmented Generation (RAG) pipeline that grounds LLM responses in your own PDF documents using ChromaDB and SentenceTransformers.

## How It Works

```
PDFs → Chunk → Embed → ChromaDB → Retrieve → LLM → Answer
```

## Setup

**Install dependencies**
```bash
pip install langchain langchain-community pypdf sentence-transformers chromadb python-dotenv openai anthropic groq
```

**Configure API keys** — create a `.env` file in the project root:
```
API_KEY_OPENAI=sk-...
API_KEY_CLAUDE=sk-ant-...
API_KEY_GROQ=gsk_...
```

**Add your PDFs** to `data/pdfs/`

## Usage

```python
# Ingest
docs = load_all_pdfs()
chunks = split_doc(docs)
em = EmbeddingManager()
embeddings = em.generate_embeddings([c.page_content for c in chunks])
vsm = VectorStoreManager()
vsm.add_documents(chunks, embeddings)

# Query
retriever = RAGRetriever(em, vsm)
answer = generate_output("Your question here", retriever, llm)
print(answer)
```

## Components

| Component | Description |
|---|---|
| `load_all_pdfs()` | Loads all PDFs from `data/pdfs/` |
| `split_doc()` | Splits into 500-token chunks (50 overlap) |
| `EmbeddingManager` | Encodes text via `all-MiniLM-L6-v2` |
| `VectorStoreManager` | Persists embeddings in ChromaDB |
| `RAGRetriever` | Semantic search with cosine similarity |
| `generate_output()` | Builds prompt + calls LLM |

Supports OpenAI, Anthropic Claude, and Groq as LLM backends.

## Project Structure

```
├── data/
│   ├── pdfs/           ← Place PDFs here
│   └── vector_store/   ← ChromaDB (auto-created)
├── .env                ← API keys (never commit)
└── notebook.ipynb
```

## Notes

- Re-running ingestion adds duplicates — clear the collection between runs
- Raise `score_threshold` (e.g. `0.4`) to filter low-relevance results
- Swapping embedding models requires rebuilding the vector store

## .gitignore

Make sure to add the following to avoid committing sensitive files:
```
.env
data/vector_store/
```