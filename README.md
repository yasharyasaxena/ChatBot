# ChatBot — Retrieval-Augmented Generation (RAG)

This repository contains a Retrieval-Augmented Generation (RAG) demo and utilities for ingesting documents, creating embeddings, storing vectors in a vector database, and serving an LLM-powered chat interface.

## Overview

- **What is RAG?** Retrieval-Augmented Generation combines a retrieval system (vector search over document embeddings) with a generative model. The retriever provides relevant context, and the generative model uses that context to produce factual, grounded answers.
- **Purpose of this repo:** Provide a compact, extensible pipeline for document ingestion, chunking, embedding, vector storage (Qdrant), and a simple app layer to query the LLM with retrieved context.

## Repository layout

- `agent/` — graph/agent primitives, prompts, node/state definitions.
- `app/` — example application entrypoint(s).
- `llm/` — LLM configuration and helper wrappers.
- `pdf/` — PDF extraction and chunking utilities.
- `qdrant/` — Qdrant client/config for vector DB storage.
- `tools/` — small tooling and utilities used by the app.
- `markdown_files/`, `parent_chunks/` — sample documents and precomputed chunks.

## Key Concepts

- Ingest: Read documents (PDF, Markdown, etc.) and split them into overlapping chunks.
- Embed: Convert chunks to vector embeddings using an embeddings model.
- Store: Persist embeddings and metadata in a vector DB (this repo includes Qdrant helpers).
- Retrieve: Given a user query, run a vector search to fetch top-k chunks.
- Generate: Provide retrieved chunks as context to an LLM prompt to produce grounded answers.

## Architecture Diagram (high level)

1. Document sources -> chunking (pdf/chunking.py)
2. Chunk -> embeddings (LLM embeddings model)
3. Vectors -> Vector DB (qdrant/)
4. Query -> Retriever -> Top-k chunks
5. LLM + prompt templates (agent/prompts.py) -> final answer

## Prerequisites

- Python 3.10+ (recommended)
- Install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

- Qdrant: either a local instance (Docker) or hosted service. See `qdrant/config.py`.
- API keys / LLM provider credentials: configure in `llm/config.py` or via environment variables as noted in that file.

## Quickstart

1. Prepare environment and install dependencies (see Prerequisites).
2. Configure provider/keys in `llm/config.py`.
3. Index documents (example):

```bash
python -c "from pdf.chunking import chunk_and_index; chunk_and_index('markdown_files/222-rajpur-brochure.md')"
```

Note: Replace the example above with the indexing helper appropriate to your dataset. Check `pdf/chunking.py` and `qdrant/config.py` for concrete functions and configuration.

4. Run the app server (example):

```bash
python app/main.py
```

Or start the frontend (Next.js) in `frontend/` if you want a web UI:

```bash
cd frontend
npm install
npm run dev
```

## Configuration

- `llm/config.py` — configure model endpoints, timeouts, and credentials.
- `qdrant/config.py` — set Qdrant host/port/collection names and indexing parameters.
- Chunking parameters (in `pdf/chunking.py`) — tune `chunk_size` and `overlap` for best retrieval precision.

## How RAG is used in this repo

1. Query received by app.
2. Retriever performs vector search in Qdrant, returning the most relevant chunks with source metadata.
3. Prompt template (see `agent/prompts.py`) combines user query and retrieved chunks into a system/instruction context.
4. LLM generates the final response using the context; optional post-processing or citation formatting is applied.

## Tips & Best Practices

- Chunk size: 500–1000 tokens (or ~300–800 words) with overlap 10–30% is a common starting point.
- Quality of embeddings heavily affects retrieval accuracy—choose a suitable embeddings model for your domain.
- Keep metadata (source file, chunk id, original offsets) so you can cite results.
- If answers hallucinate, reduce context, increase retrieval k, or add reranking/filters.

## Troubleshooting

- No results: verify embeddings were created and uploaded to Qdrant; check collection name and vector dimension.
- Slow search: use qdrant indexing settings or limit search to specific metadata-scoped collections.
- Incorrect answers: confirm prompt template includes retrieved chunks and that the model is instructed to cite sources.

## Security & Privacy

- When ingesting private documents, ensure you comply with data handling policies and remove sensitive information before indexing.
- Rotate API keys and store them in environment variables or a secrets manager — do not commit keys to git.

## Extending this project

- Add new document loaders/parsers in `pdf/` or a new `loaders/` module.
- Plug alternative vector DBs by abstracting the `qdrant/` calls behind a small adapter layer.
- Experiment with prompt templates and reranking to improve answer fidelity.

## Useful files

- `pdf/chunking.py` — chunking pipeline
- `qdrant/config.py` — vector DB config and helpers
- `llm/config.py` — LLM and embeddings configuration
- `agent/prompts.py` — prompt templates
- `app/main.py` — example app entrypoint

## Contributing

Contributions are welcome. Please open issues or pull requests and follow the repository's coding/contribution conventions.

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.
