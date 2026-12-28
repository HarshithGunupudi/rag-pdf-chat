# RAG PDF Chat Assistant

A command-line Retrieval-Augmented Generation (RAG) tool that lets you chat with your own PDF notes using **Google Gemini (`gemini-embedding-001` & `gemini-3.5-flash-lite`)** and **ChromaDB**.

## Architecture (5-Step RAG Pipeline)
1. **Load:** Extracts text from PDF files using `pypdf`.
2. **Split:** Breaks text into overlapping chunks (`chunk_size=500`, `overlap=100`) to preserve context across boundaries.
3. **Embed & Store:** Converts chunks into vector embeddings using `gemini-embedding-001` and persists them locally in **ChromaDB**.
4. **Retrieve:** Performs semantic similarity search to fetch the top 3 most relevant chunks (handles typos/synonyms like "pearl" → "Perl").
5. **Generate:** Feeds retrieved context and a strict system prompt (`temperature=0.0`) to `gemini-3.5-flash-lite` to answer questions without hallucinating.

## Tech Stack
- Python 3.x
- `google-genai` (`gemini-embedding-001`, `gemini-3.5-flash-lite`)
- ChromaDB (Persistent Vector Store)
- `pypdf`
- `python-dotenv`

## Setup & Usage
1. Clone the repository and install dependencies:
   ```bash
   git clone [https://github.com/HarshithGunupudi/rag-pdf-chat.git](https://github.com/HarshithGunupudi/rag-pdf-chat.git)
   cd rag-pdf-chat
   pip install google-genai python-dotenv pypdf chromadb
