# Document Q&A — RAG Application

A Retrieval-Augmented Generation (RAG) application that lets you upload any PDF and ask questions about it in plain English. Built with LangChain, ChromaDB, and Anthropic Claude.

## How it works

1. **Upload** a PDF via the browser UI
2. **Ingest** — the document is split into chunks and stored as vector embeddings in ChromaDB
3. **Retrieve** — when you ask a question, the system finds the most relevant chunks using semantic search
4. **Generate** — the relevant chunks are sent to Claude along with your question, and Claude returns a grounded answer

## Tech Stack

- **LangChain** — document loading, chunking, retrieval chain
- **ChromaDB** — local vector database for storing embeddings
- **HuggingFace sentence-transformers** — `all-MiniLM-L6-v2` for generating embeddings
- **Anthropic Claude** (`claude-haiku-4-5-20251001`) — LLM for answer generation
- **Streamlit** — browser UI

## Setup

1. Clone the repo
2. Install dependencies:
   ```bash
   pip install langchain langchain-anthropic langchain-community chromadb streamlit pypdf python-dotenv sentence-transformers
   ```
3. Create a `.env` file with your Anthropic API key:
   ```
   ANTHROPIC_API_KEY=your-key-here
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```

## Usage

- Open the app in your browser
- Upload any PDF using the file uploader
- Wait a few seconds for the document to be indexed
- Type your question and get an answer grounded in your document
