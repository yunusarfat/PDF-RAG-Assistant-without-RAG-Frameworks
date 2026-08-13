# 📚 PDF RAG Assistant

A lightweight Retrieval-Augmented Generation (RAG) system that allows users to upload a PDF and ask questions about its content.

The system retrieves the most relevant document chunks using vector similarity search with FAISS and uses Google's Gemini API to generate answers based only on the retrieved context.

Built without LangChain, LlamaIndex, or other RAG frameworks.

---

## 🚀 Demo

🔗 Live Demo: [https://pdf-rag-assistant-ai.streamlit.app]

---

## ✨ Features

- 📄 Upload PDF documents
- 🔤 Extract text using `pypdf`
- 🧹 Clean extracted text
- ✂️ Chunk documents with overlap
- 🧠 Generate embeddings using Sentence Transformers
- 🔎 Semantic similarity search using FAISS
- 🎯 Configurable Top-K retrieval
- 📊 Similarity threshold filtering
- 📑 Track page numbers
- 🏷️ Store chunk metadata
- 🤖 Generate answers using Gemini API
- 📚 Display source citations
- 💬 Interactive Streamlit interface
- 🔍 View retrieved chunks and similarity scores

---

## 🏗️ Architecture

```text
                    PDF
                     │
                     ▼
              Extract Text
                  pypdf
                     │
                     ▼
                Clean Text
                     │
                     ▼
                  Chunk
                     │
                     ▼
              Add Metadata
           (page + chunk ID)
                     │
                     ▼
             Sentence Transformer
                     │
                     ▼
                Embeddings
                     │
                     ▼
                   FAISS
                     │
                     │
       ┌─────────────┴─────────────┐
       │                           │
       ▼                           ▼
  User Question              Stored Vectors
       │
       ▼
 Query Embedding
       │
       ▼
 Similarity Search
       │
       ▼
    Top-K Chunks
       │
       ▼
 Similarity Threshold
       │
       ▼
 Context Construction
       │
       ▼
    Gemini API
       │
       ▼
     Answer
       │
       ▼
 Source Citations
