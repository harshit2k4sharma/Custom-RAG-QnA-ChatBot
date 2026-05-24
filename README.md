# 📚 RAG-QnA Chatbot

An enterprise-grade, highly performant document Q&A system optimized for searching and querying a corpus of internal documents (PDFs, Word files, and Confluence text pages). 

Powered by **100% Free Local Hugging Face Embeddings** and the advanced **Mistral AI LLM (`mistral-medium-3-5`)**, it fuses sparse keyword matching with dense semantic vector lookups to provide highly accurate, cited answers at zero embedding cost.

---

## ✨ Features

- 💸 **Cost-Free Local Embeddings**: Generates document embeddings 100% offline and locally using Hugging Face's `sentence-transformers/all-MiniLM-L6-v2`, saving API costs and ensuring enterprise data security.
- 🔍 **Hybrid Ensemble Retrieval**: Combines **BM25 Sparse Retrieval** (for exact keyword/acronym matches) with **Chroma Vector Search** (for conceptual semantic matches) using a weighted ensemble retriever (`0.6` dense / `0.4` sparse).
- 📂 **Multi-Format Document Support**: Seamlessly processes PDF files, Word Documents (`.docx`), and standard plain text/markdown pages (`.txt`, `.md`, `.html`).
- ✍️ **Context-Aware Synthesis & Footnote Citations**: Instructs the Mistral model to synthesize fragmented info across multiple documents, citing specific claims with bracketed reference tags corresponding to the retrieved sources cataloged below the response.
- 🛡️ **Robust File-Lock Management**: Safely clears database collections inside Windows environments without triggering OS file-lock permission crashes (`WinError 32`).

---

## 🛠️ Tech Stack

- **Framework**: Python 3.12, Streamlit
- **Orchestration**: LangChain, LangChain Classic
- **Vector Database**: Chroma DB
- **Local Embedding Engine**: Hugging Face (sentence-transformers)
- **Large Language Model**: Mistral AI (`mistral-medium-3-5` via API)
- **Document Extractors**: PyPDF, docx2txt, Beautiful Soup 4

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/harshit2k4sharma/Custom-RAG-QnA-ChatBot.git
cd Custom-RAG-QnA-ChatBot
```

### 2. Install Dependencies
Make sure you have active internet connection to download the lightweight local embedding model on first start.
```bash
pip install -r requirements.txt
```

### 3. Setup Environment Variables
Create a file named `.env` in the root folder of the project:
```env
MISTRAL_API_KEY=your_mistral_api_key_here
```

### 4. Run the Application
Start the Streamlit local web server:
```bash
streamlit run app.py
```

---

## 💡 How it Works

1. **Document Loading**: The system extracts raw text and metadata (source filename and pages) from uploaded files.
2. **Text Chunking**: Documents are split into semantic chunks of 1000 characters with a 200-character overlap.
3. **Local Embedding**: Chunks are processed locally on CPU or GPU using Hugging Face's sentence transformer model to generate dense representations.
4. **Hybrid Searching**:
   - The user query is vectorized to do a semantic similarity lookup in Chroma DB.
   - The query is matched against raw text using BM25 BM-relevance rankings.
   - Outputs are combined and deduplicated.
5. **Synthesis**: Mistral LLM receives the sorted context, synthesizes a cited answer, and footnotes are displayed interactively.
