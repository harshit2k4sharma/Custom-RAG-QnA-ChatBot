import streamlit as st
from dotenv import load_dotenv
import tempfile
import os
import shutil
import pandas as pd

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# Load environment variables
load_dotenv()

# Initialize Streamlit Page Config (Clean and Simple)
st.set_page_config(page_title="RAG-QnA Chatbot")

st.title("📚 RAG-QnA Chatbot")
st.write("Upload documents (PDF, DOCX, TXT) and ask questions from them")

# Cache local Hugging Face embedding model to prevent reloading
@st.cache_resource
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embeddings = get_embedding_model()
DB_DIR = "chroma-db"

# -------------------------------------------------------------
# Document Loader & Splitter
# -------------------------------------------------------------
def load_and_split_file(uploaded_file):
    file_suffix = os.path.splitext(uploaded_file.name)[1].lower()
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_file_path = tmp_file.name

    try:
        if file_suffix == ".pdf":
            loader = PyPDFLoader(tmp_file_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name
        elif file_suffix == ".docx":
            loader = Docx2txtLoader(tmp_file_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name
                doc.metadata["page"] = 1
        elif file_suffix in [".txt", ".md", ".html"]:
            loader = TextLoader(tmp_file_path, encoding="utf-8")
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name
                doc.metadata["page"] = 1
        else:
            docs = []
    finally:
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(docs)

# -------------------------------------------------------------
# Hybrid Retriever Builder
# -------------------------------------------------------------
def get_hybrid_retriever(vectorstore):
    dense_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
    )

    all_chunks_dict = vectorstore.get()
    all_chunks = []
    for i in range(len(all_chunks_dict["ids"])):
        all_chunks.append(
            Document(
                page_content=all_chunks_dict["documents"][i],
                metadata=all_chunks_dict["metadatas"][i]
            )
        )
    
    if all_chunks:
        sparse_retriever = BM25Retriever.from_documents(all_chunks)
        sparse_retriever.k = 4
        
        ensemble_retriever = EnsembleRetriever(
            retrievers=[sparse_retriever, dense_retriever],
            weights=[0.4, 0.6]
        )
        return ensemble_retriever
    return dense_retriever

# -------------------------------------------------------------
# Document Upload UI
# -------------------------------------------------------------
uploaded_files = st.file_uploader(
    "Upload books or documents", 
    type=["pdf", "docx", "txt", "md"], 
    accept_multiple_files=True
)

if uploaded_files:
    st.success(f"{len(uploaded_files)} document(s) uploaded successfully!")
    
    if st.button("Create Vector Database"):
        with st.spinner("Processing documents locally..."):
            all_chunks = []
            for f in uploaded_files:
                chunks = load_and_split_file(f)
                all_chunks.extend(chunks)

            if all_chunks:
                # To prevent file locks on rewrite, delete collection if exists
                if os.path.exists(DB_DIR):
                    try:
                        old_store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
                        old_store.delete_collection()
                    except Exception:
                        pass
                    try:
                        shutil.rmtree(DB_DIR)
                    except Exception:
                        pass

                vectorstore = Chroma.from_documents(
                    documents=all_chunks,
                    embedding=embeddings,
                    persist_directory=DB_DIR
                )
                st.success("Vector database created!")
                st.rerun()
            else:
                st.error("Could not read any text from the uploaded files.")

# -------------------------------------------------------------
# Q&A UI
# -------------------------------------------------------------
if os.path.exists(DB_DIR):
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )

    retriever = get_hybrid_retriever(vectorstore)
    
    # Mistral AI configuration using the requested model
    llm = ChatMistralAI(model="mistral-medium-3-5")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a helpful and highly analytical enterprise AI assistant.
Your task is to answer the user's question using ONLY the provided context snippets.

Requirements:
1. Synthesize information from multiple sources if the answer is spread across different documents or sections.
2. Provide accurate, clear citations. For every fact or claim you state, append a footnote style reference like [Source ID] (e.g. [1]) at the end of the sentence or paragraph, matching the Reference ID from the context.
3. If the context contains only partial information, answer the part that is available and explicitly state what is missing.
4. If the answer cannot be found in the provided context, state: "I could not find the answer in the uploaded documents." Do not try to make up or use external knowledge.

Context:
{context}
"""
        ),
        (
            "human",
            "{question}"
        )
    ])

    st.divider()
    st.subheader("Ask Questions From the Documents")
    query = st.text_input("Enter your question")

    if query:
        with st.spinner("Searching and generating response..."):
            try:
                docs = retriever.invoke(query)
                
                if docs:
                    context = ""
                    sources_list = []
                    
                    for i, doc in enumerate(docs):
                        src = doc.metadata.get("source", "Unknown Source")
                        pg = doc.metadata.get("page", 1)
                        context += f"\n--- [Document ID: {i+1} | Source: {src} | Page: {pg}] ---\n"
                        context += doc.page_content + "\n"
                        sources_list.append((i + 1, src, pg))
                    
                    final_prompt = prompt.invoke({
                        "context": context,
                        "question": query
                    })

                    response = llm.invoke(final_prompt)

                    st.write("### AI Answer")
                    st.write(response.content)

                    # Simpler citations display as requested
                    st.write("### Sources Citations")
                    seen = set()
                    for idx, src, pg in sources_list:
                        key = f"{src}_{pg}"
                        if key not in seen:
                            st.write(f"**[{idx}]** {src} (Page {pg})")
                            seen.add(key)
                else:
                    st.write("No matching documents found.")
            except Exception as e:
                st.error(f"Error calling LLM or retrieving data: {e}")

    # Add a simple Reset button at the bottom to safely clear database
    st.divider()
    if st.button("Reset Vector Database"):
        try:
            # Empty collection in memory/disk to release locks
            vectorstore.delete_collection()
        except Exception:
            pass
        
        try:
            # Remove the physical directory
            shutil.rmtree(DB_DIR)
        except Exception:
            # Ignore Windows file locks since collection is already purged
            pass
            
        st.success("Vector database wiped successfully!")
        st.rerun()