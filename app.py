import streamlit as st
import os
import requests
from dotenv import load_dotenv

from ingestion import load_pdfs, clean_documents, chunk_documents
from vector_store import create_vector_store
from retriever import retrieve_documents


# ----------------------
# Load API Key
# ----------------------

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")


# ----------------------
# Streamlit UI
# ----------------------

st.set_page_config(page_title="Hybrid RAG System", layout="wide")

st.title("🧠 Hybrid Multi-Document RAG System (Gemini Powered)")
st.write("Upload PDFs and ask questions from them.")
st.sidebar.title("RAG Pipeline")

st.sidebar.write("""
1. Upload PDF  
2. Chunk Documents  
3. Create Embeddings  
4. FAISS Vector Search  
5. Gemini LLM Answer
""")


# ----------------------
# Chat History
# ----------------------

if "history" not in st.session_state:
    st.session_state.history = []


# ----------------------
# Upload PDFs
# ----------------------

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type="pdf",
    accept_multiple_files=True
)

vector_store = None

if uploaded_files:

    docs = load_pdfs(uploaded_files)

    docs = clean_documents(docs)

    chunks = chunk_documents(docs)

    vector_store = create_vector_store(chunks)

    st.success("✅ Documents processed successfully!")


# ----------------------
# Ask Question
# ----------------------

query = st.text_input("Ask a question:")


if query and vector_store:

    retrieved_docs = retrieve_documents(query, vector_store)

    context = "\n".join([doc.page_content for doc in retrieved_docs])

    prompt = f"""
Use the following context to answer the question.

Context:
{context}

Question:
{query}

Answer clearly.
"""


    # ----------------------
    # Gemini API Call
    # ----------------------

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={API_KEY}"

    data = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ]
    }

    response = requests.post(url, json=data)

    result = response.json()


    # ----------------------
    # Safe Response Handling
    # ----------------------

    if "candidates" in result:
        answer = result["candidates"][0]["content"]["parts"][0]["text"]
    elif "error" in result:
        answer = result["error"]["message"]
    else:
        answer = str(result)


    # ----------------------
    # Show Answer
    # ----------------------

    st.subheader("📌 Answer")
    st.write(answer)


    # ----------------------
    # Show Sources
    # ----------------------

    st.subheader("📚 Sources")

    for i, doc in enumerate(retrieved_docs):

        with st.expander(f"Source {i+1}"):

            st.write(doc.page_content)


    # ----------------------
    # Save Chat History
    # ----------------------

    st.session_state.history.append((query, answer))


# ----------------------
# Chat History Display
# ----------------------

if st.session_state.history:

    st.subheader("💬 Chat History")

    for q, a in st.session_state.history:

        st.markdown(f"**You:** {q}")
        st.markdown(f"**AI:** {a}")