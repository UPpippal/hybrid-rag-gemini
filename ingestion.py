from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tempfile


# ----------------------
# Load PDFs
# ----------------------

def load_pdfs(uploaded_files):

    documents = []

    for uploaded_file in uploaded_files:

        # create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name

        loader = PyPDFLoader(tmp_path)

        docs = loader.load()

        documents.extend(docs)

    return documents


# ----------------------
# Clean Documents
# ----------------------

def clean_documents(docs):

    cleaned_docs = []

    for doc in docs:

        text = doc.page_content.strip()

        if text:

            doc.page_content = text

            cleaned_docs.append(doc)

    return cleaned_docs


# ----------------------
# Chunk Documents
# ----------------------

def chunk_documents(docs):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(docs)

    return chunks