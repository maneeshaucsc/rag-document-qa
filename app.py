import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_anthropic import ChatAnthropic
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

load_dotenv()

st.title("Document Q&A")
st.write("Upload a PDF and ask questions about it.")

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def ingest_pdf(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(pages)

    embeddings = get_embeddings()
    db = Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")

    os.unlink(tmp_path)
    return db, len(pages), len(chunks)

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with st.spinner("Reading and indexing your document..."):
        db, num_pages, num_chunks = ingest_pdf(uploaded_file.read())
    st.success(f"Ready — {num_pages} pages, {num_chunks} chunks indexed.")

    llm = ChatAnthropic(model="claude-haiku-4-5-20251001")
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever(search_kwargs={"k": 3})
    )

    question = st.text_input("Ask a question about your document:")

    if question:
        with st.spinner("Thinking..."):
            answer = qa.invoke({"query": question})
        st.write("**Answer:**")
        st.write(answer["result"])
