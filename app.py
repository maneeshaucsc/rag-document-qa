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

st.set_page_config(page_title="Document Q&A", page_icon="📄")
st.title("📄 Document Q&A")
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

# File uploader
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    # Re-ingest only when a new file is uploaded
    if "last_uploaded" not in st.session_state or st.session_state.last_uploaded != uploaded_file.name:
        with st.spinner("Reading and indexing your document..."):
            db, num_pages, num_chunks = ingest_pdf(uploaded_file.read())
        st.session_state.db = db
        st.session_state.last_uploaded = uploaded_file.name
        st.session_state.chat_history = []
        st.success(f"Ready — {num_pages} pages, {num_chunks} chunks indexed.")

    # Build QA chain
    llm = ChatAnthropic(model="claude-haiku-4-5-20251001")
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=st.session_state.db.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )

    # Show chat history
    for item in st.session_state.chat_history:
        st.write(f"**You:** {item['question']}")
        st.write(f"**Answer:** {item['answer']}")
        with st.expander("Sources used"):
            for i, doc in enumerate(item["sources"]):
                st.markdown(f"**Chunk {i+1}** (page {doc.metadata.get('page', '?') + 1})")
                st.caption(doc.page_content)
        st.divider()

    # Question input
    question = st.text_input("Ask a question about your document:", key="question_input")

    if question:
        with st.spinner("Thinking..."):
            result = qa.invoke({"query": question})

        answer = result["result"]
        sources = result["source_documents"]

        # Save to chat history
        st.session_state.chat_history.append({
            "question": question,
            "answer": answer,
            "sources": sources
        })

        st.write(f"**You:** {question}")
        st.write(f"**Answer:** {answer}")
        with st.expander("Sources used"):
            for i, doc in enumerate(sources):
                st.markdown(f"**Chunk {i+1}** (page {doc.metadata.get('page', '?') + 1})")
                st.caption(doc.page_content)
        st.divider()
