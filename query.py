from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_anthropic import ChatAnthropic
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

load_dotenv()

# Load the ChromaDB we built in ingest.py
print("Loading database...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

# Connect Claude
llm = ChatAnthropic(model="claude-haiku-4-5-20251001")

# Build the RAG chain — retriever finds chunks, Claude reads them and answers
qa = RetrievalQA.from_chain_type(
      llm=llm,
      chain_type="stuff",
      retriever=db.as_retriever(search_kwargs={"k": 3})
)

# Ask a question
question = "What is this document about?"
print(f"\nQuestion: {question}")
print("Thinking...")

answer = qa.invoke({"query": question})
print(f"\nAnswer: {answer['result']}")