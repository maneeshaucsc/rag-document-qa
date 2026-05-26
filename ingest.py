from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

  # Step 1 — Load the PDF
print("Loading PDF...")
loader = PyPDFLoader("docs/sample.pdf")
pages = loader.load()
print(f"Loaded {len(pages)} pages")

  # Step 2 — Cut into chunks
print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(pages)
print(f"Created {len(chunks)} chunks")

  # Step 3 — Turn chunks into embeddings and store in ChromaDB
print("Creating embeddings and storing in ChromaDB...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")
print("Done! Your document is stored and ready to query.")