import os 
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384-dim, fast, good quality
PERSIST_DIR = "./chroma_db"

def load_documents(source_dir: str):
    """Load PDFs, MD, TXT files from a directory"""
    docs = []
    for file in Path(source_dir).rglob("*"):
        if file.suffix == ".pdf":
            docs.extend(PyPDFLoader(str(file)).load())
        elif file.suffix == ".txt":
            docs.extend(TextLoader(str(file)).load())
    print(f"✅ Loaded {len(docs)} documents")
    return docs

def chunk_documents(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split docs into overlapping chunks for better retrieval context"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"✅ Created {len(chunks)} chunks")
    return chunks

def embed_and_store(chunks, persist_directory=PERSIST_DIR, model_name=EMBEDDING_MODEL):
    """Generate embeddings and store in ChromaDB"""
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    # Create or load vector store
    if os.path.exists(persist_directory):
        print(f"📂 Loading existing vector DB from {persist_directory}")
        vector_db = Chroma.from_documents(persist_directory=persist_directory, embedding_function=embeddings)
    else:
        print(f"🆕 Creating new vector DB at {persist_directory}")
        vector_db = Chroma.from_documents(chunks, embeddings, persist_directory=persist_directory)
    
    print(f"✅ Indexed {vector_db._collection.count()} vectors")
    return vector_db

if __name__ == "__main__":
    # Run ingestion pipeline
    docs = load_documents("data/devops-docs")
    chunks = chunk_documents(docs)
    vector_db = embed_and_store(chunks)

    # Quick test retrieval
    query = "How do I roll back a Kubernetes deployment?"
    results = vector_db.similarity_search(query, k=3)
    print(f"\n🔍 Test query: '{query}'")
    for i, doc in enumerate(results, 1):
        print(f"\n[{i}] Score: {doc.metadata.get('score', 'N/A')}")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
        print(f"Content: {doc.page_content[:200]}...")


