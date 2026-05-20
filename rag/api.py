from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import Ollama
from langchain.prompts import PromptTemplate
import logging

# Setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app = FastAPI(title="DevOPs Docs Q&A", version="1.0.0")

# Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
PERSIST_DIR = "./chroma_db"
LLM_MODEL = "llama3"
LLM_BASE_URL = "http://localhost:11434"
K_RETRIEVAL = 3 

# Load at startup (singleton pattern)
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
vector_db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
llm = Ollama(model = LLM_MODEL, base_url=LLM_BASE_URL)

PROMPT_TEMPLATE = """
You are a DevOps expert assistant. Answer the user's question using ONLY the provided context.
If the context doesn't contain the answer, say "I don't have enough information to answer that."

Context: 
{context}

Question: {question}

Answer:
"""
prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])

# RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm = llm,
    chain_type = "stuff",
    retriever = vector_db.as_retriever(search_kwargs={"k": K_RETRIEVAL}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt}
)

# Request/Response schemas
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=500, description="The user's question")
    include_sources: bool = Field(default=False, description="Include the retrieved doc snippets in response")

class QueryResponse(BaseModel):
    answer: str
    sources: list[str] | None = None
    model_used: str
    retrieval_k: int 

@app.post("/ask", response_model=QueryResponse)