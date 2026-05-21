from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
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
retriever = vector_db.as_retriever(search_kwargs={"k": K_RETRIEVAL})
llm = Ollama(model=LLM_MODEL, base_url=LLM_BASE_URL)

PROMPT_TEMPLATE = """
You are a DevOps expert assistant. Answer the user's question using ONLY the provided context.
If the context doesn't contain the answer, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:
"""
prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# RAG chain using LCEL
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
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
async def ask(query: QueryRequest):
    """Answer a DevOps question using retrieved documentation"""
    try:
        # Get source documents for optional inclusion
        source_docs = retriever.invoke(query.question)

        # Run RAG chain
        answer = rag_chain.invoke(query.question)

        response = QueryResponse(
            answer=answer.strip(),
            sources=[doc.page_content[:300] + "..." for doc in source_docs] if query.include_sources else None,
            model_used=LLM_MODEL,
            retrieval_k=K_RETRIEVAL
        )

        logger.info(f"Q: {query.question} | A: {response.answer[:100]}...")
        return response

    except Exception as e:
        logger.error(f"Query failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query Processing error: {str(e)}")


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "vector_db_docs": vector_db._collection.count(),
        "llm_model": LLM_MODEL,
        "embedding_model": EMBEDDING_MODEL
    }


@app.get("/stats")
async def stats():
    """Return collection stats for monitoring"""
    collection = vector_db._collection
    metadata = collection.metadata or {}
    return {
        "total_vectors": collection.count(),
        "embedding_model": EMBEDDING_MODEL,
        "collection_name": collection.name,
        "metadata": metadata
    }
