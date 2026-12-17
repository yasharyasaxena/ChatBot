import os
from pdf.retrieval_config import INDEX
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_qdrant.fastembed_sparse import FastEmbedSparse


def _enabled(provider: str) -> bool:
    enabled = os.getenv(provider, "").lower() == "true"
    return enabled and bool(os.getenv(f"{provider}_API_KEY"))


if _enabled("GEMINI"):
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash"),
        google_api_key=os.environ["GEMINI_API_KEY"],
        temperature=0,
    )
    utility_llm = llm
elif _enabled("GROQ"):
    retries = int(os.getenv("GROQ_MAX_RETRIES", "2"))
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-120b"),
        max_retries=retries,
        temperature=0,
    )
    utility_llm = ChatGroq(
        model=os.getenv("GROQ_UTILITY_MODEL_NAME", "openai/gpt-oss-20b"),
        max_retries=retries,
        temperature=0,
    )
else:
    llm = ChatOllama(
        model=os.getenv("LLM_MODEL_NAME", "qwen3.5:4b"),
        temperature=0,
        reasoning=False,
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "16384")),
    )
    utility_llm = llm

# Dense embeddings for semantic understanding
dense_embeddings = HuggingFaceEmbeddings(model_name=INDEX.dense_model)

# Sparse embeddings for keyword matching
sparse_embeddings = FastEmbedSparse(model_name=INDEX.sparse_model)

if __name__ == "__main__":
    llm_response = llm.invoke("What is the capital of France?")
    print(f"LLM Response: {llm_response.content}")
