import os
from pdf.retrieval_config import INDEX
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_qdrant.fastembed_sparse import FastEmbedSparse

OLLAMA_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "qwen2.5:3b")
GEMINI = os.getenv("GEMINI", "false").lower() == "true"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ = os.getenv("GROQ", "false").lower() == "true"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize LLM
if GEMINI and GEMINI_API_KEY:
    GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash")
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL_NAME, google_api_key=GEMINI_API_KEY, temperature=0)
elif GROQ and GROQ_API_KEY:
    GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
    GROQ_UTILITY_MODEL_NAME = os.getenv("GROQ_UTILITY_MODEL_NAME", "llama-3.1-8b-instant")
    llm = ChatGroq(model=GROQ_MODEL_NAME, temperature=0)
    utility_llm = ChatGroq(model=GROQ_UTILITY_MODEL_NAME, temperature=0)
else:
    llm = ChatOllama(model=OLLAMA_MODEL_NAME, temperature=0)

# Dense embeddings for semantic understanding
dense_embeddings = HuggingFaceEmbeddings(model_name=INDEX.dense_model)

# Sparse embeddings for keyword matching
sparse_embeddings = FastEmbedSparse(model_name=INDEX.sparse_model)

if __name__ == "__main__":
    llm_response = llm.invoke("What is the capital of France?")
    print(f"LLM Response: {llm_response.content}")
