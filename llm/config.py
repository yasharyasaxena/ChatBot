import os
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_qdrant.fastembed_sparse import FastEmbedSparse

OLLAMA_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "qwen2.5:3b")
GEMINI = os.getenv("GEMINI", "false").lower() == "true"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize LLM
if GEMINI and GEMINI_API_KEY:
    GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
else:
    llm = ChatOllama(model=OLLAMA_MODEL_NAME, temperature=0)

# Dense embeddings for semantic understanding
dense_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

# Sparse embeddings for keyword matching
sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")