import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    HF_TOKEN = os.getenv("HF_TOKEN")

    DOCUMENTS_FOLDER = "research_papers"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    MAX_DOCS = 50

    PAGE_TITLE = "🤖 NeoStats RAG Chatbot"
    LAYOUT = "wide"
    INITIAL_SIDEBAR_STATE = "expanded"
