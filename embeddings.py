import streamlit as st
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.embeddings import OllamaEmbeddings
from config.config import Config

class EmbeddingManager:
    @staticmethod
    def get_embeddings(provider="huggingface"):
        provider = provider.lower()
        try:
            if provider == "openai":
                st.info("Using OpenAI Embeddings")
                return OpenAIEmbeddings(api_key=Config.OPENAI_API_KEY)
            elif provider == "ollama":
                st.info("Using Ollama local embeddings")
                return OllamaEmbeddings(model="mistral")
            else:
                st.info("Using default HuggingFace Embeddings")
                return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        except Exception as e:
            st.error(f"Error initializing embeddings: {str(e)}")
            return None
