import streamlit as st
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from config.config import Config

class LLMManager:
    @staticmethod
    def get_groq_llm():
        if not Config.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is missing")
        return ChatGroq(groq_api_key=Config.GROQ_API_KEY)

    @staticmethod
    def get_openai_llm():
        if not Config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is missing")
        return ChatOpenAI(api_key=Config.OPENAI_API_KEY)

    @staticmethod
    def get_gemini_llm():
        if not Config.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is missing")
        return ChatGoogleGenerativeAI(api_key=Config.GOOGLE_API_KEY)

    @staticmethod
    def get_llm_by_provider(provider="groq"):
        provider = provider.lower()
        try:
            if provider == "groq":
                st.info("Using Groq LLM")
                return LLMManager.get_groq_llm()
            elif provider == "openai":
                st.info("Using OpenAI LLM")
                return LLMManager.get_openai_llm()
            elif provider == "gemini":
                st.info("Using Google Gemini LLM")
                return LLMManager.get_gemini_llm()
            else:
                st.warning(f"Unknown provider '{provider}', defaulting to Groq")
                return LLMManager.get_groq_llm()
        except Exception as e:
            st.error(f"Error initializing LLM: {str(e)}")
            return None
