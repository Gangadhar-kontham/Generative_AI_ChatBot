import streamlit as st
from langchain_core.prompts import ChatPromptTemplate

class ResponseFormatter:
    @staticmethod
    def get_concise_prompt():
        template = """
You are a helpful AI assistant. Answer questions concisely and directly.

Context:
{context}

Question:
{input}

Answer concisely:
"""
        return ChatPromptTemplate.from_template(template)

    @staticmethod
    def get_detailed_prompt():
        template = """
You are a detailed AI assistant. Provide comprehensive answers with explanation.

Context:
{context}

Question:
{input}

Answer in detail:
"""
        return ChatPromptTemplate.from_template(template)

    @staticmethod
    def get_prompt(mode="concise"):
        if mode.lower() == "detailed":
            return ResponseFormatter.get_detailed_prompt()
        return ResponseFormatter.get_concise_prompt()

    @staticmethod
    def display_mode_selector():
        return st.radio("Select Response Mode", options=["Concise", "Detailed"], horizontal=True, index=0)

    @staticmethod
    def format_response(response, mode="concise"):
        if mode.lower() == "concise":
            return response.strip().split("\n")[0]
        return response
