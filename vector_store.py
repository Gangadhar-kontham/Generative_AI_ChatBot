import streamlit as st
from langchain_community.vectorstores import FAISS

class VectorStore:
    @staticmethod
    def create_vector_store(documents, embeddings):
        if not documents or embeddings is None:
            st.warning("Cannot create vector store without documents and embeddings")
            return None
        try:
            vectordb = FAISS.from_documents(documents, embeddings)
            st.success("Vector store created")
            return vectordb
        except Exception as e:
            st.error(f"Error creating vector store: {str(e)}")
            return None

    @staticmethod
    def get_retriever(vector_store, k=4):
        if not vector_store:
            st.error("Vector store not initialized")
            return None
        return vector_store.as_retriever(search_kwargs={"k": k})
