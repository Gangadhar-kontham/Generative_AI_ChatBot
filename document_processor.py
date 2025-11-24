import os
import streamlit as st
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config.config import Config

class DocumentProcessor:
    @staticmethod
    def load_documents():
        folder_path = Config.DOCUMENTS_FOLDER
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            st.warning(f"Created folder: {folder_path}. Please upload your PDFs there.")
            return []

        loader = PyPDFDirectoryLoader(folder_path)
        try:
            documents = loader.load()
            st.success(f"Loaded {len(documents)} documents")
            return documents[:Config.MAX_DOCS]
        except Exception as e:
            st.error(f"Error loading documents: {str(e)}")
            return []

    @staticmethod
    def split_documents(documents):
        if not documents:
            st.warning("No documents to split")
            return []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )
        try:
            chunks = splitter.split_documents(documents)
            st.info(f"Split documents into {len(chunks)} chunks")
            return chunks
        except Exception as e:
            st.error(f"Error splitting documents: {str(e)}")
            return []

    @staticmethod
    def process_documents():
        docs = DocumentProcessor.load_documents()
        chunks = DocumentProcessor.split_documents(docs)
        return chunks
