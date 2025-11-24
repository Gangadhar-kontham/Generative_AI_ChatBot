import streamlit as st
import time
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from config.config import Config
from models.llm import LLMManager
from models.embeddings import EmbeddingManager
from utils.document_processor import DocumentProcessor
from utils.vector_store import VectorStore
from utils.response_formatter import ResponseFormatter

st.set_page_config(page_title=Config.PAGE_TITLE, layout=Config.LAYOUT, initial_sidebar_state=Config.INITIAL_SIDEBAR_STATE)

def main():
    st.sidebar.title("Configuration")
    llm_provider = st.sidebar.selectbox("Select LLM Provider", ["Groq", "OpenAI", "Gemini"])
    embedding_provider = st.sidebar.selectbox("Select Embeddings", ["HuggingFace", "OpenAI", "Ollama"])
    num_docs = st.sidebar.slider("Number of documents to retrieve", 1, 10, 4)
    mode = ResponseFormatter.display_mode_selector()

    st.title("🤖 NeoStats RAG Chatbot")

    llm = LLMManager.get_llm_by_provider(llm_provider)
    embeddings = EmbeddingManager.get_embeddings(embedding_provider)
    
    if llm is None or embeddings is None:
        st.error("LLM or Embeddings initialization failed. Check API keys.")
        return

    with st.spinner("Loading and processing documents..."):
        documents = DocumentProcessor.process_documents()

    if not documents:
        st.warning(f"No documents found in '{Config.DOCUMENTS_FOLDER}'. Please upload PDFs there.")
        return

    vector_store = VectorStore.create_vector_store(documents, embeddings)
    if vector_store is None:
        st.error("Failed to create vector store.")
        return

    retriever = VectorStore.get_retriever(vector_store, k=num_docs)
    if retriever is None:
        st.error("Failed to create retriever.")
        return

    query = st.text_input("Ask your question here:")

    if query:
        with st.spinner("Searching..."):
            prompt = ResponseFormatter.get_prompt(mode)

            document_chain = create_stuff_documents_chain(llm, prompt)
            retrieval_chain = create_retrieval_chain(retriever, document_chain)

            start = time.time()
            result = retrieval_chain.invoke({"input": query})
            end = time.time()
            answer = result.get("answer", "")
            context = result.get("context", [])

        st.markdown("### Answer:")
        st.write(ResponseFormatter.format_response(answer, mode))
        st.markdown(f"⏱️ Response time: {end - start:.2f} seconds")
        st.markdown(f"📚 Documents used: {len(context)}")

        if st.checkbox("Show context documents"):
            for i, doc in enumerate(context):
                with st.expander(f"Document {i + 1}"):
                    st.write(doc.page_content)
                    st.caption(doc.metadata.get("source", "Unknown source"))

if __name__ == "__main__":
    main()
