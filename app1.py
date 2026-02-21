import os
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS

from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

# -------------------------------
# Environment setup
# -------------------------------
load_dotenv()
NVIDIA_API_KEY=os.getenv("NVIDIA_API_KEY")
# -------------------------------
# Streamlit page config
# -------------------------------
st.set_page_config(page_title="NVIDIA NIM RAG Demo", layout="wide")
st.title("NVIDIA NIM – Document Q&A (RAG)")

# -------------------------------
# Session state initialization
# -------------------------------
if "vectors" not in st.session_state:
    st.session_state.vectors = None

# -------------------------------
# Vector embedding function
# -------------------------------
def vector_embedding():
    if st.session_state.vectors is None:
        with st.spinner("Embedding documents..."):

            embeddings = NVIDIAEmbeddings()

            loader = PyPDFDirectoryLoader("./us_census")
            docs = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=700,
                chunk_overlap=50
            )

            split_docs = text_splitter.split_documents(docs[:30])

            st.session_state.vectors = FAISS.from_documents(
                split_docs,
                embeddings
            )

        st.success(" Vector store created successfully!")

# -------------------------------
# LLM + Prompt
# -------------------------------
llm = ChatNVIDIA(model="meta/llama3-70b-instruct")

prompt = ChatPromptTemplate.from_template(
    """
Answer the question using ONLY the provided context.
Be precise and factual.

<context>
{context}
</context>

Question:
{input}
"""
)

# -------------------------------
# UI Controls
# -------------------------------
question = st.text_input("Ask a question about the documents")

if st.button("Create / Load Document Embeddings"):
    vector_embedding()

# -------------------------------
# Retrieval + Answering
# -------------------------------
if question:
    if st.session_state.vectors is None:
        st.warning(" Please create document embeddings first.")
        st.stop()

    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = st.session_state.vectors.as_retriever()

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    start = time.process_time()
    response = retrieval_chain.invoke({"input": question})
    elapsed = time.process_time() - start

    st.subheader("Answer")
    st.write(response["answer"])
    st.caption(f"⏱ Response time: {elapsed:.2f} seconds")

    with st.expander("Retrieved Context"):
        for i, doc in enumerate(response["context"], 1):
            st.markdown(f"**Chunk {i}:**")
            st.write(doc.page_content)
            st.divider()
