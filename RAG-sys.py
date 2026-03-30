import streamlit as st
import os

# 🔕 Clean logs
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

from dotenv import load_dotenv
load_dotenv()

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_community.retrievers import BM25Retriever

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ---------------- SESSION INIT ----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "retrievers" not in st.session_state:
    st.session_state.retrievers = None

# ---------------- UI ----------------
st.title("📄 Hybrid RAG Chatbot (FAISS + BM25)")

# 🔄 Reset
if st.button("🔄 Reset Knowledge Base"):
    st.cache_resource.clear()
    st.session_state.chat_history = []
    st.session_state.retrievers = None
    st.success("Reset successful!")

# ---------------- FILE UPLOAD ----------------
uploaded_files = st.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

# ---------------- HYBRID RETRIEVER ----------------
@st.cache_resource
def create_hybrid_retriever(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(docs)

    # -------- VECTOR --------
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"}  # change to cpu if needed
    )

    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # -------- BM25 --------
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3

    return vector_retriever, bm25_retriever


# ---------------- HYBRID SEARCH ----------------
def hybrid_search(query, vector_retriever, bm25_retriever):
    vector_docs = vector_retriever.invoke(query)
    bm25_docs = bm25_retriever.invoke(query)

    combined = vector_docs + bm25_docs

    # remove duplicates
    unique_docs = list({doc.page_content: doc for doc in combined}.values())

    return unique_docs[:4]


# ---------------- LOAD DOCS ----------------
if uploaded_files and st.session_state.retrievers is None:
    all_docs = []

    for file in uploaded_files:
        with open(file.name, "wb") as f:
            f.write(file.read())

        loader = PyPDFLoader(file.name)
        docs = loader.load()
        all_docs.extend(docs)

    st.session_state.retrievers = create_hybrid_retriever(all_docs)


# ---------------- LLM SETUP ----------------
model = ChatOllama(
    model="llama3.2:1b",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Use context: {context}\nChat: {chat_history}"),
    ("human", "{input}")
])

qa_chain = create_stuff_documents_chain(model, prompt)


# ---------------- CUSTOM CHAIN ----------------
def custom_chain(query, chat_history):
    vector_retriever, bm25_retriever = st.session_state.retrievers

    docs = hybrid_search(query, vector_retriever, bm25_retriever)

    return qa_chain.invoke({
        "input": query,
        "context": docs,
        "chat_history": chat_history
    })


# ---------------- CHAT ----------------
query = st.chat_input("Ask something...")

if query:
    if st.session_state.retrievers is None:
        st.warning("⚠️ Upload PDFs first")
        st.stop()

    # Show user message
    with st.chat_message("user"):
        st.write(query)

    # Assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("⏳ Thinking...")

        history_text = "\n".join(
            [f"User: {c['user']}\nAI: {c['bot']}" for c in st.session_state.chat_history]
        )

        result = custom_chain(query, history_text)

        answer = result["output_text"] if "output_text" in result else result

        # streaming effect
        full_text = ""
        for word in answer.split():
            full_text += word + " "
            message_placeholder.markdown(full_text)

        st.session_state.chat_history.append({
            "user": query,
            "bot": answer
        })


# ---------------- DISPLAY HISTORY ----------------
for i, chat in enumerate(st.session_state.chat_history):
    col1, col2 = st.columns([0.9, 0.1])

    with col1:
        with st.chat_message("user"):
            st.write(chat["user"])

        with st.chat_message("assistant"):
            st.write(chat["bot"])

    with col2:
        if st.button("🗑️", key=f"delete_{i}"):
            st.session_state.chat_history.pop(i)
            st.rerun()