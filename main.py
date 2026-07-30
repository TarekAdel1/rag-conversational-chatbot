import os
import tempfile
import uuid
import streamlit as st
from dotenv import load_dotenv

from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="Conversational RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Initialize Embeddings ---
os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


# --- Helper Functions ---
def get_session_history(session: str) -> BaseChatMessageHistory:
    if session not in st.session_state.store:
        st.session_state.store[session] = ChatMessageHistory()
    return st.session_state.store[session]


# --- Session State Initialization ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "store" not in st.session_state:
    st.session_state.store = {}
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

# --- Sidebar: Configuration & Document Ingestion ---
with st.sidebar:
    st.title("⚙️ Configuration")

    # Fetch default key from environment variable (.env)
    default_api_key = os.getenv("GROQ_API_KEY", "")

    api_key = st.text_input(
        "Enter Groq API Key (Optional):",
        value=default_api_key,
        type="password",
        help="Uses the default project key automatically. Override with your own key if desired.",
    )

    st.divider()
    st.subheader("📄 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDF Files", type="pdf", accept_multiple_files=True
    )

    if uploaded_files:
        new_docs = []
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.processed_files:
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=".pdf"
                ) as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                loader = PyPDFLoader(temp_path)
                docs = loader.load()

                # Convert 0-indexed page numbers to 1-indexed human page numbers
                for doc in docs:
                    doc.metadata["source"] = uploaded_file.name
                    doc.metadata["page"] = doc.metadata.get("page", 0) + 1

                new_docs.extend(docs)
                os.remove(temp_path)
                st.session_state.processed_files.add(uploaded_file.name)

        if new_docs:
            with st.spinner("Indexing documents..."):
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000, chunk_overlap=150
                )
                splits = text_splitter.split_documents(new_docs)

                # Inject Document Name and Page Number directly into searchable text
                for split in splits:
                    source_name = split.metadata.get("source", "Unknown Document")
                    page_num = split.metadata.get("page", "N/A")
                    split.page_content = (
                        f"[Document: {source_name} | Page: {page_num}]\n"
                        f"{split.page_content}"
                    )

                if st.session_state.vectorstore is None:
                    st.session_state.vectorstore = Chroma.from_documents(
                        documents=splits, embedding=embeddings
                    )
                else:
                    st.session_state.vectorstore.add_documents(splits)
            st.success(f"Indexed {len(uploaded_files)} file(s) successfully!")

    st.divider()
    
    # Document Scope Selector (Filter search to one specific PDF or All)
    st.subheader("🎯 Search Scope")
    document_names = ["All Documents"] + sorted(list(st.session_state.processed_files))
    selected_doc = st.selectbox(
        "Choose document to search:",
        options=document_names,
        help="Select a specific document to isolate your questions, or search across all uploaded files."
    )

    st.divider()
    with st.expander("Session Info"):
        st.caption(f"Active Session: `{st.session_state.session_id}`")

        if st.button("Reset All Uploaded PDFs", use_container_width=True):
            st.session_state.vectorstore = None
            st.session_state.processed_files = set()
            st.session_state.store.clear()
            st.success("Vector database cleared!")
            st.rerun()

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.store.clear()
            st.rerun()

# --- Main Page Layout ---
st.title("📚 Conversational RAG Assistant")
st.caption("Upload PDFs in the sidebar and chat naturally with their content.")

# Guardrails
if not api_key:
    st.info("👈 Please enter your Groq API Key in the sidebar to start chatting.")
    st.stop()

if st.session_state.vectorstore is None:
    st.info("👈 Please upload at least one PDF file in the sidebar to proceed.")
    st.stop()

# --- Build LCEL Chains ---
llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.1-8b-instant")

# Dynamically configure retrieval filters based on selected search scope
search_kwargs = {"k": 6, "fetch_k": 20}
if selected_doc != "All Documents":
    search_kwargs["filter"] = {"source": selected_doc}

retriever = st.session_state.vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs=search_kwargs,
)

contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)
contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

system_prompt = (
    "You are a helpful assistant for question-answering tasks over uploaded PDF documents. "
    "The user has uploaded PDF files, and the relevant extracts from those files are provided "
    "below in the context. Always treat the provided context as coming directly from the "
    "user's uploaded documents.\n\n"
    "Each context chunk starts with a header like '[Document: filename | Page: X]'. "
    "Use this header information to distinguish between multiple documents and answer questions "
    "about specific pages accurately. "
    "If you don't know the answer based on the context, say that you don't know. "
    "Use four sentences maximum and keep the answer concise.\n\n"
    "{context}"
)
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

# --- Chat Interface Rendering ---
session_history = get_session_history(st.session_state.session_id)

# Render prior conversation history
for message in session_history.messages:
    role = "user" if message.type == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

# Handle new user input
if user_input := st.chat_input("Ask a question about your documents..."):
    # Immediately render the user's question
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate and render the assistant's response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = conversational_rag_chain.invoke(
                    {"input": user_input},
                    config={"configurable": {"session_id": st.session_state.session_id}},
                )
                st.markdown(response["answer"])

                # Expandable citations showing Source PDF + Page Number
                with st.expander("View Retrieved Sources"):
                    for idx, doc in enumerate(response.get("context", [])):
                        source_name = doc.metadata.get("source", "Document")
                        page_num = doc.metadata.get("page", "N/A")
                        st.markdown(
                            f"**Source {idx + 1}:** `{source_name}` *(Page {page_num})*"
                        )
                        st.caption(doc.page_content)

            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "RateLimitError" in error_msg:
                    st.error(
                        "⚠️ **Rate Limit Reached:** Many users are testing the app right now! "
                        "Please wait 60 seconds and try again, or enter your own Groq API key in the sidebar."
                    )
                else:
                    st.error(f"⚠️ An unexpected error occurred: `{error_msg}`")
