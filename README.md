# 📄 Conversational RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload one or multiple PDF documents, ask questions about their content, and compare documents using natural language.

Built with **LangChain**, **ChromaDB**, **Hugging Face Embeddings**, **Groq Llama**, and **Streamlit**.

---

## 🚀 Features

- 📂 Upload one or multiple PDF documents
- 💬 Ask questions about uploaded documents
- 🔍 Retrieve relevant document chunks using semantic search
- 🤖 Generate accurate answers with Groq Llama
- 📊 Compare multiple papers and identify common concepts
- ⚡ Interactive Streamlit interface

---

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- ChromaDB
- Hugging Face Embeddings
- Groq API (Llama 3)
- PyPDF

---

## 📁 Project Structure

```text
├── app.py
├── requirements.txt
├── .env
├── README.md
├── utils.py
└── ...
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/your-username/rag-conversational-chatbot.git
cd rag-conversational-chatbot
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate it

Windows

```bash
.venv\Scripts\activate
```

Mac/Linux

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_huggingface_token
```

---

## ▶️ Run the application

```bash
streamlit run app.py
```

---

## 📖 Example Questions

- What is this paper about?
- Summarize the uploaded paper.
- What are the papers about?
- Compare the uploaded papers.
- What concepts do both papers have in common?
- What are the main differences between the papers?

---

## 📸 Demo

Add screenshots or a GIF of your application here after deployment.

---

## 🎯 Future Improvements

- Chat history
- Source citations
- Support for Word and TXT documents
- Conversation memory
- Multiple LLM support
- Hybrid Retrieval (BM25 + Vector Search)

---

## 👤 Author

**Tarek Adel**

LinkedIn: www.linkedin.com/in/tarek-adell

GitHub: https://github.com/TarekAdel1
