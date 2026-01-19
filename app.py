import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

# -----------------------------
# Load the FAQ PDF
# -----------------------------
loader = PyPDFLoader("faq.pdf")
docs = loader.load()

# -----------------------------
# Split into individual FAQ entries
# -----------------------------
faq_entries = []
for d in docs:
    text = d.page_content
    # break into chunks whenever "Problem:" appears
    parts = text.split("Problem:")
    for part in parts:
        if part.strip():
            faq_entries.append("Problem:" + part.strip())

faq_docs = [Document(page_content=entry) for entry in faq_entries]

# -----------------------------
# Embeddings + FAISS
# -----------------------------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_documents(faq_docs, embeddings)
retriever = db.as_retriever()

# -----------------------------
# Query function
# -----------------------------
def get_answer(query: str) -> str:
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant answer found in FAQ."
    text = docs[0].page_content
    # Extract only the answer line
    for line in text.splitlines():
        if line.strip().lower().startswith("answer:"):
            return line.replace("Answer:", "").strip()
    return text

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="💻 IT Assistant", page_icon="📄", layout="centered")

st.title("💻 IT Assistant (Ready to Help You)")
st.markdown("Ask your IT problem below and get the exact answer from the FAQ knowledge base.")

query = st.text_input("🔍 Enter your IT problem:")

if query:
    answer = get_answer(query)
    st.success(f"✅ Answer: {answer}")
