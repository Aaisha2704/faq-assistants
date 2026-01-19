import streamlit as st
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplateq
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not hf_token:
    st.error("Please set HUGGINGFACEHUB_API_TOKEN in your environment or .env file")
    st.stop()
faq_data = [
    "Problem: Password incorrect\nAnswer: Reset your password using the 'Forgot Password' option.",
    "Problem: Account locked\nAnswer: Contact IT support to unlock your account.",
    "Problem: Unable to login\nAnswer: Check your username and password, or reset credentials.",
    "Problem: Slow internet\nAnswer: Restart your router or contact your ISP.",
    "Problem: Email not sending\nAnswer: Verify SMTP settings or check your internet connection.",
    "Problem: Application crash\nAnswer: Update the app or reinstall it.",
    "Problem: Printer not working\nAnswer: Check connections, restart printer, or reinstall drivers.",
    "Problem: File not opening\nAnswer: Ensure correct application is installed, or repair the file.",
    "Problem: System update failed\nAnswer: Restart and retry, or free up disk space.",
    "Problem: Cannot access shared drive\nAnswer: Verify network connection and permissions."
]
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_texts(faq_data, embeddings)
retriever = db.as_retriever()
llm = ChatHuggingFace(
    llm=HuggingFaceEndpoint(
        repo_id="openai/gpt-oss-20b",
        huggingfacehub_api_token=hf_token
    )
)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful IT assistant. Use the retrieved FAQ context to answer."),
    ("human", "{question}\n\nContext:\n{context}")
])

def rag_answer(query: str) -> str:
    docs = retriever.invoke(query)
    context = "\n".join([d.page_content for d in docs])
    response = (prompt | llm).invoke({"question": query, "context": context})
    return response.content
st.title("💻 IT Helpdesk RAG Assistant")

query = st.text_input("Ask your IT problem (e.g., 'password issue'):")

if query:
    answer = rag_answer(query)
    st.write("### Answer")
    st.write(answer)
