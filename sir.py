from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
import os
from dotenv import load_dotenv
import numpy as np
import torch
load_dotenv()
if os.getenv("HF_TOKEN") and not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HF_TOKEN")

llm = ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id="meta-llama/Llama-3.1-8B-Instruct"
    )
)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
text_to_embed = "This is just simple text."
query_result = embeddings.embed_query(text_to_embed)
print(len(query_result))
print(query_result[:5])
prompt = ChatPromptTemplate.from_messages([
    ("system","use the retrieved context to answer the user."),
    ("human","{question}\n\nContext:\n{context}")
])
chain = prompt | llm
print(chain)
documents_ce = [
    "Christmas Eve is celebrated on December 24th, marking the night before Christmas Day.",
    "Families gather to enjoy festive meals, share gifts, and celebrate togetherness.",
    "The evening is often filled with traditions like midnight mass, carols, and warm holiday lights."
]
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

docs = [Document(page_content=t) for t in documents_ce]
splitter = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=20,
    separators=["\n\n", "\n", " ", ""]
)
chunks = splitter.split_documents(docs)
chunk_texts = [c.page_content for c in chunks]
doc_vectors = embeddings.embed_documents(chunk_texts)
doc_mat = np.array(doc_vectors, dtype="float32") 
doc_norms = np.linalg.norm(doc_mat, axis=1, keepdims=True) + 1e-12
doc_mat_normed = doc_mat / doc_norms           
question = "What is the significance of Christmas Eve?"
q_vec = np.array(embeddings.embed_query(question), dtype="float32")  # (d,)
q_vec_normed = q_vec / (np.linalg.norm(q_vec) + 1e-12)               # (d,)
sims = doc_mat_normed @ q_vec_normed
k = 3
topk_idx = sims.argsort()[-k:][::-1]
topk_scores = sims[topk_idx]
topk_chunks = [chunk_texts[i] for i in topk_idx]
print("Top-k indices:", topk_idx.tolist())
print("Top-k scores:", topk_scores.tolist())
print("Top-k chunks:")
for i, (t, s) in enumerate(zip(topk_chunks, topk_scores)):
    print(f"\n[{i+1}] score={s:.4f}\n{t}")
context = "\n\n".join(topk_chunks)
resp = chain.invoke({
    "question": question,
    "context": context
})
print("\n=== Answer ===")
print(getattr(resp, "content", resp))