from dotenv import load_dotenv
import os
load_dotenv()
hf_token = os.getenv("HF_TOKEN")
from sentence_transformers import SentenceTransformer
from transformers import GPT2Tokenizer, GPT2LMHeadModel
import torch
import numpy as np
import faiss
import getpass
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
documents = [
    "A Christmas carol is a carol (a song or hymn) on the theme of Christmas.",
    "Traditionally sung at Christmas itself or during the surrounding Christmas and holiday season.",
    "The term noel has sometimes been used, especially for carols of French origin.",
    "Christmas carols may be regarded as a subset of the broader category of Christmas music."
]
documents_for_splitter = [Document(page_content=doc) for doc in documents]
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10,
    separators=["\n\n", "\n", " ", ""]
)
chunks = text_splitter.split_documents(documents_for_splitter)
context = "\n\n".join(chunk.page_content for chunk in chunks)
question = "Why is carol sang on Christmas?"
prompt = ChatPromptTemplate.from_template(
    """You are an assistant that answers questions strictly using the provided context.
    Context: {context}
    Question: {question}
    If the answer is not in the context, say: "I don't know based on the provided context."
    """
)
llm = ChatHuggingFace(
    llm=HuggingFaceEndpoint(
        repo_id="openai/gpt-oss-20b",
        huggingfacehub_api_token=hf_token 
    )
)
chain = prompt | llm

response = chain.invoke({
    "context": context,
    "question": question
})
print(response.content)