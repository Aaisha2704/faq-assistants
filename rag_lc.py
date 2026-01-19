from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini")
texts = [
    "LangChain helps developers build LLM applications.",
    "FAISS is used for vector similarity search.",
    "Chat history must be manually maintained in LangChain 1.1.",
    "Retrievers are used in RAG pipelines.",
    "OpenAI embeddings create vector representations."
]
embeddings = OpenAIEmbeddings()
db = FAISS.from_texts(texts, embeddings)
retriever = db.as_retriever()
prompt = ChatPromptTemplate.from_messages([
    ("system", "Use the retrieved context to answer the user."),
    MessagesPlaceholder(variable_name="messages"),
    ("human", "{question}\n\nContext:\n{context}")
])
chain = prompt | llm
history = []
def ask(question):
    global history
    docs = retriever.invoke(question)
    context = "\n".join([d.page_content for d in docs])
    history.append(HumanMessage(content=question))
    response = chain.invoke({
        "context": context,
        "messages": history,
        "question": question
    })
    history.append(AIMessage(content=response.content))
    return response.content
print("User: What is FAISS?")
print("AI:", ask("What is FAISS?"))
print("\nUser: What did I ask earlier?")
print("AI:", ask("What did I ask earlier?"))
print("\nUser: How does LangChain handle memory?")
print("AI:", ask("How does LangChain handle memory?"))
