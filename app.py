import os
from dotenv import load_dotenv
import streamlit as st

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from pypdf import PdfReader

load_dotenv()

st.set_page_config(page_title="PDF RAG", page_icon="📄")
st.title("📄 PDF チャットボット")

def load_parts_as_documents(uploaded_file) -> list[Document]:
    reader = PdfReader(uploaded_file)
    documents = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            documents.append(Document(page_content=text))
    return documents



@st.cache_resource
def setup_chain(uploaded_file):

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    documents = load_parts_as_documents(uploaded_file)
    vectorstore = Chroma.from_documents(documents,embeddings)
    retriever=vectorstore.as_retriever(search_kwargs={"k":2})



    llm = ChatGroq(model="llama-3.1-8b-instant",api_key=os.getenv("GROQ_API_KEY"))

    prompt = ChatPromptTemplate.from_messages([
        ("system","以下の情報を元に質問を答えてください。\n\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human","{question}"),
    ])

    chain = (
        {
            "context":(lambda x:x["question"])|retriever,
            "question":lambda x:x["question"],
            "chat_history":lambda x:x["chat_history"],
        }
        |prompt
        |llm
        )
    
    return chain


uploaded_file = st.file_uploader("PDFを、アップロードしてください", type="pdf")

if uploaded_file:
    chain = setup_chain(uploaded_file)

    if "messages" not in st.session_state:
        st.session_state.messages=[]
    if "chat_history"not in st.session_state:
        st.session_state.chat_history=[]
    
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("")

    if user_input:
        st.session_state.messages.append({"role":"user","content":user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        
    
        with st.chat_message("assistant"):
            with st.spinner("..."):
                result = chain.invoke({"question":user_input,"chat_history":st.session_state.chat_history})
                answer = result.content
                st.markdown(answer)

        st.session_state.messages.append({"role":"assistant","content":answer})
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        st.session_state.chat_history.append(AIMessage(content=answer))




