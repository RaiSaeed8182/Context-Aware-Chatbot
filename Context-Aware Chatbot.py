import streamlit as st 
import os 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.runnables import RunnableLambda
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
import pandas as pd 
import torch  # ✅ NEW IMPORT

# =====================================================
# 🔹 Setup
# =====================================================
load_dotenv()
os.environ['GROQ_API_KEY']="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"

# ✅ FIX: Set device and disable metal for compatibility
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load and prepare CSV
df = pd.read_csv(r"C:\Users\Prime Laptops\Desktop\Alzhemers\first_100_chat_data.csv")
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])
df["text"] = df["Questions"] + " " + df["Answers"]
df.to_csv(r"C:\Users\Prime Laptops\Desktop\Alzhemers\combined_chat_data.csv", index=False)

loader = CSVLoader(
    file_path=r"C:\Users\Prime Laptops\Desktop\Alzhemers\combined_chat_data.csv",
    source_column="text",
    encoding="utf-8"
)
docs = loader.load()

# =====================================================
# 🔹 Split + Embed + Chroma DB - FIXED EMBEDDING ISSUE
# =====================================================
text_spliter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
final_docs = text_spliter.split_documents(docs)

# ✅ FIX: Use lighter model and explicit device settings
try:
    # Option 1: Try with a lighter model first
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",  # Lighter model
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}
    )
    st.success("✅ Embedding model loaded successfully!")
except Exception as e:
    st.error(f"Error loading embedding model: {e}")
    # Fallback to even simpler approach
    from langchain.embeddings import OpenAIEmbeddings
    embedding = OpenAIEmbeddings()  # Alternative if you have OpenAI key

db = Chroma.from_documents(final_docs, embedding=embedding)
retriever = db.as_retriever()

# =====================================================
# 🔹 LLM Setup
# =====================================================
llm = ChatGroq(model="llama-3.1-8b-instant", groq_api_key=os.getenv("GROQ_API_KEY"))

# =====================================================
# 🔹 Prompts
# =====================================================
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# Create history-aware retriever
history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

# Answer prompt with chat history
qa_system_prompt = """You are a helpful assistant for Alzheimer's patients and caregivers. 
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, say that you don't know. 
Be empathetic, clear, and supportive in your responses.
Pay attention to the chat history and remember personal details mentioned by the user.

{context}"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# Create chains
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# =====================================================
# 🔹 RunnableWithMessageHistory Setup
# =====================================================

# Session store for chat histories
if "store" not in st.session_state:
    st.session_state.store = {}

def get_session_history(session_id: str) -> ChatMessageHistory:
    """Get or create chat history for a session"""
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]

# Wrap the rag_chain with RunnableWithMessageHistory
chain_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# =====================================================
# 🔹 Streamlit UI
# =====================================================
st.title("🧠 Alzheimer's ChatBot (with Memory)")

session_id = st.text_input("Enter your session ID:", value="user1")

# Get chat history for current session
chat_history = get_session_history(session_id)

# =====================================================
# 🔹 Show Previous Messages
# =====================================================
if len(chat_history.messages) > 0:
    st.write("### Previous Chat:")
    for msg in chat_history.messages:
        role = "🧑 You:" if isinstance(msg, HumanMessage) else "🤖 Assistant:"
        st.write(f"{role} {msg.content}")

# =====================================================
# 🔹 Chat Input
# =====================================================
question = st.chat_input("Type your message...")

if question:
    # Display user message
    st.write(f"🧑 You: {question}")
    
    try:
        # Use invoke with proper config
        config = {"configurable": {"session_id": session_id}}
        
        response = chain_with_history.invoke(
            {"input": question},
            config=config
        )
        
        answer = response["answer"]
        
        # Manually add messages to history
        chat_history.add_user_message(question)
        chat_history.add_ai_message(answer)
        
        # Show Assistant reply
        st.write(f"🤖 Assistant: {answer}")
        
    except Exception as e:
        st.error(f"Error: {e}")
        # Fallback: simple response without history
        simple_response = "I'm here to help with Alzheimer's related questions. Could you please ask me about Alzheimer's care, symptoms, or support?"
        st.write(f"🤖 Assistant: {simple_response}")
        chat_history.add_user_message(question)
        chat_history.add_ai_message(simple_response)

# =====================================================
# 🔹 Clear Chat History Button
# =====================================================
if st.button("Clear Chat History"):
    chat_history.clear()
    st.success("Chat history cleared!")
    st.rerun()