import streamlit as st
from openai import OpenAI
from pymongo import MongoClient
from datetime import datetime
import uuid

# --------------------------------------------------
# Streamlit Page Config
# --------------------------------------------------
st.set_page_config(page_title="Chatbot with MongoDB Memory", layout="centered")
st.title("💬 AI Chatbot with Persistent Memory")

# --------------------------------------------------
# Secrets (Streamlit Cloud)
# --------------------------------------------------
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]
MONGODB_URI = st.secrets["MONGODB_URI"]

# --------------------------------------------------
# OpenAI Client
# --------------------------------------------------
client = OpenAI(api_key=OPENAI_API_KEY)

# --------------------------------------------------
# MongoDB Connection (cached)
# --------------------------------------------------
@st.cache_resource
def get_db():
    mongo_client = MongoClient(MONGODB_URI)
    return mongo_client.chatbot_db

db = get_db()
conversations = db.conversations

# --------------------------------------------------
# Session ID (per user)
# --------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# --------------------------------------------------
# Load Messages from MongoDB
# --------------------------------------------------
def load_messages(session_id):
    doc = conversations.find_one({"session_id": session_id})
    if doc:
        return doc["messages"]
    return [{"role": "system", "content": "You are a helpful assistant."}]

# --------------------------------------------------
# Save Messages to MongoDB
# --------------------------------------------------
def save_messages(session_id, messages):
    conversations.update_one(
        {"session_id": session_id},
        {
            "$set": {
                "messages": messages,
                "updated_at": datetime.utcnow()
            }
        },
        upsert=True
    )

# --------------------------------------------------
# Initialize Messages (Memory)
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = load_messages(st.session_state.session_id)

# --------------------------------------------------
# Handle Send (Callback)
# --------------------------------------------------
def handle_send():
    user_text = st.session_state.user_input.strip()
    if not user_text:
        return

    # Add user message
    st.session_state.messages.append(
        {"role": "user", "content": user_text}
    )

    # Call OpenAI with memory
    response = client.responses.create(
        model="gpt-5.2",
        input=st.session_state.messages
    )

    ai_reply = response.output_text

    # Add assistant reply
    st.session_state.messages.append(
        {"role": "assistant", "content": ai_reply}
    )

    # Persist memory
    save_messages(st.session_state.session_id, st.session_state.messages)

    # Clear input safely
    st.session_state.user_input = ""

# --------------------------------------------------
# Input Widget (Created Once)
# --------------------------------------------------
st.text_input(
    "User:",
    key="user_input",
    on_change=handle_send,
    placeholder="Type your message and press Enter..."
)

# --------------------------------------------------
# Clear Chat Button
# --------------------------------------------------
if st.button("🧹 Clear Chat"):
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]
    save_messages(st.session_state.session_id, st.session_state.messages)

# --------------------------------------------------
# Display Chat History
# --------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] != "system":
        st.markdown(f"**{msg['role'].capitalize()}:** {msg['content']}")
