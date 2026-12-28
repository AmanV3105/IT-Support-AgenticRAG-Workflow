import os
import uuid
import json
import hmac
import hashlib
import time

import requests
import streamlit as st
from dotenv import load_dotenv
from backend.app.core.config import get_settings
from streamlit_cookies_controller import CookieController
from backend.app.rag.workflow import chatbot, get_all_threads
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

load_dotenv()
settings = get_settings()

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")
cookies = CookieController(key="agentic_rag_auth")


def require_login():
    auth_cookie = cookies.get("auth_session")
    if not st.session_state.get("authenticated") and auth_cookie:
        try:
            issued_at, saved_signature = auth_cookie.split(".", 1)
            issued_at = int(issued_at)
            expected_signature = hmac.new(
                settings.chat_password.encode(),
                str(issued_at).encode(),
                hashlib.sha256,
            ).hexdigest()
            if (
                time.time() - issued_at < settings.session_timeout_minutes * 60
                and hmac.compare_digest(saved_signature, expected_signature)
            ):
                st.session_state.authenticated = True
                st.session_state.last_activity = issued_at
        except (TypeError, ValueError):
            cookies.remove("auth_session")

    if st.session_state.get("authenticated"):
        last_activity = st.session_state.get("last_activity", 0)
        if time.time() - last_activity < settings.session_timeout_minutes * 60:
            st.session_state.last_activity = time.time()
            issued_at = str(int(time.time()))
            signature = hmac.new(
                settings.chat_password.encode(), issued_at.encode(), hashlib.sha256
            ).hexdigest()
            cookies.set(
                "auth_session",
                f"{issued_at}.{signature}",
                max_age=settings.session_timeout_minutes * 60,
                same_site="lax",
            )
            return
        st.session_state.pop("authenticated", None)
        st.session_state.pop("last_activity", None)
        cookies.remove("auth_session")

    st.title("Sign in to AI Assistant")
    if not settings.chat_username or not settings.chat_password:
        st.error("CHAT_USERNAME and CHAT_PASSWORD must be configured in .env")
        st.stop()

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")

    if submitted:
        valid_username = hmac.compare_digest(username, settings.chat_username)
        valid_password = hmac.compare_digest(password, settings.chat_password)
        if valid_username and valid_password:
            st.session_state.authenticated = True
            st.session_state.last_activity = time.time()
            issued_at = str(int(time.time()))
            signature = hmac.new(
                settings.chat_password.encode(), issued_at.encode(), hashlib.sha256
            ).hexdigest()
            cookies.set(
                "auth_session",
                f"{issued_at}.{signature}",
                max_age=settings.session_timeout_minutes * 60,
                same_site="lax",
            )
            st.rerun()
        st.error("Invalid username or password")
    st.stop()


require_login()


def generate_thread_id():
    return str(uuid.uuid4())


def insert_chat_thread(thread_id):
    thread_id = str(thread_id)
    if thread_id not in st.session_state.chat_threads:
        st.session_state.chat_threads.append(thread_id)


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state.thread_id = thread_id
    insert_chat_thread(thread_id)


def load_messages(thread_id):
    try:
        state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
        return state.values.get("messages", [])
    except Exception:
        return []


def content_to_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item if isinstance(item, str) else item.get("text", "")
            for item in content
            if isinstance(item, str) or isinstance(item, dict)
        )
    return str(content) if content is not None else ""


def is_internal_history_result(content):
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(value, dict) and "found" in value and "answer" in value


def get_display_messages(thread_id):
    display_messages = []
    for message in load_messages(thread_id):
        if isinstance(message, HumanMessage):
            display_messages.append({"role": "user", "content": content_to_text(message.content)})
        elif isinstance(message, AIMessage):
            content = content_to_text(message.content)
            if content.strip():
                display_messages.append({"role": "assistant", "content": content})
    return display_messages


def get_chat_title(thread_id):
    for message in load_messages(thread_id):
        if isinstance(message, HumanMessage):
            title = " ".join(content_to_text(message.content).split())
            return title[:30] + ("..." if len(title) > 30 else "")
    return "🆕 New Chat"


def upload_document(uploaded_file, thread_id):
    response = requests.post(
        f"{os.getenv('BACKEND_URL', 'http://localhost:8000')}/api/upload-doc",
        files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
        data={"thread_id": thread_id},
        timeout=120,
    )
    return response.status_code, response.text


if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = [str(thread_id) for thread_id in (get_all_threads() or [])]
if "thread_id" not in st.session_state:
    st.session_state.thread_id = generate_thread_id()
insert_chat_thread(st.session_state.thread_id)


with st.sidebar:
    st.title("🤖 AI Chatbot")
    if st.button("Logout", use_container_width=True, key="logout_button"):
        st.session_state.pop("authenticated", None)
        st.session_state.pop("last_activity", None)
        cookies.remove("auth_session")
        st.rerun()
    if st.button("＋ New Chat", use_container_width=True, key="new_chat_button"):
        reset_chat()
        st.rerun()

    st.divider()
    st.subheader("Your Conversations")
    for thread_id in reversed(st.session_state.chat_threads):
        if st.button(
            get_chat_title(thread_id),
            key=f"chat_{thread_id}",
            use_container_width=True,
            type="primary" if thread_id == st.session_state.thread_id else "secondary",
        ):
            if thread_id != st.session_state.thread_id:
                st.session_state.thread_id = thread_id
                st.rerun()
    st.divider()
    st.caption("Powered by LangGraph , made by Aman Varshney")


st.title("AI Assistant with Agentic RAG Capability")
st.caption("How can I help you today?")

for message in get_display_messages(st.session_state.thread_id):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


submission = st.chat_input(
    "Type your message here or attach a document...",
    accept_file=True,
    file_type=["pdf", "docx", "md", "txt"],
)

if submission and submission.files:
    st.session_state.pending_uploads = list(submission.files)

pending_uploads = st.session_state.get("pending_uploads", [])
if pending_uploads:
    st.info("Confirm the attached document upload to this chat.")
    if st.button("Upload attached document(s)", key="confirm_document_upload"):
        upload_succeeded = True
        for uploaded_file in pending_uploads:
            status, body = upload_document(uploaded_file, st.session_state.thread_id)
            if status < 300:
                st.success(f"{uploaded_file.name} uploaded to this chat")
            else:
                upload_succeeded = False
                st.error(f"Upload failed ({status}): {body}")
        if upload_succeeded:
            st.session_state.pending_uploads = []

prompt = submission.text if submission else ""
if submission and prompt and not submission.files:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        ai_message = ""
        try:
            with st.status("🤔 Thinking...", expanded=True) as status:
                used_tools = set()
                config = {
                    "configurable": {"thread_id": st.session_state.thread_id},
                    "metadata": {"thread_id": st.session_state.thread_id},
                    "run_name": "agentic_rag_run",
                }
                for message_chunk, _metadata in chatbot.stream(
                    {"messages": [HumanMessage(content=prompt)]},
                    config=config,
                    stream_mode="messages",
                ):
                    if _metadata.get("langgraph_node") not in {
                        "direct_ans",
                        "generate_from_kb",
                        "generate_from_web",
                        "answer_insufficient",
                    }:
                        continue
                    if isinstance(message_chunk, (AIMessage, AIMessageChunk)):
                        for tool_call in getattr(message_chunk, "tool_calls", []) or []:
                            tool_name = tool_call.get("name")
                            if tool_name and tool_name not in used_tools:
                                used_tools.add(tool_name)
                                status.update(label=f"🔧 Calling Tool: {tool_name}")
                        content = content_to_text(message_chunk.content)
                        if content:
                            if is_internal_history_result(content):
                                continue
                            # LangGraph may emit both cumulative model content and
                            # the final state update. Keep one visible response.
                            if content == ai_message or ai_message.startswith(content):
                                continue
                            if content.startswith(ai_message):
                                ai_message = content
                            else:
                                ai_message += content
                            response_placeholder.markdown(ai_message)
                    elif isinstance(message_chunk, ToolMessage):
                        status.update(label=f"✅ Tool Finished: {message_chunk.name}")
                status.update(label="✔ Response Complete", state="complete", expanded=False)
        except Exception as error:
            response_placeholder.error(f"Error: {error}")
