import os
import numpy as np
import streamlit as st
from pypdf import PdfReader
from google import genai

TEXT_PATH = "textbook.txt"
CHUNK_SIZE = 800
OVERLAP = 150
TOP_K = 8
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"

st.title("Textbook Chatbot")
st.caption("Ask questions about the HTML chapter.")

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None
if not api_key:
    st.error("Gemini API key not found. Add it in the app Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)


def split_text(text, size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def embed(texts):
    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        result = client.models.embed_content(model=EMBED_MODEL, contents=batch)
        vectors.extend([e.values for e in result.embeddings])
    arr = np.array(vectors, dtype="float32")
    arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
    return arr

@st.cache_resource
def build_index():
    with open(TEXT_PATH, "r", encoding="utf-8") as f:
        text = f.read()
    if len(text.strip()) < 200:
        return None, None
    chunks = split_text(text, CHUNK_SIZE, OVERLAP)
    return chunks, embed(chunks)

chunks, chunk_vectors = build_index()
if chunks is None:
    st.error("The PDF has almost no text. It may be scanned and needs OCR.")
    st.stop()


def find_relevant(question):
    q_vec = embed([question])[0]
    scores = chunk_vectors @ q_vec
    best = np.argsort(scores)[::-1][:TOP_K]
    return [chunks[i] for i in best]


def answer(question):
    context = "\n\n---\n\n".join(find_relevant(question))
    prompt = (
        "You are a helpful tutor for Class 8 students. "
        "Use only the topics found in the textbook excerpts below. "
        "Do not start with a greeting. Answer directly.\n\n"
        "If the student asks a normal question, answer it from the excerpts. "
        "If asked for HTML code, use only tags that appear in the excerpts.\n\n"
        "If the student asks for questions, a quiz, or a practice paper, "
        "create SLO based questions only on topics covered in the excerpts. "
        "Include three types: "
        "knowledge questions that test recall of facts and definitions, "
        "understanding questions that ask the student to explain or compare, "
        "and application questions that ask the student to write or fix HTML code "
        "or solve a small real life scenario. "
        "Label each question with its type. "
        "Write each question on its own line, numbered 1, 2, 3 and so on, "
        "with a blank line between questions. "
        "Do not give the answers unless the student asks for them. "
        "If the student asks for the answers, repeat the same numbered questions "
        "and write the answer under each one, starting with the word Answer. "
        "Do not use any topic that is not in the excerpts.\n\n"
        "If the answer is not in the excerpts, say so.\n\n"
        f"Textbook excerpts:\n{context}\n\n"
        f"Student request: {question}"
    )
    response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return response.text


if "history" not in st.session_state:
    st.session_state.history = []

for role, msg in st.session_state.history:
    with st.chat_message(role):
        st.write(msg)

question = st.chat_input("Ask a question about HTML")
if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            reply = answer(question)
        except Exception as e:
            reply = f"Error from Gemini: {e}"
        st.write(reply)
    st.session_state.history.append(("assistant", reply))