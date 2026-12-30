import json
import os
from io import BytesIO
import numpy as np
import streamlit as st
from ollama import chat, embed
from pypdf import PdfReader

FILE = "history.json"
SYSTEM = {"role": "system", "content": "You are my personal assistant. Be concise."}
MIN_SCORE = 0.55

def save():
    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(st.session_state.messages, f)

@st.cache_data(show_spinner="Reading your PDF...")
def read_pdf(data, name):
    chunks = []
    for number, page in enumerate(PdfReader(BytesIO(data)).pages, 1):
        text = page.extract_text() or ""
        for i in range(0, len(text), 800):
            piece = text[i:i+1000]
            if piece.strip():
                chunks.append((piece, f"{name}, page {number}"))
    if not chunks:
        return [], []
    docs = ["search_document: " + text for text, _ in chunks]
    return chunks, embed(model="nomic-embed-text", input=docs).embeddings

st.title("My Chatbot")

if "messages" not in st.session_state:
    if os.path.exists(FILE):
        with open(FILE, encoding="utf-8") as f:
            st.session_state.messages = json.load(f)
    else:
        st.session_state.messages = [SYSTEM]

if st.sidebar.button("Clear chat"):
    st.session_state.messages = [SYSTEM]
    save()

chunks, vectors = [], []
pdfs = st.sidebar.file_uploader("Upload notes (PDF)", type="pdf",
                                accept_multiple_files=True)
for pdf in pdfs:
    c, v = read_pdf(pdf.getvalue(), pdf.name)
    if not c:
        st.sidebar.warning(f"No text found in {pdf.name}")
    chunks += c
    vectors += v

for m in st.session_state.messages[1:]:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("sources"):
            st.caption("Searched: " + "; ".join(m["sources"]))

if prompt := st.chat_input("Type a message"):
    recent = [{"role": m["role"], "content": m["content"]}
              for m in st.session_state.messages[1:][-6:]]
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    question, sources = prompt, []
    if chunks:
        q = embed(model="nomic-embed-text",
                  input="search_query: " + prompt).embeddings[0]
        scores = np.array(vectors) @ np.array(q)
        best = np.argsort(scores)[::-1][:4]
        st.sidebar.write(f"Best match: {scores[best[0]]:.2f}")

        if scores[best[0]] < MIN_SCORE:
            reply = "I couldn't find that in your notes."
            st.chat_message("assistant").write(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
            save()
            st.stop()

        context = "\n---\n".join(f"[{chunks[i][1]}]\n{chunks[i][0]}" for i in best)
        sources = list(dict.fromkeys(chunks[i][1] for i in best))
        question = (f"Notes:\n{context}\n\nAnswer using these notes. "
                    f"If the answer isn't there, say so.\n\nQuestion: {prompt}")

    with st.chat_message("assistant"):
        stream = chat(model="llama3.2", stream=True,
                      messages=[SYSTEM] + recent + [{"role": "user", "content": question}])
        reply = st.write_stream(part.message.content for part in stream)
        if sources:
            st.caption("Searched: " + "; ".join(sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources})
    save()