import streamlit as st
import pymupdf
import numpy as np
import faiss
from groq import Groq
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="RAG Chatbot", page_icon="🔍", layout="wide")

st.title("🔍 RAG Document Chatbot")
st.caption("Upload any document and ask questions about it")

# ── Session defaults ──────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ready" not in st.session_state:
    st.session_state.ready = False

# ── Helper functions ──────────────────────────────────────────────────────────

def load_document(uploaded_file):
    if uploaded_file.name.endswith(".pdf"):
        pdf = pymupdf.open(stream=uploaded_file.read(), filetype="pdf")
        return "\n\n".join(page.get_text() for page in pdf)
    else:
        return uploaded_file.read().decode("utf-8")


def chunk_document(text, chunk_size=500, overlap=50):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) < chunk_size:
            current += " " + para
        else:
            if current:
                chunks.append(current.strip())
            current = current[-overlap:] + " " + para
    if current.strip():
        chunks.append(current.strip())
    return chunks


@st.cache_resource
def get_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def build_faiss_index(chunks):
    embedder = get_embedder()
    embeddings = embedder.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve(index, chunks, query, top_k=4):
    embedder = get_embedder()
    query_emb = embedder.encode([query]).astype("float32")
    faiss.normalize_L2(query_emb)
    _, indices = index.search(query_emb, top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    st.caption("Free key at console.groq.com")

    st.divider()
    st.header("📁 Upload Document")
    uploaded_file = st.file_uploader("PDF, TXT, MD or CSV", type=["pdf", "txt", "md", "csv"])

    if st.button("⚡ Process Document", type="primary", use_container_width=True):
        if not uploaded_file:
            st.error("Please upload a document first.")
        else:
            with st.spinner("Reading and indexing..."):
                text = load_document(uploaded_file)
                chunks = chunk_document(text)
                index = build_faiss_index(chunks)

                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.doc_name = uploaded_file.name
                st.session_state.messages = []
                st.session_state.ready = True

            st.success(f"✅ {len(chunks)} chunks indexed!")

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main layout ───────────────────────────────────────────────────────────────
chat_col, info_col = st.columns([2, 1])

with info_col:
    st.subheader("📊 Document Info")
    if st.session_state.ready:
        st.metric("Document", st.session_state.doc_name)
        st.metric("Total Chunks", len(st.session_state.chunks))
        st.divider()
        st.caption("Chunk preview:")
        for i, chunk in enumerate(st.session_state.chunks[:5]):
            with st.expander(f"Chunk {i + 1}"):
                st.write(chunk)
        if len(st.session_state.chunks) > 5:
            st.caption(f"+ {len(st.session_state.chunks) - 5} more chunks")
    else:
        st.info("Process a document to see info here.")

with chat_col:
    st.subheader("💬 Chat")

    if st.session_state.ready:
        st.info(f"📄 Active: **{st.session_state.doc_name}**")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask something about your document...")

    if question:
        if not api_key:
            st.warning("Enter your Groq API key in the sidebar.")
        elif not st.session_state.ready:
            st.warning("Upload and process a document first.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            relevant_chunks = retrieve(st.session_state.index, st.session_state.chunks, question)
            context = "\n\n".join(relevant_chunks)

            system_prompt = f"""You are a helpful document assistant. Answer using ONLY the context below.
Format your answer clearly using bullet points or numbered lists where helpful.
If the answer is not in the context, say so clearly.

CONTEXT:
\"\"\"
{context}
\"\"\""""

            messages_for_groq = [{"role": "system", "content": system_prompt}]
            for m in st.session_state.messages[:-1]:
                messages_for_groq.append({"role": m["role"], "content": m["content"]})
            messages_for_groq.append({"role": "user", "content": question})

            reply = ""
            try:
                with st.spinner("Thinking..."):
                    groq_client = Groq(api_key=api_key)
                    response = groq_client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        max_tokens=1024,
                        messages=messages_for_groq
                    )
                    reply = response.choices[0].message.content
            except Exception as e:
                reply = f"❌ Error: {str(e)}"

            st.session_state.messages.append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.markdown(reply)

    if not st.session_state.ready and not st.session_state.messages:
        st.markdown("---")
        st.markdown("**👈 To get started:**")
        st.markdown("1. Enter your **Groq API key**")
        st.markdown("2. Upload a **document**")
        st.markdown("3. Click **Process Document**")
        st.markdown("4. Start asking questions!")
