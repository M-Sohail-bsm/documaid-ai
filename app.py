import os
import re
import hashlib
from typing import List, Dict, Any

import faiss
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
import tiktoken
from groq import Groq
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------
# App configuration and visual design
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="DocuMind AI | Chat with your PDFs",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #172033;
        --muted: #64748b;
        --purple: #7048e8;
        --blue: #2784ee;
        --mint: #18b890;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background:
          radial-gradient(circle at 8% 2%, rgba(112,72,232,.10), transparent 27rem),
          radial-gradient(circle at 95% 12%, rgba(39,132,238,.10), transparent 25rem),
          #f7f8fc;
    }
    .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1250px; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: var(--ink); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #17152f 0%, #20234a 55%, #172c4a 100%);
    }
    [data-testid="stSidebar"] * { color: #f4f3ff !important; }
    [data-testid="stSidebar"] [data-baseweb="input"] input {
        color: #172033 !important;
    }
    [data-testid="stSidebar"] .stTextInput label,
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stFileUploader label { color: #e5e2ff !important; }
    .hero {
        padding: 1.55rem 1.7rem;
        border-radius: 24px;
        color: white;
        background: linear-gradient(115deg, #4931a8 0%, #7048e8 48%, #2784ee 100%);
        box-shadow: 0 16px 38px rgba(77, 63, 170, .20);
        position: relative;
        overflow: hidden;
        animation: rise .65s ease-out both;
    }
    .hero:after {
        content: ""; position: absolute; width: 230px; height: 230px;
        border: 1px solid rgba(255,255,255,.18); border-radius: 50%;
        right: -55px; top: -110px; box-shadow: 0 0 0 28px rgba(255,255,255,.05),
        0 0 0 58px rgba(255,255,255,.04);
    }
    .hero h1 { color: white !important; font-size: clamp(1.8rem, 4vw, 2.65rem); margin: 0; }
    .hero p { color: rgba(255,255,255,.86); margin: .45rem 0 0; font-size: 1rem; }
    .eyebrow {
        text-transform: uppercase; letter-spacing: .14em; font-size: .72rem;
        font-weight: 800; color: #e1dcff; margin-bottom: .5rem;
    }
    .metric-card {
        background: rgba(255,255,255,.88); border: 1px solid #e8eaf4;
        border-radius: 18px; padding: 1rem 1.1rem; min-height: 95px;
        box-shadow: 0 7px 22px rgba(31,42,80,.045);
        animation: rise .55s ease-out both;
    }
    .metric-label { color: #78839a; font-size: .78rem; font-weight: 700; }
    .metric-value { color: #202642; font-family: 'Space Grotesk'; font-size: 1.45rem; font-weight: 700; margin-top: .25rem; }
    .soft-card {
        background: rgba(255,255,255,.92); border: 1px solid #e8eaf4;
        border-radius: 20px; padding: 1.15rem 1.25rem;
        box-shadow: 0 8px 28px rgba(31,42,80,.045);
    }
    .small-muted { color: #718096; font-size: .88rem; }
    .stButton > button {
        border: 0; border-radius: 12px; font-weight: 700;
        background: linear-gradient(100deg, #7048e8, #2784ee); color: white;
        padding: .62rem 1rem; transition: transform .18s ease, box-shadow .18s ease;
        box-shadow: 0 7px 16px rgba(91,83,205,.18);
    }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 11px 22px rgba(91,83,205,.25); color: white; }
    [data-testid="stFileUploader"] {
        background: white; border: 1.5px dashed #b9b4ed; border-radius: 16px; padding: .5rem;
    }
    [data-testid="stChatMessage"] {
        background: rgba(255,255,255,.9); border: 1px solid #eaedf5;
        border-radius: 16px; padding: .55rem .75rem; margin-bottom: .75rem;
    }
    @keyframes rise { from {opacity:0; transform:translateY(12px)} to {opacity:1; transform:translateY(0)} }
    @media (max-width: 700px) {
        .block-container { padding: 1rem .8rem 2rem; }
        .hero { padding: 1.2rem; border-radius: 18px; }
        .metric-card { min-height: 82px; padding: .8rem; }
        .metric-value { font-size: 1.2rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
CHUNK_TOKENS = 650
CHUNK_OVERLAP = 100
TOP_K = 5
MAX_PDF_MB = 25


# ---------------------------------------------------------------------
# Cached resources and RAG pipeline
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the open-source embedding model...")
def load_embedding_model(model_name: str):
    return SentenceTransformer(model_name)


@st.cache_resource
def get_tokenizer():
    # cl100k_base is a general-purpose tokenizer suitable for chunk sizing.
    return tiktoken.get_encoding("cl100k_base")


def extract_pdf_pages(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """Extract text page-by-page so answers can cite PDF page numbers."""
    pages = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                pages.append({"page": page_number, "text": text})
    return pages


def split_into_chunks(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Split each page into overlapping token-sized chunks."""
    tokenizer = get_tokenizer()
    chunks = []

    for page in pages:
        token_ids = tokenizer.encode(page["text"])
        if not token_ids:
            continue

        start = 0
        while start < len(token_ids):
            end = min(start + CHUNK_TOKENS, len(token_ids))
            chunk_text = tokenizer.decode(token_ids[start:end]).strip()
            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "page": page["page"],
                        "chunk_id": len(chunks) + 1,
                    }
                )
            if end >= len(token_ids):
                break
            start = end - CHUNK_OVERLAP

    return chunks


def build_faiss_index(chunks: List[Dict[str, Any]], embedding_model):
    """Create normalized embeddings and a cosine-similarity FAISS index."""
    texts = [chunk["text"] for chunk in chunks]
    vectors = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve_chunks(question: str, index, chunks, embedding_model, top_k=TOP_K):
    query_vector = embedding_model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )
    query_vector = np.asarray(query_vector, dtype="float32")
    scores, indices = index.search(query_vector, min(top_k, len(chunks)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            item = dict(chunks[int(idx)])
            item["score"] = float(score)
            results.append(item)
    return results


def get_configured_secret() -> str:
    """Read the app owner's key from Streamlit Secrets, if configured."""
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return os.environ.get("GROQ_API_KEY", "").strip()


def answer_question(question: str, retrieved_chunks, api_key: str, model_name: str):
    client = Groq(api_key=api_key)

    context_parts = []
    for item in retrieved_chunks:
        context_parts.append(
            f"[PDF page {item['page']} | chunk {item['chunk_id']}]\n{item['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    system_prompt = (
        "You are DocuMind, a careful assistant that answers questions about an "
        "uploaded PDF. Use only the supplied document context for factual claims. "
        "If the answer is not present in the context, say that the document does "
        "not provide enough information. Do not invent facts. Cite supporting "
        "pages inline using [Page N]. Be clear, helpful, and structured."
    )
    user_prompt = (
        f"DOCUMENT CONTEXT:\n{context}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "Answer using the document context and include page citations."
    )

    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1200,
    )
    return completion.choices[0].message.content


# ---------------------------------------------------------------------
# Sidebar: model and API configuration
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ✨ DocuMind AI")
    st.caption("Your private PDF research workspace")
    st.markdown("---")

    st.markdown("### ⚙️ Model settings")
    model_name = st.text_input(
        "Groq model name",
        value=st.session_state.get("model_name", DEFAULT_GROQ_MODEL),
        help="Enter an active model ID from the Groq model catalog.",
        key="model_name",
    )
    st.caption("Example: openai/gpt-oss-120b")

    st.markdown("### 🔐 API key")
    owner_key = get_configured_secret()
    if owner_key:
        st.success("App-provided API key is configured.")
    else:
        st.info("No app-provided key found. Add your own key below.")

    user_api_key = st.text_input(
        "Your Groq API key (optional)",
        type="password",
        placeholder="gsk_...",
        help="If entered, your key takes priority over the app-provided key. "
             "It is used only for this running session.",
    )
    active_api_key = user_api_key.strip() or owner_key

    if user_api_key.strip():
        st.caption("Using the API key you entered.")
    elif owner_key:
        st.caption("Using the app-provided API key.")
    else:
        st.caption("A Groq API key is required to ask questions.")

    st.markdown("---")
    st.markdown("### 🧠 Knowledge engine")
    st.markdown(
        """
        <div style="font-size:.86rem;line-height:1.8;color:#e5e2ff">
        • Embeddings: all-MiniLM-L6-v2<br>
        • Vector search: FAISS<br>
        • Chunking: 650 tokens<br>
        • Retrieval: top 5 chunks
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("🔒 Never share your API key or commit it to GitHub.")


# ---------------------------------------------------------------------
# Main interface
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">AI-powered document intelligence</div>
      <h1>Chat with your documents.</h1>
      <p>Upload a PDF, find the information that matters, and get grounded answers with page references.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

left, right = st.columns([1.05, 1.45], gap="large")

with left:
    st.markdown("### 📄 Your document")
    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        help=f"Maximum file size: {MAX_PDF_MB} MB. Scanned/image-only PDFs may need OCR first.",
    )

    if uploaded_file is not None:
        pdf_bytes = uploaded_file.getvalue()
        if len(pdf_bytes) > MAX_PDF_MB * 1024 * 1024:
            st.error(f"File is too large. Please upload a PDF smaller than {MAX_PDF_MB} MB.")
        else:
            current_hash = hashlib.sha256(pdf_bytes).hexdigest()
            if st.session_state.get("document_hash") != current_hash:
                st.session_state.pop("rag_index", None)
                st.session_state.pop("rag_chunks", None)
                st.session_state.pop("chat_history", None)
                st.session_state["document_hash"] = current_hash
                st.session_state["document_name"] = uploaded_file.name

            st.success(f"Selected: **{uploaded_file.name}**")
            if st.button("⚡ Process PDF and create knowledge index", use_container_width=True):
                try:
                    with st.spinner("Extracting PDF text..."):
                        pages = extract_pdf_pages(pdf_bytes)

                    if not pages:
                        st.error(
                            "No selectable text was found. This may be a scanned PDF. "
                            "Run OCR on the PDF and upload the searchable version."
                        )
                    else:
                        with st.spinner("Creating token-based chunks..."):
                            chunks = split_into_chunks(pages)

                        if not chunks:
                            st.error("No text chunks could be created from this PDF.")
                        else:
                            embedding_model = load_embedding_model(EMBEDDING_MODEL_NAME)
                            with st.spinner("Generating embeddings and building FAISS index..."):
                                index = build_faiss_index(chunks, embedding_model)

                            st.session_state["rag_index"] = index
                            st.session_state["rag_chunks"] = chunks
                            st.session_state["page_count"] = len(pages)
                            st.session_state["chunk_count"] = len(chunks)
                            st.session_state["document_name"] = uploaded_file.name
                            st.session_state["chat_history"] = []
                            st.success("Your PDF is indexed and ready to chat!")
                except Exception as exc:
                    st.error(f"PDF processing failed: {exc}")

    if st.session_state.get("rag_index") is not None:
        st.markdown(
            f"""
            <div class="soft-card">
              <div style="font-weight:800;color:#25304a">✅ Knowledge base ready</div>
              <div class="small-muted" style="margin-top:.35rem">
                {st.session_state.get('document_name', 'PDF')}<br>
                {st.session_state.get('page_count', 0)} pages ·
                {st.session_state.get('chunk_count', 0)} chunks
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🗑️ Clear document and chat", use_container_width=True):
            for key in [
                "rag_index", "rag_chunks", "chat_history", "document_hash",
                "document_name", "page_count", "chunk_count",
            ]:
                st.session_state.pop(key, None)
            st.rerun()

    st.markdown("")
    st.markdown(
        """
        <div class="soft-card">
          <b>How it works</b>
          <div class="small-muted" style="line-height:1.9;margin-top:.45rem">
          1. Extract text from each PDF page<br>
          2. Split text into overlapping token chunks<br>
          3. Convert chunks into semantic embeddings<br>
          4. Store vectors in a FAISS index<br>
          5. Retrieve relevant chunks for each question<br>
          6. Ask Groq to answer using retrieved context
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    st.markdown("### 💬 Ask your PDF")
    if st.session_state.get("rag_index") is None:
        st.markdown(
            """
            <div class="soft-card" style="min-height:260px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center">
              <div style="font-size:2.7rem">📚</div>
              <h3 style="margin:.45rem 0">Your document workspace is ready</h3>
              <div class="small-muted">Upload a PDF on the left and process it to start asking questions.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for message in st.session_state.get("chat_history", []):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask a question about your PDF...")
        if question:
            if not active_api_key:
                st.warning("Enter your Groq API key in the sidebar before asking a question.")
            elif not model_name.strip():
                st.warning("Enter a Groq model name in the sidebar.")
            else:
                st.session_state.setdefault("chat_history", [])
                st.session_state["chat_history"].append(
                    {"role": "user", "content": question}
                )
                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):
                    try:
                        embedding_model = load_embedding_model(EMBEDDING_MODEL_NAME)
                        with st.spinner("Searching your document and preparing an answer..."):
                            retrieved = retrieve_chunks(
                                question,
                                st.session_state["rag_index"],
                                st.session_state["rag_chunks"],
                                embedding_model,
                            )
                            answer = answer_question(
                                question, retrieved, active_api_key, model_name.strip()
                            )
                        st.markdown(answer)

                        with st.expander("🔎 Retrieved document passages"):
                            for item in retrieved:
                                st.markdown(
                                    f"**Page {item['page']} · Relevance {item['score']:.3f}**"
                                )
                                st.write(item["text"])
                    except Exception as exc:
                        answer = (
                            "I couldn't complete the request. Please check your Groq "
                            "API key, model name, network connection, and Groq account limits. "
                            f"\n\nTechnical detail: `{exc}`"
                        )
                        st.error(answer)

                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": answer}
                )

st.markdown("")
st.markdown(
    """
    <div style="text-align:center;color:#8b93a7;font-size:.78rem;padding:1rem 0 .2rem">
      DocuMind AI · Built with Streamlit, FAISS, Sentence Transformers and Groq
    </div>
    """,
    unsafe_allow_html=True,
)
