# app.py
# Main Streamlit application for the AI Research Paper Intelligence System
# -------------------------------------------------------------------------
# BEFORE RUNNING:
#   1. Copy your project02.py into this folder
#   2. Copy paper_embeddings.npy  →  data/paper_embeddings.npy
#   3. Copy paper_faiss.index     →  data/paper_faiss.index
#   4. Make sure papers.csv is in data/ (generated in setup or by you)
# -------------------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# ── Page configuration (must be first Streamlit call) ─────────────────────
st.set_page_config(
    page_title="AI Research Paper Intelligence System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for a clean, modern look ───────────────────────────────────
st.markdown("""
<style>
/* Import Google Font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global font */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Page background */
.stApp {
    background-color: #0f1117;
    color: #e0e0e0;
}

/* Main title */
.main-title {
    font-size: 2.4rem;
    font-weight: 700;
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #888;
    font-size: 1.05rem;
    margin-bottom: 2rem;
}

/* Paper card */
.paper-card {
    background: #1a1d2e;
    border: 1px solid #2d2f45;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    transition: border-color 0.2s;
}
.paper-card:hover {
    border-color: #667eea;
}

/* Paper title inside card */
.paper-title {
    font-size: 1.15rem;
    font-weight: 600;
    color: #c9d1ff;
    margin-bottom: 0.6rem;
}

/* Score badge */
.score-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.82rem;
    font-weight: 600;
    margin-right: 6px;
}

/* Keyword tag */
.keyword-tag {
    display: inline-block;
    background: #1e3a5f;
    color: #7ec8e3;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.78rem;
    margin: 2px 3px;
}

/* Entity chip */
.entity-chip {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 12px;
    font-size: 0.76rem;
    margin: 2px 3px;
}

/* Section label */
.section-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #888;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.3rem;
}

/* Status indicator */
.status-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 6px;
}
.status-green { background-color: #2ecc71; }
.status-red   { background-color: #e74c3c; }

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #13151f;
}

/* Search button */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.5rem 2rem;
    font-weight: 600;
    font-size: 1rem;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover {
    opacity: 0.88;
    color: white;
}

/* Divider */
hr { border-color: #2d2f45; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  1. LOAD MODELS
# ═══════════════════════════════════════════════════════════════════════════

from models.summarizer  import load_summarizer,  summarize_text
from models.classifier  import load_classifier,  classify_paper
from models.ner         import load_ner_model,   extract_entities
from models.keyword     import load_keyword_model, extract_keywords
from utils.helper       import (
    load_papers_csv, format_similarity_score, get_score_color,
    filter_results, sort_results, export_as_txt, export_as_csv
)


@st.cache_resource
def load_embedding_model():
    """Load the SentenceTransformer model used for search."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return model
    except Exception as e:
        st.error(f"Failed to load embedding model: {e}")
        return None


@st.cache_resource
def load_faiss_index():
    """Load the FAISS index from the data/ folder."""
    try:
        import faiss
        index = faiss.read_index("data/paper_faiss.index")
        return index
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"FAISS load error: {e}")
        return None


@st.cache_data
def load_dataset():
    """Load the papers CSV dataset."""
    return load_papers_csv("data/papers.csv")


# Load all models on startup
embedding_model = load_embedding_model()
faiss_index     = load_faiss_index()
summarizer      = load_summarizer()
ner_model       = load_ner_model()
keyword_model   = load_keyword_model(embedding_model)
classifier      = load_classifier()
df              = load_dataset()


# ═══════════════════════════════════════════════════════════════════════════
#  2. SEARCH FUNCTION  (connects to your project02.py logic)
# ═══════════════════════════════════════════════════════════════════════════

def search_papers(query, k=5):
    """
    Core semantic search — mirrors the search_paper() logic from project02.py.
    Uses the same SentenceTransformer + FAISS pipeline.
    
    Args:
        query (str): User search query
        k     (int): Number of results to return
    
    Returns:
        list of dicts with keys: title, abstract, score
    """
    if embedding_model is None:
        st.error("Embedding model not loaded.")
        return []
    if faiss_index is None:
        st.error("FAISS index not found. Make sure data/paper_faiss.index exists.")
        return []
    if df is None:
        st.error("papers.csv not found. Make sure data/papers.csv exists.")
        return []

    import faiss as _faiss

    # Encode the query and normalise (same as project02.py)
    query_embedding = embedding_model.encode([query])
    _faiss.normalize_L2(query_embedding)

    # Search the index
    distances, indices = faiss_index.search(query_embedding, k)

    results = []
    for score, idx in zip(distances[0], indices[0]):
        if idx == -1:          # FAISS returns -1 for empty slots
            continue
        row = df.iloc[idx]
        results.append({
            "title":    row["title"],
            "abstract": row["abstract"],
            "score":    float(score),
            "idx":      int(idx)
        })
    return results


# ═══════════════════════════════════════════════════════════════════════════
#  3. SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🔬 Research AI")
    st.markdown("---")

    # ── Model Status ──────────────────────────────────────────────────────
    st.markdown("### Model Status")

    def status_html(loaded, label):
        dot_class = "status-green" if loaded else "status-red"
        status    = "Loaded" if loaded else "Not loaded"
        return (f'<span class="status-dot {dot_class}"></span>'
                f'<span style="font-size:0.88rem">{label}: <b>{status}</b></span>')

    st.markdown(status_html(embedding_model is not None, "Embedding Model"), unsafe_allow_html=True)
    st.markdown(status_html(summarizer       is not None, "Summarizer"),      unsafe_allow_html=True)
    st.markdown(status_html(ner_model        is not None, "NER Model"),       unsafe_allow_html=True)
    st.markdown(status_html(classifier       is not None, "Classifier"),      unsafe_allow_html=True)

    st.markdown("---")

    # ── Search Settings ───────────────────────────────────────────────────
    st.markdown("### Search Settings")
    top_k = st.selectbox("Top-K Results", [5, 10], index=0)

    st.markdown("---")

    # ── Filter & Sort ─────────────────────────────────────────────────────
    st.markdown("### Filter & Sort")

    all_categories = [
        "All", "Machine Learning", "Deep Learning", "Computer Vision",
        "Natural Language Processing", "Robotics", "Cyber Security",
        "Data Mining", "Healthcare AI"
    ]
    category_filter = st.selectbox("Filter by Category", all_categories)

    min_score = st.slider(
        "Minimum Similarity Score",
        min_value=0.0, max_value=1.0, value=0.0, step=0.05
    )

    sort_by = st.selectbox(
        "Sort Results by",
        ["Similarity Score", "Paper Title", "Category"]
    )

    st.markdown("---")
    st.markdown(
        '<p style="color:#555;font-size:0.75rem;text-align:center;">'
        'AI Research Paper Intelligence System<br>College Project · 2024</p>',
        unsafe_allow_html=True
    )


# ═══════════════════════════════════════════════════════════════════════════
#  4. MAIN PAGE HEADER
# ═══════════════════════════════════════════════════════════════════════════

st.markdown('<div class="main-title">🔬 AI Research Paper Intelligence System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Search Research Papers using AI Semantic Search</div>', unsafe_allow_html=True)

st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════
#  5. SEARCH BOX
# ═══════════════════════════════════════════════════════════════════════════

query = st.text_input(
    label="",
    placeholder="🔍  e.g. deep learning for medical image analysis ...",
    label_visibility="collapsed"
)

col1, col2, col3 = st.columns([3, 1, 3])
with col2:
    search_clicked = st.button("🔍  Search", use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
#  6. SEARCH & DISPLAY RESULTS
# ═══════════════════════════════════════════════════════════════════════════

if search_clicked and query.strip():

    with st.spinner("🤖 Searching and analysing papers …"):
        # ── Raw search results ─────────────────────────────────────────
        raw_results = search_papers(query.strip(), k=top_k)

        if not raw_results:
            st.warning("No results found. Please check that your data files are in the data/ folder.")
        else:
            # ── Run AI models on each result ───────────────────────────
            enriched = []
            progress = st.progress(0, text="Running AI models …")

            for i, r in enumerate(raw_results):
                abstract = r["abstract"]
                text     = r["title"] + " " + abstract

                # Summarize
                summary = summarize_text(summarizer, abstract)

                # Classify
                category, confidence = classify_paper(classifier, text)

                # Keywords
                keywords = extract_keywords(keyword_model, abstract)

                # Entities
                entities = extract_entities(ner_model, abstract)

                enriched.append({
                    **r,
                    "summary":    summary,
                    "category":   category,
                    "confidence": confidence,
                    "keywords":   keywords,
                    "entities":   entities
                })

                progress.progress((i + 1) / len(raw_results),
                                  text=f"Processing paper {i+1}/{len(raw_results)} …")

            progress.empty()

            # ── Apply filter & sort ────────────────────────────────────
            filtered = filter_results(enriched, min_score=min_score,
                                      category_filter=category_filter)
            sorted_results = sort_results(filtered, sort_by=sort_by)

            if not sorted_results:
                st.info("No papers match your filter settings. Try lowering the minimum score or changing the category.")
            else:
                # ── Export buttons ─────────────────────────────────────
                st.markdown(f"**{len(sorted_results)} papers found**")
                exp_col1, exp_col2, _ = st.columns([1, 1, 4])

                with exp_col1:
                    txt_data = export_as_txt(sorted_results)
                    st.download_button(
                        label="⬇ Export TXT",
                        data=txt_data,
                        file_name="search_results.txt",
                        mime="text/plain"
                    )

                with exp_col2:
                    csv_data = export_as_csv(sorted_results)
                    st.download_button(
                        label="⬇ Export CSV",
                        data=csv_data,
                        file_name="search_results.csv",
                        mime="text/csv"
                    )

                st.markdown("---")

                # ── Entity colour map ──────────────────────────────────
                ENTITY_COLORS = {
                    "Organizations":       ("#1a3a5c", "#7ec8e3"),
                    "People":              ("#3a1a5c", "#c87ee3"),
                    "Countries/Locations": ("#1a5c3a", "#7ee3a0"),
                    "Universities/Facilities": ("#5c3a1a", "#e3a07e"),
                    "Products":            ("#5c1a3a", "#e37ea0"),
                }

                # ── Render each card ───────────────────────────────────
                for idx, result in enumerate(sorted_results):
                    score_color = get_score_color(result["score"])

                    # Card wrapper
                    st.markdown('<div class="paper-card">', unsafe_allow_html=True)

                    # Title + score badge
                    st.markdown(
                        f'<div class="paper-title">📄 {result["title"]}</div>'
                        f'<span class="score-badge" style="background:{score_color}22;color:{score_color};">'
                        f'Score: {format_similarity_score(result["score"])}</span>'
                        f'<span class="score-badge" style="background:#2d2f45;color:#aaa;">'
                        f'Category: {result["category"]}</span>'
                        f'<span class="score-badge" style="background:#2d2f45;color:#aaa;">'
                        f'Confidence: {result["confidence"]}%</span>',
                        unsafe_allow_html=True
                    )

                    st.markdown("<br>", unsafe_allow_html=True)

                    # ── Row 1: Summary | Keywords ──────────────────────
                    col_sum, col_kw = st.columns([3, 2])

                    with col_sum:
                        st.markdown('<div class="section-label">AI Summary</div>', unsafe_allow_html=True)
                        st.markdown(
                            f'<p style="color:#ccc;font-size:0.93rem;line-height:1.55;">'
                            f'{result["summary"]}</p>',
                            unsafe_allow_html=True
                        )
                        # Copy summary button (uses st.code for easy copying)
                        with st.expander("📋 Copy Summary"):
                            st.code(result["summary"], language=None)

                    with col_kw:
                        st.markdown('<div class="section-label">Keywords</div>', unsafe_allow_html=True)
                        if result["keywords"]:
                            kw_html = "".join(
                                f'<span class="keyword-tag">{kw}</span>'
                                for kw, _ in result["keywords"]
                            )
                            st.markdown(kw_html, unsafe_allow_html=True)
                        else:
                            st.markdown('<span style="color:#555">No keywords extracted</span>',
                                        unsafe_allow_html=True)

                        # Named Entities
                        st.markdown('<div class="section-label" style="margin-top:1rem;">Named Entities</div>',
                                    unsafe_allow_html=True)
                        if result["entities"]:
                            for etype, enames in result["entities"].items():
                                bg, fg = ENTITY_COLORS.get(etype, ("#2d2f45", "#ccc"))
                                chips = "".join(
                                    f'<span class="entity-chip" style="background:{bg};color:{fg};">'
                                    f'{name}</span>'
                                    for name in enames[:4]   # max 4 per type
                                )
                                st.markdown(
                                    f'<span style="color:#666;font-size:0.72rem;">{etype}:</span> {chips}',
                                    unsafe_allow_html=True
                                )
                        else:
                            st.markdown('<span style="color:#555">No entities found</span>',
                                        unsafe_allow_html=True)

                    # ── Expandable Full Abstract ───────────────────────
                    with st.expander("📖 Show Full Abstract"):
                        st.markdown(
                            f'<p style="color:#bbb;font-size:0.9rem;line-height:1.6;">'
                            f'{result["abstract"]}</p>',
                            unsafe_allow_html=True
                        )

                    st.markdown('</div>', unsafe_allow_html=True)

elif search_clicked and not query.strip():
    st.warning("Please enter a search query.")

else:
    # ── Landing placeholder when nothing has been searched yet ─────────────
    st.markdown("""
    <div style="text-align:center;padding:3rem 0;color:#444;">
        <div style="font-size:4rem;">🔬</div>
        <p style="font-size:1.1rem;margin-top:1rem;">
            Enter a topic above and click <b style="color:#667eea">Search</b> to find relevant research papers.
        </p>
        <p style="font-size:0.85rem;">
            Powered by Sentence Transformers · FAISS · BART · KeyBERT · spaCy
        </p>
    </div>
    """, unsafe_allow_html=True)
