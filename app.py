import core.config  # noqa: F401  (loads .env before anything reads settings)

import html
import re

import streamlit as st

from core.pipeline import STEPS, run_pipeline, to_markdown
from core.rag_engine import stream_answer
from utils.audio_processor import AUDIO_EXTENSIONS, save_uploaded_file

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Recall IQ AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface-2: #1a1a25;
    --border: #2a2a3a;
    --accent: #7c3aed;
    --accent-glow: #9f67ff;
    --accent-2: #06b6d4;
    --text: #e8e8f0;
    --text-muted: #7070a0;
    --success: #10b981;
}

html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
}

.stApp { background: var(--bg) !important; }

/* Grid background */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background-image:
        linear-gradient(rgba(124, 58, 237, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(124, 58, 237, 0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

h1, h2, h3, h4, h5, h6 { font-family: 'Syne', sans-serif !important; }

/* ── Hero ── */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2rem, 5vw, 3.5rem);
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent-glow) 50%, var(--accent-2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}

/* ── Cards: st.container(border=True, key="card_...") ── */
[class*="st-key-card_"] {
    background: var(--surface);
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    border-left: 3px solid var(--accent) !important;
    transition: border-color 0.2s;
}
[class*="st-key-card_"]:hover { border-color: var(--accent) !important; }

.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
}

.session-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
}

/* ── Badges ── */
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.badge-purple { background: rgba(124,58,237,0.2); color: var(--accent-glow); border: 1px solid rgba(124,58,237,0.3); }
.badge-cyan   { background: rgba(6,182,212,0.15); color: var(--accent-2);    border: 1px solid rgba(6,182,212,0.3); }
.badge-green  { background: rgba(16,185,129,0.15); color: var(--success);    border: 1px solid rgba(16,185,129,0.3); }

/* ── Buttons ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--accent), #5b21b6) !important;
    border: none !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    transition: all 0.2s !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 25px rgba(124,58,237,0.4);
}

/* ── Pipeline status (sidebar) ── */
.status-bar {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.6rem 1rem;
    background: var(--surface-2);
    border-radius: 8px;
    margin: 0.4rem 0;
    border: 1px solid var(--border);
    font-size: 0.8rem;
}
.status-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
.dot-done    { background: var(--success); }
.dot-pending { background: var(--border); }

/* ── Transcript box ── */
.transcript-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.25rem;
    font-size: 0.82rem;
    line-height: 1.8;
    max-height: 300px;
    overflow-y: auto;
    color: var(--text-muted);
    white-space: pre-wrap;
    word-break: break-word;
}

hr { border-top: 1px solid var(--border) !important; margin: 1.5rem 0 !important; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
</style>
""", unsafe_allow_html=True)

# ─── Session State ──────────────────────────────────────────────────────────────
st.session_state.setdefault("result", None)
st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("pipeline_steps", {})


# ─── Helpers ────────────────────────────────────────────────────────────────────
def card(key: str, title: str, body_markdown: str) -> None:
    """A styled card. The body is rendered as Markdown with HTML disabled (safe for LLM output)."""
    with st.container(border=True, key=f"card_{key}"):
        st.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
        st.markdown(body_markdown)


def safe_filename(text: str) -> str:
    name = re.sub(r"[^\w\- ]+", "", text).strip().replace(" ", "_")
    return name[:60] or "meeting"


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.6rem">🎬 Recall IQ</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Meeting Intelligence</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<span class="badge badge-purple">Input</span>', unsafe_allow_html=True)
    input_mode = st.radio("Source", ["URL", "Upload file", "Local path"], horizontal=True)

    source = ""
    uploaded = None
    if input_mode == "URL":
        source = st.text_input("YouTube (or other video) URL", placeholder="https://youtube.com/watch?v=...")
    elif input_mode == "Upload file":
        uploaded = st.file_uploader("Audio or video file", type=AUDIO_EXTENSIONS)
    else:
        source = st.text_input("File path on this machine", placeholder=r"C:\recordings\meeting.mp4")

    language = st.selectbox(
        "Spoken language",
        ["english", "hinglish"],
        help="english → local Whisper model · hinglish → Sarvam AI (translated to English)",
    )

    run_btn = st.button("⚡  Analyse", width="stretch", type="primary")

    if st.session_state.result:
        st.markdown("---")
        st.markdown('<span class="badge badge-green">Pipeline Status</span>', unsafe_allow_html=True)
        for key, icon, label in STEPS:
            done = st.session_state.pipeline_steps.get(key) == "done"
            st.markdown(
                f'<div class="status-bar"><div class="status-dot {"dot-done" if done else "dot-pending"}">'
                f'</div><span>{icon} {label}</span></div>',
                unsafe_allow_html=True,
            )

# ─── Main Area ──────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">Recall IQ AI Video Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Transcribe · Summarise · Chat with your meetings</div>', unsafe_allow_html=True)
st.markdown("---")

# ── Run Pipeline ────────────────────────────────────────────────────────────────
if run_btn:
    if uploaded is not None:
        source = save_uploaded_file(uploaded.name, uploaded.getvalue())

    if not source.strip():
        st.error("Please provide a URL, upload a file, or enter a file path.")
    else:
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}
        labels = {key: (icon, label) for key, icon, label in STEPS}

        with st.status("Analysing…", expanded=True) as status:
            def on_step(key: str, state: str) -> None:
                st.session_state.pipeline_steps[key] = state
                icon, label = labels[key]
                if state == "active":
                    status.update(label=f"{icon} {label}…")
                else:
                    status.write(f"✅ {label}")

            try:
                st.session_state.result = run_pipeline(source, language, on_step=on_step)
                status.update(label="Analysis complete", state="complete", expanded=False)
            except Exception as e:  # show any pipeline failure in the UI
                status.update(label="Analysis failed", state="error", expanded=True)
                st.error(f"❌ {e}")

        if st.session_state.result:
            st.rerun()  # redraw the sidebar with the final status

# ── Results ─────────────────────────────────────────────────────────────────────
r = st.session_state.result
if r:
    with st.container(border=True, key="card_title"):
        st.markdown('<div class="card-title">📌 Session Title</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="session-title">{html.escape(r["title"])}</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2], gap="medium")
    with col1:
        card("summary", "📋 Summary", r["summary"])
    with col2:
        with st.expander("📝 Full Transcript", expanded=False):
            st.markdown(f'<div class="transcript-box">{html.escape(r["transcript"])}</div>', unsafe_allow_html=True)

        filename = safe_filename(r["title"])
        st.download_button(
            "⬇️ Download report (.md)", to_markdown(r),
            file_name=f"{filename}.md", mime="text/markdown", width="stretch",
        )
        st.download_button(
            "⬇️ Download transcript (.txt)", r["transcript"],
            file_name=f"{filename}_transcript.txt", mime="text/plain", width="stretch",
        )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        card("actions", "✅ Action Items", r["action_items"])
    with c2:
        card("decisions", "🔑 Key Decisions", r["key_decisions"])
    with c3:
        card("questions", "❓ Open Questions", r["open_questions"])

    st.markdown("---")

    # ── RAG Chat ──────────────────────────────────────────────────────────────
    head_col, clear_col = st.columns([5, 1])
    with head_col:
        st.subheader("💬 Chat with your Meeting")
    with clear_col:
        if st.session_state.chat_history and st.button("🗑️ Clear chat", width="stretch"):
            st.session_state.chat_history = []
            st.rerun()

    if not st.session_state.chat_history:
        st.caption("Ask anything about this meeting, e.g. “What were the main decisions?”")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask about this meeting…"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                answer = st.write_stream(stream_answer(r["rag_chain"], question, st.session_state.chat_history))
            except Exception as e:
                answer = None
                st.error(f"❌ {e}")
        if answer:
            st.session_state.chat_history += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
            st.rerun()  # show the "Clear chat" button right away

else:
    # Empty state
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:5rem 2rem;text-align:center">
        <div style="font-size:4rem;margin-bottom:1rem">🎬</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.5rem;font-weight:700;margin-bottom:0.5rem">
            Ready to Analyse
        </div>
        <div style="color:var(--text-muted);font-size:0.85rem;max-width:380px;line-height:1.7">
            Paste a URL, upload a recording or enter a file path in the sidebar, choose the spoken language,
            and hit <strong>Analyse</strong>.
        </div>
        <div style="margin-top:2rem;display:flex;gap:1rem;flex-wrap:wrap;justify-content:center">
            <span class="badge badge-purple">Transcription</span>
            <span class="badge badge-cyan">Summarisation</span>
            <span class="badge badge-green">RAG Chat</span>
        </div>
    </div>""", unsafe_allow_html=True)
