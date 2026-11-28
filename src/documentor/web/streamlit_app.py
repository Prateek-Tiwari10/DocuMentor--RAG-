"""DocuMentor's web page. It calls the API in the same container (see deploy/start.sh).

Run locally, with the API on port 8000:  streamlit run src/documentor/web/streamlit_app.py
"""
import os

import httpx
import streamlit as st

API = os.environ.get("DOCUMENTOR_API", "http://127.0.0.1:8000")
REPO = "https://github.com/Prateek-Tiwari10/DocuMentor--RAG-"
DOCS_SNAPSHOT = "[langchain-ai/docs @ 2caf896](https://github.com/langchain-ai/docs/tree/2caf896b09c0041dcbac0943774fb88c385314af) (5 Oct 2026)"
EXAMPLES = [
    "How do I add short-term memory to a graph?",
    "How do I stream LLM tokens from inside a node?",
    "How do I pause a graph for human approval with interrupt()?",
    "How do I add a subgraph as a node?",
]
LANGUAGES = {"Auto-detect": "auto", "Python": "python", "JavaScript": "js"}
LANGUAGE_NAMES = {"python": "Python", "js": "JavaScript"}

st.set_page_config(page_title="DocuMentor · LangGraph docs assistant", page_icon="📘", layout="centered")


@st.cache_data(ttl=10, show_spinner=False)
def health() -> dict | None:
    try:
        return httpx.get(f"{API}/api/health", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        return None


def ask(question: str, language: str) -> dict:
    headers = {}
    visitor = st.context.headers.get("X-Client-Ip")
    if visitor:
        headers["X-Client-IP"] = visitor
    try:
        r = httpx.post(f"{API}/api/ask", json={"question": question, "language": language}, headers=headers,
                       timeout=180)
    except httpx.HTTPError:
        return {"error": "The answer service isn't reachable right now. Please try again in a minute."}
    if r.status_code == 200:
        return r.json()
    try:
        detail = r.json().get("detail")
    except ValueError:
        detail = None
    if not isinstance(detail, str):  # 422 validation errors come as a list
        detail = "Please ask a question between 3 and 500 characters." if r.status_code == 422 else \
            "Something went wrong while answering. Please try again."
    return {"error": detail}


def footer(m: dict) -> str:
    t = m.get("timings", {})
    parts = [f"{LANGUAGE_NAMES.get(m['language'], m['language'])} docs ({m['language_reason']})"]
    if t:
        parts.append(f"search {t.get('retrieve_ms', 0):,} ms · answer {t.get('generate_ms', 0):,} ms")
    if m.get("cache_hit"):
        parts.append("cached answer")
    return " · ".join(parts)


def show(m: dict) -> None:
    if m.get("error"):
        st.warning(m["error"])
        return
    if m["refused"]:
        st.info(m["answer"] + " Try rephrasing, or ask about a LangGraph feature.")
    else:
        st.markdown(m["answer"])
    if m["sources"]:
        lines = [f"- **[{s['n']}]** [{s['heading_path']}]({s['url']})" for s in m["sources"]]
        st.markdown("**Sources**\n" + "\n".join(lines))
    st.caption(footer(m))


with st.sidebar:
    language = LANGUAGES[st.radio("Docs language", list(LANGUAGES),
                                  help="Auto-detect picks Python or JavaScript from words like `npm` or `addNode`.")]
    st.markdown("### How it works")
    st.markdown(
        "1. **Language routing** picks the Python or JavaScript docs.\n"
        "2. **Hybrid search**: BM25 keywords and `bge-m3` vectors in Qdrant, merged with Reciprocal Rank Fusion.\n"
        "3. The top 5 sections (at most 3,000 tokens) go to **gpt-oss-120b** on Groq.\n"
        "4. Code checks every `[n]` citation against what the model saw. If the docs don't cover the "
        "question, it says so instead of guessing.")
    st.markdown("### Measured on 30 test questions")
    st.markdown(
        "- Right docs section in the top 5: **28 of 30** (hybrid search)\n"
        "- Faithfulness to the retrieved docs: **0.94**\n"
        "- Out-of-scope questions refused: **5 of 5**")
    st.caption("Faithfulness and refusals were measured before hybrid search was added (Phase 3).")
    st.markdown(f"Docs snapshot: {DOCS_SNAPSHOT}  \n[Source code and full results]({REPO})")
    h = health()
    if h and h.get("status") == "ok":
        st.caption(f"Free-tier demo: {h['questions_left_today']} model calls left today.")

st.title("📘 DocuMentor")
st.markdown("Ask a question about **LangGraph**. Answers come only from the official docs, with sources.")

h = health()
if h is None:
    st.info("Starting up. After a quiet spell the first visit can take a couple of minutes.")
elif h.get("status") == "starting":
    st.info("Loading the search model. This takes about a minute after a restart.")
elif h.get("status") == "error":
    st.error("The demo failed to start. Please try again later.")

if "messages" not in st.session_state:
    st.session_state.messages = []
messages = st.session_state.messages

for m in messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            show(m)

clicked = None
if not messages:
    st.caption("Try one of these, or type your own below. Each question is answered on its own.")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, key=f"example-{i}", width="stretch"):
            clicked = example

question = st.chat_input("Ask about LangGraph…") or clicked
if question:
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the docs and writing an answer…"):
            result = ask(question, language)
        show(result)
    messages.append({"role": "assistant", **result})
    if len(messages) == 2:
        st.rerun()  # redraw without the example buttons now that the chat has started
