# ═══════════════════════════════════════════════════════════════
#  ReAct Agent — app.py
#  LangGraph · Human-in-the-Loop · SqliteSaver · LangSmith
#  7 Tools · RAG · SQLite Auth · Streamlit UI
# ═══════════════════════════════════════════════════════════════
import os
import re
import json
import math
import sqlite3
import hashlib
import uuid
import tempfile
import operator
import requests
import feedparser

from datetime import datetime
from typing import TypedDict, Annotated, Sequence, Optional

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

# ── LangGraph / LangChain ─────────────────────────────────────
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import NodeInterrupt
from langchain_core.messages import (
    BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage,
)
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ── LangSmith ─────────────────────────────────────────────────
from langsmith import Client as LangSmithClient
from langsmith import traceable

# ── RAG ───────────────────────────────────────────────────────
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, CSVLoader, WebBaseLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── DuckDuckGo ────────────────────────────────────────────────
from duckduckgo_search import DDGS

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
# Secrets are injected into os.environ by the notebook cell that
# calls userdata.get() BEFORE launching Streamlit. app.py just
# reads os.environ directly — no Colab userdata calls needed here.

def OPENROUTER_API_KEY() -> str: return os.environ.get("OPENROUTER_API_KEY", "")
def LANGSMITH_API_KEY()  -> str: return os.environ.get("LANGSMITH_API_KEY", "")
def LANGSMITH_PROJECT()  -> str: return os.environ.get("LANGSMITH_PROJECT", "react-agent")

# LangSmith env wiring (must be set before any LangChain call)
def _configure_langsmith() -> bool:
    key = LANGSMITH_API_KEY()
    if not key:
        return False
    os.environ["LANGCHAIN_TRACING_V2"]  = "true"
    os.environ["LANGCHAIN_API_KEY"]     = key
    os.environ["LANGCHAIN_PROJECT"]     = LANGSMITH_PROJECT()
    os.environ["LANGCHAIN_ENDPOINT"]    = "https://api.smith.langchain.com"
    return True

DB_PATH       = "chat_agent.db"
CHECKPOINT_DB = "checkpoints.db"   # SqliteSaver persistence file
MAX_ITER      = 6

# ── Tools that require explicit human approval ─────────────────
# Add / remove tool names here to control what needs approval.
TOOLS_REQUIRING_APPROVAL = {
    "web_search",
    "get_news",
    "get_stock_price",
    "get_currency_exchange",
    "get_weather",
}

# ═══════════════════════════════════════════════════════════════
# DATABASE  (users / conversations / messages)
# ═══════════════════════════════════════════════════════════════
def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id       TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created  TEXT NOT NULL
        )""")
    c.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id        TEXT PRIMARY KEY,
            user_id   TEXT NOT NULL,
            title     TEXT NOT NULL,
            thread_id TEXT,
            created   TEXT NOT NULL,
            updated   TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )""")
    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id              TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            role            TEXT NOT NULL,
            content         TEXT NOT NULL,
            created         TEXT NOT NULL,
            FOREIGN KEY(conversation_id) REFERENCES conversations(id)
        )""")
    # Add thread_id column if upgrading from an older schema
    try:
        c.execute("ALTER TABLE conversations ADD COLUMN thread_id TEXT")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()


def _hash(p: str) -> str:
    return hashlib.sha256(p.encode()).hexdigest()


def create_user(username: str, password: str) -> Optional[str]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        uid = str(uuid.uuid4())
        c.execute("INSERT INTO users VALUES (?,?,?,?)",
                  (uid, username, _hash(password), datetime.now().isoformat()))
        conn.commit()
        return uid
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def authenticate_user(username: str, password: str) -> Optional[str]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id FROM users WHERE username=? AND password=?",
              (username, _hash(password)))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None


def get_conversations(user_id: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id,title,updated,thread_id FROM conversations "
        "WHERE user_id=? ORDER BY updated DESC",
        (user_id,),
    )
    rows = c.fetchall()
    conn.close()
    return rows


def create_conversation(user_id: str, title: str = "New Chat") -> tuple[str, str]:
    """Returns (conv_id, thread_id). thread_id is the LangGraph checkpoint key."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    cid       = str(uuid.uuid4())
    thread_id = str(uuid.uuid4())
    now       = datetime.now().isoformat()
    c.execute("INSERT INTO conversations VALUES (?,?,?,?,?,?)",
              (cid, user_id, title, thread_id, now, now))
    conn.commit()
    conn.close()
    return cid, thread_id


def delete_conversation(conv_id: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM messages WHERE conversation_id=?", (conv_id,))
    c.execute("DELETE FROM conversations WHERE id=?", (conv_id,))
    conn.commit()
    conn.close()


def update_conversation_title(conv_id: str, title: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE conversations SET title=?, updated=? WHERE id=?",
              (title[:60], datetime.now().isoformat(), conv_id))
    conn.commit()
    conn.close()


def save_message(conv_id: str, role: str, content: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    mid = str(uuid.uuid4())
    now = datetime.now().isoformat()
    c.execute("INSERT INTO messages VALUES (?,?,?,?,?)",
              (mid, conv_id, role, content, now))
    c.execute("UPDATE conversations SET updated=? WHERE id=?", (now, conv_id))
    conn.commit()
    conn.close()


def load_messages(conv_id: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT role,content FROM messages WHERE conversation_id=? ORDER BY created",
        (conv_id,),
    )
    rows = c.fetchall()
    conn.close()
    return rows


def get_thread_id(conv_id: str) -> Optional[str]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT thread_id FROM conversations WHERE id=?", (conv_id,))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None

# ═══════════════════════════════════════════════════════════════
# RAG HELPERS
# ═══════════════════════════════════════════════════════════════
def build_documents(uploaded_files, website_url: str):
    docs = []
    for f in uploaded_files:
        suffix = os.path.splitext(f.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(f.getbuffer())
            path = tmp.name
        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(path)
            elif suffix in [".txt", ".md"]:
                loader = TextLoader(path)
            elif suffix == ".csv":
                loader = CSVLoader(path)
            else:
                continue
            docs.extend(loader.load())
        except Exception as e:
            st.warning(f"Could not load {f.name}: {e}")
        finally:
            os.remove(path)
    if website_url:
        try:
            docs.extend(WebBaseLoader(website_url).load())
        except Exception as e:
            st.warning(f"Failed to load URL: {e}")
    return docs


@st.cache_resource
def build_vectorstore(doc_texts: tuple):
    from langchain_core.documents import Document as LCDoc
    docs = [LCDoc(page_content=t, metadata=m) for t, m in doc_texts]
    if not docs:
        return None
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-MiniLM-L3-v2"
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return FAISS.from_documents(splitter.split_documents(docs), embeddings)

# ═══════════════════════════════════════════════════════════════
# TOOLS  (7 total — all free, no extra API keys)
# ═══════════════════════════════════════════════════════════════
@tool
def web_search(query: str) -> str:
    """Search the internet for real-time or factual information.
    REQUIRED for: current events, officeholders, prices, statistics,
    'who is', 'what is', 'when did', anything that may have changed
    after the model's training cutoff. Never answer these from memory."""
    try:
        results = DDGS().text(query, max_results=5)
        if not results:
            return f"No results found for: {query}"
        return "\n\n".join(
            f"Title: {r.get('title','')}\nSnippet: {r.get('body','')}\nLink: {r.get('href','')}"
            for r in results
        )
    except Exception as e:
        return f"Web search error: {e}"


@tool
def get_news(topic: str) -> str:
    """Fetch the latest news headlines (last 24 hours) on any topic.
    REQUIRED for all news-related queries."""
    try:
        import urllib.parse
        url = (
            "https://news.google.com/rss/search"
            f"?q={urllib.parse.quote(topic + ' when:1d')}&hl=en-IN&gl=IN&ceid=IN:en"
        )
        feed = feedparser.parse(url)
        if not feed.entries:
            return f"No recent news found for '{topic}'."
        articles = []
        for entry in feed.entries[:5]:
            pub = ""
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                pub = datetime(*entry.published_parsed[:6]).strftime("%Y-%m-%d %H:%M")
            articles.append(f"Title: {entry.title}\nPublished: {pub}\nLink: {entry.link}")
        return "\n\n---\n\n".join(articles)
    except Exception as e:
        return f"News error: {e}"


@tool
def get_stock_price(symbol: str) -> str:
    """Get the current stock price for a ticker symbol (e.g. AAPL, TSLA, RELIANCE.NS).
    Uses Yahoo Finance — no API key needed."""
    try:
        sym  = symbol.upper().strip()
        meta = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
            headers={"User-Agent": "Mozilla/5.0"}, timeout=10,
        ).json()["chart"]["result"][0]["meta"]
        price      = meta.get("regularMarketPrice", "N/A")
        prev_close = meta.get("chartPreviousClose", "N/A")
        currency   = meta.get("currency", "USD")
        name       = meta.get("shortName", sym)
        exchange   = meta.get("exchangeName", "N/A")
        if price != "N/A" and prev_close != "N/A":
            change = round(float(price) - float(prev_close), 2)
            pct    = round((change / float(prev_close)) * 100, 2)
        else:
            change = pct = "N/A"
        return (
            f"📈 {name} ({sym})\n"
            f"Exchange:   {exchange}\n"
            f"Price:      {price} {currency}\n"
            f"Prev Close: {prev_close} {currency}\n"
            f"Change:     {change} ({pct}%)"
        )
    except Exception as e:
        return f"Stock lookup error for '{symbol}': {e}"


@tool
def get_currency_exchange(base: str, target: str, amount: float = 1.0) -> str:
    """Convert between currencies using Frankfurter API (free, no key needed).
    Example: base='USD', target='INR', amount=100"""
    try:
        b, t = base.upper().strip(), target.upper().strip()
        data = requests.get(
            f"https://api.frankfurter.app/latest?from={b}&to={t}", timeout=10
        ).json()
        if "rates" not in data:
            return f"Could not fetch rate for {b} → {t}. Check currency codes."
        rate      = data["rates"][t]
        converted = round(amount * rate, 4)
        return (
            f"💱 Currency Exchange ({data.get('date','today')})\n"
            f"{amount} {b} = {converted} {t}\n"
            f"Rate: 1 {b} = {rate} {t}"
        )
    except Exception as e:
        return f"Currency exchange error: {e}"


@tool
def get_weather(city: str) -> str:
    """Get current weather for any city using Open-Meteo (free, no key needed).
    REQUIRED for all weather queries — temp, forecast, rain, humidity, wind."""
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1}, timeout=8,
        ).json()
        if "results" not in geo:
            return f"City '{city}' not found."
        loc      = geo["results"][0]
        lat, lon = loc["latitude"], loc["longitude"]
        name     = f"{loc['name']}, {loc['country']}"
        w = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": lat, "longitude": lon, "current_weather": True},
            timeout=8,
        ).json().get("current_weather", {})
        if not w:
            return "Weather data unavailable."
        return (
            f"🌤 Weather in {name}\n"
            f"Temperature: {w['temperature']}°C\n"
            f"Wind Speed:  {w['windspeed']} km/h\n"
            f"Weather Code: {w['weathercode']}"
        )
    except Exception as e:
        return f"Weather error: {e}"


@tool
def rag_search(query: str) -> str:
    """Search the user's uploaded documents / knowledge base using semantic similarity.
    Use whenever the user asks about content from their own uploaded files."""
    vs = st.session_state.get("vectorstore")
    if vs is None:
        return "No knowledge base loaded. Ask the user to upload documents first."
    docs = vs.as_retriever(search_kwargs={"k": 4}).invoke(query)
    if not docs:
        return "No relevant content found in the uploaded documents."
    st.session_state["last_docs"] = docs
    return "\n\n---\n\n".join(
        f"[Chunk {i+1}]\n{d.page_content}" for i, d in enumerate(docs)
    )


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely.
    Supports: +, -, *, /, **, sqrt, log, sin, cos, tan, pi, e, round, abs, etc.
    Example: 'round(sqrt(144) + pi, 4)'"""
    safe_ns = {
        "__builtins__": {},
        **{k: getattr(math, k) for k in dir(math) if not k.startswith("_")},
        "abs": abs, "round": round, "min": min, "max": max,
    }
    try:
        expr   = re.sub(r"```.*?```", "", expression, flags=re.DOTALL).strip()
        result = eval(expr, safe_ns)  # noqa: S307
        return f"Result: {result}"
    except Exception as e:
        return f"Calculation error: {e}"


# ── Tool registry ──────────────────────────────────────────────
TOOLS = [
    web_search, get_news, get_stock_price, get_currency_exchange,
    get_weather, rag_search, calculator,
]

# ═══════════════════════════════════════════════════════════════
# LLM FACTORY
# ═══════════════════════════════════════════════════════════════
def get_llm(temperature: float = 0.1) -> ChatOpenAI:
    key = OPENROUTER_API_KEY()
    if not key:
        st.error("⚠️ OPENROUTER_API_KEY not set. Add it to Colab Secrets.")
        st.stop()
    return ChatOpenAI(
        model="openai/gpt-4o-mini",
        openai_api_key=key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=temperature,
        max_tokens=1024,
    )

# ═══════════════════════════════════════════════════════════════
# AGENT STATE
# ═══════════════════════════════════════════════════════════════
class AgentState(TypedDict):
    messages:          Annotated[Sequence[BaseMessage], operator.add]
    validation_passed: bool
    validation_note:   str

# ═══════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ═══════════════════════════════════════════════════════════════
SYSTEM_PROMPT = """You are a highly capable AI assistant with access to real-time tools:

- web_search            → Search the internet for any live or factual info
- get_news              → Fetch latest news headlines (last 24 h) on any topic
- get_stock_price       → Get live stock prices by ticker symbol
- get_currency_exchange → Convert between currencies
- get_weather           → Get current weather for any city
- rag_search            → Search the user's uploaded documents
- calculator            → Evaluate math expressions safely

## STRICT RULES — follow without exception:

1. NEVER answer from memory for anything time-sensitive:
   - Current officeholders (PM, CM, President, CEO …)
   - Prices, rates, scores, rankings, statistics
   - Recent events, news, policies, appointments
   - Any query with: current, now, today, latest, recent, who is, still …

2. ALWAYS call web_search first for questions about people in public roles,
   facts that may have changed since 2023, or current affairs.

3. Tool selection:
   uploaded docs    → rag_search
   math             → calculator
   weather          → get_weather
   stocks           → get_stock_price
   currency         → get_currency_exchange
   news             → get_news
   everything else  → web_search

4. Synthesize tool results into a clear, well-structured, human-readable
   response. Use bullet points and emojis where appropriate."""

# ═══════════════════════════════════════════════════════════════
# HUMAN-IN-THE-LOOP  — approval node
# ═══════════════════════════════════════════════════════════════
def human_approval_node(state: AgentState) -> dict:
    """
    Interrupts the graph when the last AIMessage contains tool_calls that
    require human approval (defined in TOOLS_REQUIRING_APPROVAL).

    How it works:
    - If HITL is disabled in session state → pass through immediately.
    - If all pending tool calls are for safe tools (rag_search, calculator)
      → pass through immediately.
    - Otherwise → raise NodeInterrupt, which pauses the graph at this node.
      The Streamlit UI then shows an approval panel. When the user clicks
      Approve or Reject the graph is resumed or the tool calls are cancelled.
    """
    # Skip HITL if user turned it off
    if not st.session_state.get("hitl_enabled", True):
        return {}

    last = state["messages"][-1]
    if not (isinstance(last, AIMessage) and getattr(last, "tool_calls", None)):
        return {}

    # Check if any pending call needs approval
    needs_approval = any(
        tc["name"] in TOOLS_REQUIRING_APPROVAL
        for tc in last.tool_calls
    )
    if not needs_approval:
        return {}

    # Pause — the UI will resume or cancel via graph.invoke with updated state
    tool_summary = ", ".join(
        f"{tc['name']}({list(tc['args'].values())[0] if tc['args'] else ''})"
        for tc in last.tool_calls
    )
    raise NodeInterrupt(
        f"Approval required for: {tool_summary}"
    )

# ═══════════════════════════════════════════════════════════════
# GRAPH NODES
# ═══════════════════════════════════════════════════════════════
def agent_node(state: AgentState) -> dict:
    """Reasoning node. Forces at least one tool call on the first turn."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])
    tool_results_so_far = sum(
        1 for m in state["messages"] if isinstance(m, ToolMessage)
    )
    if tool_results_so_far == 0:
        llm = get_llm().bind_tools(TOOLS, tool_choice="required")
    else:
        llm = get_llm().bind_tools(TOOLS)
    response = llm.invoke(messages)
    return {"messages": [response]}


def validate_node(state: AgentState) -> dict:
    """Quality gate: rejects empty, error-only, or raw-JSON responses."""
    last    = state["messages"][-1]
    content = getattr(last, "content", str(last))
    issues  = []
    if not content or len(content.strip()) < 5:
        issues.append("Response is empty or too short.")
    if "error" in content.lower() and len(content) < 80:
        issues.append("Response may contain only an error message.")
    stripped = content.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            json.loads(stripped)
            issues.append("Response is raw JSON, not a human-readable answer.")
        except Exception:
            pass
    if issues:
        return {"validation_passed": False, "validation_note": " | ".join(issues)}
    return {"validation_passed": True, "validation_note": "OK"}


def fix_response_node(state: AgentState) -> dict:
    """Rewrites the response when validation fails."""
    note = state.get("validation_note", "")
    last = state["messages"][-1]
    fix_prompt = (
        f"Your previous response had an issue: {note}\n"
        f"Previous response: {last.content}\n"
        "Please rewrite it as a helpful, complete, human-readable answer."
    )
    messages = (
        [SystemMessage(content=SYSTEM_PROMPT)]
        + list(state["messages"])
        + [HumanMessage(content=fix_prompt)]
    )
    response = get_llm().invoke(messages)
    return {"messages": [response], "validation_passed": True, "validation_note": "Fixed"}

# ═══════════════════════════════════════════════════════════════
# GRAPH ROUTING
# ═══════════════════════════════════════════════════════════════
def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    tool_rounds = sum(
        1 for m in state["messages"]
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)
    )
    if (
        tool_rounds < MAX_ITER
        and isinstance(last, AIMessage)
        and getattr(last, "tool_calls", None)
    ):
        return "human_approval"   # always pass through approval node first
    return "validate"


def after_validate(state: AgentState) -> str:
    return "end" if state.get("validation_passed", True) else "fix"

# ═══════════════════════════════════════════════════════════════
# CHECKPOINTER  (SqliteSaver — persistent memory)
# ═══════════════════════════════════════════════════════════════
@st.cache_resource
def get_checkpointer():
    """
    Returns a SqliteSaver backed by a local SQLite file.
    This persists the full message history for every thread_id across
    Streamlit reruns and even Colab runtime restarts (if the file survives).
    """
    return SqliteSaver.from_conn_string(CHECKPOINT_DB)

# ═══════════════════════════════════════════════════════════════
# BUILD LANGGRAPH GRAPH
# ═══════════════════════════════════════════════════════════════
@st.cache_resource
def build_graph():
    """
    Graph topology:
        agent → human_approval → tools → agent   (ReAct loop)
                     ↓ interrupt (HITL)
        agent → validate → end
                    ↓ fail
                   fix → end
    """
    checkpointer = get_checkpointer()
    tool_node    = ToolNode(TOOLS)
    graph        = StateGraph(AgentState)

    # Nodes
    graph.add_node("agent",          agent_node)
    graph.add_node("human_approval", human_approval_node)
    graph.add_node("tools",          tool_node)
    graph.add_node("validate",       validate_node)
    graph.add_node("fix",            fix_response_node)

    # Entry
    graph.set_entry_point("agent")

    # Edges
    graph.add_conditional_edges(
        "agent", should_continue,
        {"human_approval": "human_approval", "validate": "validate"},
    )
    graph.add_edge("human_approval", "tools")   # approval passes → execute tools
    graph.add_edge("tools", "agent")            # observe → reason again
    graph.add_conditional_edges(
        "validate", after_validate,
        {"end": END, "fix": "fix"},
    )
    graph.add_edge("fix", END)

    # Compile with checkpointer (enables memory) and interrupt before approval
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_approval"],
    )

# ═══════════════════════════════════════════════════════════════
# AGENT RUNNER
# ═══════════════════════════════════════════════════════════════
@traceable(name="run_agent")
def run_agent(
    user_input: str,
    thread_id:  str,
) -> tuple[str, str, list]:
    """
    Stream the graph for one user turn using thread_id as the checkpoint key.
    The SqliteSaver automatically restores the full message history for
    this thread, so we only need to pass the new HumanMessage.

    Returns
    -------
    response_text  : str   — final answer (empty string if interrupted for HITL)
    validator_note : str   — empty or a note when fix_response was triggered
    pending_calls  : list  — tool_calls waiting for approval (empty if none)
    """
    config = {"configurable": {"thread_id": thread_id}}
    graph  = build_graph()

    # Run until interrupt or completion
    result = graph.invoke(
        {
            "messages":          [HumanMessage(content=user_input)],
            "validation_passed": True,
            "validation_note":   "",
        },
        config=config,
    )

    # Check if we're paused at human_approval
    snapshot = graph.get_state(config)
    if snapshot.next and "human_approval" in snapshot.next:
        # Extract pending tool calls for the UI to display
        last_ai = next(
            (m for m in reversed(snapshot.values["messages"])
             if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)),
            None,
        )
        pending = last_ai.tool_calls if last_ai else []
        return "", "", pending

    # Normal completion
    final_msg     = result["messages"][-1]
    response_text = getattr(final_msg, "content", str(final_msg))
    note          = result.get("validation_note", "")
    validator_note = note if note not in ("", "OK") else ""
    return response_text, validator_note, []


@traceable(name="resume_after_approval")
def resume_after_approval(thread_id: str, approved: bool) -> tuple[str, str]:
    """
    Resume the interrupted graph after the user clicks Approve or Reject.

    If approved  → continue from human_approval node → tools execute
    If rejected  → inject a ToolMessage cancellation for each pending call,
                   skip to validate so the agent still gives a response.
    """
    config   = {"configurable": {"thread_id": thread_id}}
    graph    = build_graph()
    snapshot = graph.get_state(config)

    if approved:
        # Simply resume — human_approval_node will pass through (HITL already fired)
        result = graph.invoke(None, config=config)
    else:
        # Inject cancellation ToolMessages for every pending tool call
        last_ai = next(
            (m for m in reversed(snapshot.values["messages"])
             if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)),
            None,
        )
        cancel_msgs = []
        if last_ai:
            for tc in last_ai.tool_calls:
                cancel_msgs.append(
                    ToolMessage(
                        content="Tool call was rejected by the user.",
                        tool_call_id=tc["id"],
                    )
                )
        # Update state with cancellations then jump past approval to validate
        graph.update_state(
            config,
            {"messages": cancel_msgs},
            as_node="human_approval",
        )
        result = graph.invoke(None, config=config)

    final_msg     = result["messages"][-1]
    response_text = getattr(final_msg, "content", str(final_msg))
    note          = result.get("validation_note", "")
    validator_note = note if note not in ("", "OK") else ""
    return response_text, validator_note

# ═══════════════════════════════════════════════════════════════
# LANGSMITH HELPER
# ═══════════════════════════════════════════════════════════════
def get_langsmith_run_url(thread_id: str) -> Optional[str]:
    """Return a LangSmith trace URL for the latest run on this thread, if available."""
    try:
        key = LANGSMITH_API_KEY()
        if not key:
            return None
        client  = LangSmithClient(api_key=key)
        project = LANGSMITH_PROJECT()
        runs    = list(client.list_runs(
            project_name=project,
            filter=f'eq(metadata_key, "thread_id") and eq(metadata_value, "{thread_id}")',
            limit=1,
        ))
        if runs:
            return f"https://smith.langchain.com/o/~/projects/p/{project}/r/{runs[0].id}"
    except Exception:
        pass
    return None

# ═══════════════════════════════════════════════════════════════
# STREAMLIT UI — Auth
# ═══════════════════════════════════════════════════════════════
def render_auth_page():
    st.markdown("""
    <style>
    .auth-title{font-size:2.2rem;font-weight:700;text-align:center;margin-bottom:.3rem}
    .auth-sub  {text-align:center;color:#888;margin-bottom:2rem;font-size:.95rem}
    </style>""", unsafe_allow_html=True)

    col = st.columns([1, 1.4, 1])[1]
    with col:
        st.markdown('<div class="auth-title">🤖 ReAct Agent</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="auth-sub">Human-in-the-loop · Persistent memory · LangSmith</div>',
            unsafe_allow_html=True,
        )
        tab_login, tab_signup = st.tabs(["🔐 Login", "📝 Sign Up"])

        with tab_login:
            with st.form("login_form"):
                uname = st.text_input("Username")
                pwd   = st.text_input("Password", type="password")
                if st.form_submit_button("Login", use_container_width=True, type="primary"):
                    if uname and pwd:
                        uid = authenticate_user(uname, pwd)
                        if uid:
                            st.session_state.update(
                                user_id=uid, username=uname, logged_in=True
                            )
                            st.rerun()
                        else:
                            st.error("❌ Invalid username or password.")
                    else:
                        st.warning("Please fill in both fields.")

        with tab_signup:
            with st.form("signup_form"):
                new_u  = st.text_input("Choose a username")
                new_p  = st.text_input("Choose a password", type="password")
                new_p2 = st.text_input("Confirm password",  type="password")
                if st.form_submit_button("Create Account", use_container_width=True, type="primary"):
                    if not new_u or not new_p:
                        st.warning("Please fill in all fields.")
                    elif len(new_p) < 6:
                        st.warning("Password must be at least 6 characters.")
                    elif new_p != new_p2:
                        st.error("❌ Passwords do not match.")
                    else:
                        uid = create_user(new_u, new_p)
                        if uid:
                            st.success("✅ Account created! Please login.")
                        else:
                            st.error("❌ Username already taken.")

# ═══════════════════════════════════════════════════════════════
# STREAMLIT UI — Sidebar
# ═══════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown(f"### 👤 {st.session_state.username}")
        st.divider()

        c1, c2 = st.columns(2)
        with c1:
            if st.button("➕ New Chat", use_container_width=True, type="primary"):
                cid, tid = create_conversation(st.session_state.user_id)
                st.session_state.update(
                    current_conv_id=cid,
                    current_thread_id=tid,
                    chat_history=[],
                    pending_tool_calls=[],
                )
                st.rerun()
        with c2:
            if st.button("🚪 Logout", use_container_width=True):
                for k in ["logged_in", "user_id", "username",
                          "current_conv_id", "current_thread_id",
                          "chat_history", "pending_tool_calls"]:
                    st.session_state.pop(k, None)
                st.rerun()

        # ── HITL toggle ───────────────────────────────────────
        st.divider()
        st.subheader("⚙️ Settings")
        hitl = st.toggle(
            "Human-in-the-loop approval",
            value=st.session_state.get("hitl_enabled", True),
            help=(
                "When ON, the agent will pause and ask for your approval "
                "before calling web_search, get_news, get_stock_price, "
                "get_currency_exchange, or get_weather."
            ),
        )
        st.session_state.hitl_enabled = hitl

        # ── LangSmith status ──────────────────────────────────
        ls_active = _configure_langsmith()
        if ls_active:
            st.success("🔭 LangSmith tracing ON", icon="✅")
            st.caption(f"Project: `{LANGSMITH_PROJECT()}`")
        else:
            st.warning("LangSmith OFF — add LANGSMITH_API_KEY to enable tracing.")

        # ── Knowledge base ────────────────────────────────────
        st.divider()
        st.subheader("📁 Knowledge Base")
        files = st.file_uploader(
            "Upload docs", type=["pdf", "csv", "txt", "md"],
            accept_multiple_files=True,
        )
        url = st.text_input("Or paste a URL")
        if st.button("Process", use_container_width=True):
            with st.spinner("Indexing…"):
                raw = build_documents(files or [], url.strip())
                if raw:
                    doc_texts = tuple((d.page_content, d.metadata) for d in raw)
                    st.session_state.vectorstore = build_vectorstore(doc_texts)
                    st.success(f"✅ Indexed {len(raw)} chunks.")
                else:
                    st.warning("No content found.")
        kb = "✅ Loaded" if st.session_state.get("vectorstore") else "⚠️ None"
        st.caption(f"Knowledge base: {kb}")

        # ── Conversation list ─────────────────────────────────
        st.divider()
        st.markdown("**💬 Conversations**")
        convs = get_conversations(st.session_state.user_id)
        if not convs:
            st.caption("No conversations yet.")

        for cid, title, _, tid in convs:
            active = cid == st.session_state.get("current_conv_id")
            ca, cb = st.columns([4, 1])
            with ca:
                label = f"{'▶ ' if active else ''}{title}"
                if st.button(label, key=f"conv_{cid}", use_container_width=True,
                             type="primary" if active else "secondary"):
                    rows = load_messages(cid)
                    st.session_state.update(
                        current_conv_id=cid,
                        current_thread_id=tid,
                        chat_history=[{"role": r, "content": c} for r, c in rows],
                        pending_tool_calls=[],
                    )
                    st.rerun()
            with cb:
                if st.button("🗑", key=f"del_{cid}", help="Delete"):
                    delete_conversation(cid)
                    if st.session_state.get("current_conv_id") == cid:
                        st.session_state.update(
                            current_conv_id=None,
                            current_thread_id=None,
                            chat_history=[],
                            pending_tool_calls=[],
                        )
                    st.rerun()

# ═══════════════════════════════════════════════════════════════
# STREAMLIT UI — HITL Approval Panel
# ═══════════════════════════════════════════════════════════════
def render_approval_panel():
    """
    Shown when the graph is paused waiting for human approval.
    Displays each pending tool call with its arguments, then
    Approve / Reject buttons that resume the graph.
    """
    pending = st.session_state.get("pending_tool_calls", [])
    if not pending:
        return

    st.warning("⏸️ **Agent paused — approval required before calling external tools.**")

    with st.container(border=True):
        st.markdown("#### 🔍 Pending tool calls")
        for i, tc in enumerate(pending, 1):
            tool_icon = {
                "web_search":            "🌐",
                "get_news":              "📰",
                "get_stock_price":       "📈",
                "get_currency_exchange": "💱",
                "get_weather":           "🌤",
                "rag_search":            "📄",
                "calculator":            "🔢",
            }.get(tc["name"], "🔧")
            st.markdown(f"**{i}. {tool_icon} `{tc['name']}`**")
            st.json(tc["args"], expanded=False)

        st.markdown("---")
        col_approve, col_reject = st.columns(2)
        with col_approve:
            if st.button("✅ Approve & Run", use_container_width=True, type="primary"):
                with st.spinner("Running approved tools…"):
                    thread_id = st.session_state.current_thread_id
                    response_text, validator_note = resume_after_approval(
                        thread_id, approved=True
                    )
                _finish_turn(response_text, validator_note)
        with col_reject:
            if st.button("❌ Reject", use_container_width=True):
                with st.spinner("Cancelling tool calls…"):
                    thread_id = st.session_state.current_thread_id
                    response_text, validator_note = resume_after_approval(
                        thread_id, approved=False
                    )
                _finish_turn(response_text, validator_note)


def _finish_turn(response_text: str, validator_note: str):
    """Save assistant response and clear pending state."""
    if validator_note:
        response_text += f"\n\n---\n*🔍 Validator: {validator_note}*"
    conv_id = st.session_state.current_conv_id
    save_message(conv_id, "assistant", response_text)
    st.session_state.chat_history.append({"role": "assistant", "content": response_text})
    st.session_state.pending_tool_calls = []
    st.rerun()

# ═══════════════════════════════════════════════════════════════
# STREAMLIT UI — Chat page
# ═══════════════════════════════════════════════════════════════
def render_chat_page():
    render_sidebar()

    st.title("🤖 ReAct Agent")
    st.caption(
        "Human-in-the-loop · Persistent memory · LangSmith · "
        "🔍 Web · 📰 News · 📈 Stocks · 💱 Currency · 🌤 Weather · 📄 RAG · 🔢 Calc"
    )

    if not OPENROUTER_API_KEY():
        st.error(
            "⚠️ **OPENROUTER_API_KEY is not set.**\n\n"
            "Add it to Colab Secrets or `.streamlit/secrets.toml`:\n"
            "```\nOPENROUTER_API_KEY = \"sk-or-...\"\n```"
        )
        return

    if not st.session_state.get("current_conv_id"):
        st.info("👈 Click **➕ New Chat** in the sidebar to begin.")
        return

    # ── Render chat history ───────────────────────────────────
    for msg in st.session_state.get("chat_history", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── RAG source chunks ─────────────────────────────────────
    if st.session_state.get("last_docs"):
        with st.expander("📄 Retrieved document chunks", expanded=False):
            for i, d in enumerate(st.session_state.last_docs, 1):
                src = d.metadata.get("source", "unknown")
                st.markdown(f"**Chunk {i}** — `{os.path.basename(str(src))}`")
                st.text(d.page_content[:400])
                st.divider()

    # ── HITL approval panel (shown when graph is paused) ──────
    render_approval_panel()

    # ── LangSmith trace link ──────────────────────────────────
    tid = st.session_state.get("current_thread_id")
    if tid and LANGSMITH_API_KEY():
        trace_url = get_langsmith_run_url(tid)
        if trace_url:
            st.caption(f"[🔭 View LangSmith trace]({trace_url})")

    # ── Chat input (disabled while waiting for approval) ──────
    waiting = bool(st.session_state.get("pending_tool_calls"))
    user_input = st.chat_input(
        "Ask anything — stocks, weather, news, docs, math …",
        disabled=waiting,
    )
    if not user_input:
        return

    conv_id   = st.session_state.current_conv_id
    thread_id = st.session_state.current_thread_id

    if not load_messages(conv_id):
        update_conversation_title(conv_id, user_input[:55])

    with st.chat_message("user"):
        st.markdown(user_input)
    save_message(conv_id, "user", user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking and using tools…"):
            try:
                response_text, validator_note, pending_calls = run_agent(
                    user_input, thread_id
                )
            except Exception as e:
                response_text  = f"❌ Agent error: {e}\n\nPlease check your API key."
                validator_note = ""
                pending_calls  = []

    # ── Paused for HITL ───────────────────────────────────────
    if pending_calls:
        st.session_state.pending_tool_calls = pending_calls
        st.rerun()

    # ── Normal completion ─────────────────────────────────────
    if validator_note:
        response_text += f"\n\n---\n*🔍 Validator: {validator_note}*"
    with st.chat_message("assistant"):
        st.markdown(response_text)
    save_message(conv_id, "assistant", response_text)
    st.session_state.chat_history.append({"role": "assistant", "content": response_text})

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    st.set_page_config(
        page_title="ReAct Agent",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown("""
    <style>
    #MainMenu{visibility:hidden}
    footer{visibility:hidden}
    .stChatMessage{border-radius:12px}
    </style>""", unsafe_allow_html=True)

    _configure_langsmith()
    init_db()

    defaults = {
        "logged_in":          False,
        "user_id":            None,
        "username":           None,
        "current_conv_id":    None,
        "current_thread_id":  None,
        "chat_history":       [],
        "vectorstore":        None,
        "last_docs":          [],
        "pending_tool_calls": [],
        "hitl_enabled":       True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if not st.session_state.logged_in:
        render_auth_page()
    else:
        render_chat_page()


if __name__ == "__main__":
    main()
