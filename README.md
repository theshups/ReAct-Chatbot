# 🤖 ReAct Agent — LangGraph Agentic Chatbot

A production-style conversational AI agent built with **LangGraph**, featuring Human-in-the-Loop approval, persistent memory via SQLite checkpointing, LangSmith observability, and 7 real-time tools — all served through a Streamlit UI running on Google Colab.

---

## 📌 Project Overview

This project implements a **ReAct (Reasoning + Acting)** agent using LangGraph's `StateGraph`. Unlike a standard RAG chatbot that simply retrieves documents and calls an LLM once, this agent:

- **Reasons** before acting — decides which tool to call based on the query
- **Acts** by calling one or more tools (web search, news, stocks, weather, currency, RAG, calculator)
- **Observes** the tool result and reasons again, looping until it has enough information
- **Validates** its own final response before showing it to the user
- **Pauses** mid-execution to ask for human approval before calling external APIs
- **Remembers** full conversation history across sessions using a SQLite checkpointer
- **Traces** every run to LangSmith for debugging and observability

| Feature | Implementation |
|---|---|
| Agent framework | LangGraph `StateGraph` |
| LLM | OpenAI GPT-4o-mini via OpenRouter |
| Memory / Persistence | `SqliteSaver` (LangGraph checkpoint) |
| Human-in-the-Loop | `NodeInterrupt` + `interrupt_before` |
| Observability | LangSmith + `@traceable` |
| Embeddings | `paraphrase-MiniLM-L3-v2` (HuggingFace) |
| Vector store | FAISS |
| UI | Streamlit |
| Auth | SQLite (SHA-256 hashed passwords) |

---

## 🏗️ Graph Architecture

### State

The graph carries a single typed state object (`AgentState`) through every node:

```python
class AgentState(TypedDict):
    messages:          Annotated[Sequence[BaseMessage], operator.add]
    validation_passed: bool
    validation_note:   str
```

| Field | Type | Purpose |
|---|---|---|
| `messages` | `Sequence[BaseMessage]` | Full conversation — human, AI, and tool messages. Uses `operator.add` so each node appends rather than overwrites. |
| `validation_passed` | `bool` | Set by `validate_node`. Tells the router whether to end or send to `fix_response_node`. |
| `validation_note` | `str` | Human-readable reason if validation failed (e.g. "Response is empty"). |

---

### Nodes

| Node | Function | What it does |
|---|---|---|
| `agent` | `agent_node` | Core reasoning step. Calls the LLM with all tools bound. On the very first turn forces a tool call (`tool_choice="required"`). On subsequent turns the LLM decides freely. |
| `human_approval` | `human_approval_node` | Checks if any pending tool call is in `TOOLS_REQUIRING_APPROVAL`. If yes, raises `NodeInterrupt` to pause the graph — the Streamlit UI then shows an Approve / Reject panel. Passes through instantly if HITL is disabled or only safe tools (RAG, calculator) are called. |
| `tools` | `ToolNode(TOOLS)` | LangGraph's built-in parallel tool executor. Runs all tool calls from the last AIMessage and appends `ToolMessage` results to state. |
| `validate` | `validate_node` | Quality gate on the final AI response. Rejects: empty responses, error-only messages, raw JSON leaked from tools. Sets `validation_passed` and `validation_note`. |
| `fix` | `fix_response_node` | Called only when validation fails. Sends the bad response back to the LLM with a repair prompt and replaces it with a clean answer. |

---

### Edges

```
                    ┌─────────────────────────────────────┐
                    │                                     │
          ┌─────────▼──────────┐                         │
          │       agent        │  (entry point)           │
          └─────────┬──────────┘                         │
                    │                                     │
        ┌───────────┴────────────┐                        │
        │ should_continue()      │                        │
        │                        │                        │
   tool_calls?              no tool_calls                 │
   & under MAX_ITER         or MAX_ITER hit               │
        │                        │                        │
        ▼                        ▼                        │
┌───────────────┐        ┌───────────────┐               │
│ human_approval│        │   validate    │               │
│   (INTERRUPT) │        └───────┬───────┘               │
└───────┬───────┘                │                        │
        │                after_validate()                 │
        ▼                        │                        │
  ┌─────────┐           ┌────────┴────────┐               │
  │  tools  │           │                 │               │
  └────┬────┘        passed            failed             │
       │                │                 │               │
       └────────────────┘                 ▼               │
       (loop back to agent)          ┌─────────┐          │
                                     │   fix   │          │
                                     └────┬────┘          │
                                          │               │
                                         END ─────────────┘
```

| Edge type | From → To | Condition |
|---|---|---|
| Conditional | `agent` → `human_approval` | Last message has tool_calls AND iterations < MAX_ITER |
| Conditional | `agent` → `validate` | No tool_calls OR iterations ≥ MAX_ITER |
| Fixed | `human_approval` → `tools` | Always (after approval passes) |
| Fixed | `tools` → `agent` | Always (ReAct loop: observe → reason again) |
| Conditional | `validate` → `END` | `validation_passed == True` |
| Conditional | `validate` → `fix` | `validation_passed == False` |
| Fixed | `fix` → `END` | Always |

The graph is compiled with:
```python
graph.compile(
    checkpointer=SqliteSaver.from_conn_string("checkpoints.db"),
    interrupt_before=["human_approval"],
)
```

`interrupt_before=["human_approval"]` tells LangGraph to pause execution and save state **before** entering the `human_approval` node. The graph can then be resumed later by calling `graph.invoke(None, config=config)`.

---

## ⚙️ Environment Variables

All secrets are loaded in **Cell 2** of the notebook using `google.colab.userdata` and written into `os.environ` before Streamlit launches. `app.py` reads them with plain `os.environ.get()`.

### Required

| Secret name | Where to get it | Used for |
|---|---|---|
| `OPENROUTER_API_KEY` | [openrouter.ai/keys](https://openrouter.ai/keys) — free tier available | LLM inference (GPT-4o-mini) |

### Optional (for LangSmith tracing)

| Secret name | Where to get it | Used for |
|---|---|---|
| `LANGSMITH_API_KEY` | [smith.langchain.com](https://smith.langchain.com) → Settings → API Keys | Enabling trace collection |
| `LANGSMITH_PROJECT` | Any string you choose, e.g. `react-agent` | Grouping traces in the dashboard |

### How to add secrets in Colab

1. Click the **🔑 key icon** in the left sidebar (labelled "Secrets")
2. Click **+ Add new secret**
3. Enter the name exactly as shown above
4. Paste your key as the value
5. Toggle **Notebook access** to ON
6. Repeat for each secret

---

## 🚀 How to Run

**Step 1 — Open the notebook in Google Colab**

Upload `RAGLANGCHAINCHATBOT.ipynb` to [colab.research.google.com](https://colab.research.google.com) or open it directly from Google Drive.

**Step 2 — Set runtime to GPU (optional, speeds up embeddings)**

`Runtime` → `Change runtime type` → `T4 GPU`

**Step 3 — Add your secrets**

Add `OPENROUTER_API_KEY` (and optionally `LANGSMITH_API_KEY`) via the 🔑 Secrets panel.

**Step 4 — Run all cells in order**

```
Cell 1  →  Install all packages
Cell 2  →  Load secrets into os.environ
Cell 3a →  Write app.py
Cell 3b →  Write .streamlit/config.toml
Cell 4  →  Launch Streamlit + open ngrok tunnel
```

**Step 5 — Open the public URL**

Cell 4 prints a URL like:
```
🌐 Open your ReAct Chatbot here: https://xxxx.ngrok-free.app
```

Open it, sign up, create a new chat, and start asking questions.

**Step 6 — Stop the app**

Run Cell 5 to kill the Streamlit process and close the ngrok tunnel.

---

## 💬 Sample Interaction Traces

### Trace 1 — Web search with HITL approval

```
User:    Who is the current Prime Minister of India?

Agent thinks:  This is a current officeholder — must use web_search.
               [Prepares tool call: web_search("current Prime Minister of India 2024")]

⏸️  HITL pause — approval panel appears:
    Step 1.  🌐 web_search
             { "query": "current Prime Minister of India 2024" }
    [✅ Approve & Run]   [❌ Reject]

User clicks Approve.

tools:   Title: Narendra Modi – Prime Minister of India
         Snippet: Narendra Modi has served as the Prime Minister...

Agent:   The current Prime Minister of India is **Narendra Modi**.
         He has held the position since May 2014 and was re-elected
         for a third term in June 2024.
```

---

### Trace 2 — Calculator (no approval needed)

```
User:    What is the compound interest on ₹50,000 at 8% for 3 years?

Agent thinks:  Pure math — use calculator directly.
               [No HITL pause — calculator is a safe local tool]

tools:   Result: 63122.32

Agent:   The compound interest on ₹50,000 at 8% per annum for 3 years is:
         • Final amount: ₹63,122.32
         • Interest earned: ₹13,122.32

         Formula used: A = P(1 + r/n)^(nt)
```

---

### Trace 3 — Multi-tool chain (stock + currency)

```
User:    What is Apple's stock price in Indian Rupees?

Agent thinks:  Need stock price first, then convert USD → INR.
               [Prepares two tool calls]

⏸️  HITL pause:
    Step 1.  📈 get_stock_price  { "symbol": "AAPL" }
    Step 2.  💱 get_currency_exchange  { "base": "USD", "target": "INR", "amount": 1 }
    [✅ Approve & Run]

tools:   AAPL price: 211.34 USD
         1 USD = 83.72 INR

Agent:   📈 Apple Inc. (AAPL) in Indian Rupees:
         • Current price (USD): $211.34
         • Exchange rate: 1 USD = ₹83.72
         • Current price (INR): ₹17,683.39
```

---

### Trace 4 — HITL rejected

```
User:    What's the weather in Delhi?

⏸️  HITL pause:
    Step 1.  🌤 get_weather  { "city": "Delhi" }
    [✅ Approve & Run]   [❌ Reject]

User clicks Reject.

Agent:   I was going to check the live weather for Delhi, but the
         tool call was cancelled. Based on general knowledge, Delhi
         experiences hot summers (40°C+), a monsoon season
         (July–September), and cool winters (5–15°C). For live
         conditions, please approve the weather tool or check a
         weather service directly.
```

---

### Trace 5 — RAG document search

```
User:    [uploads project_report.pdf]
         [clicks Process]
         ✅ Indexed 24 chunks.

User:    What were the key findings in my report?

Agent thinks:  User asking about uploaded document — use rag_search.
               [No HITL pause — rag_search is a safe local tool]

tools:   [Chunk 1] The analysis revealed three primary bottlenecks...
         [Chunk 2] Revenue grew 23% YoY however...

Agent:   Based on your uploaded report, the key findings were:
         • Three primary bottlenecks were identified in the supply chain
         • Revenue grew 23% year-over-year
         • Customer retention dropped 8% in Q3...
         [Source: project_report.pdf, chunks 1, 2, 4]
```

---

## 🔭 LangSmith Tracing

When `LANGSMITH_API_KEY` is set, every agent run is automatically traced. After each response you'll see a **🔭 View LangSmith trace** link in the chat. Clicking it opens the full trace showing:

- Every node executed and its duration
- All tool calls with inputs and outputs
- Token usage per LLM call
- The full message history at each step
- Whether the validate/fix cycle was triggered

Traces are grouped under the project name set in `LANGSMITH_PROJECT` (default: `react-agent`).

---

## 📁 Project Structure

```
RAGLANGCHAINCHATBOT.ipynb   ← Main notebook (5 cells)
app.py                      ← Written by Cell 3a — full agent + UI
.streamlit/config.toml      ← Written by Cell 3b — disables CORS for ngrok
chat_agent.db               ← SQLite: users, conversations, messages
checkpoints.db              ← LangGraph SqliteSaver checkpoint store
```

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `langgraph` | Graph execution engine, StateGraph, ToolNode, SqliteSaver |
| `langchain-openai` | ChatOpenAI wrapper for OpenRouter |
| `langchain-community` | Document loaders, FAISS, HuggingFace embeddings |
| `langsmith` | Tracing and observability |
| `streamlit` | Web UI |
| `duckduckgo_search` | Free web search (no API key) |
| `feedparser` | Google News RSS parsing |
| `faiss-cpu` | Local vector similarity search |
| `sentence-transformers` | Local embedding model |
| `pyngrok` | Expose Streamlit to the public internet from Colab |
