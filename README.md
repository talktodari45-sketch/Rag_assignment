# ShopEasy AI Customer Support Agent

AI customer support assistant for ShopEasy that answers policy questions using **RAG**, looks up orders and creates return requests using **tools (function calling)**, and combines both when needed.

**Stack:** LangGraph (agent + memory), Groq (`openai/gpt-oss-120b`), Jina embeddings, Pinecone, FastAPI, Streamlit (optional UI).

---

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <your-repo-url>
cd Rag_assignment
uv sync
cp .env.example .env    # fill in your keys
```

`.env` variables:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | LLM (Groq) |
| `JINA_API_KEY` | Embeddings (Jina) |
| `PINECONE_API_KEY` | Pinecone vector store |
| `PINECONE_INDEX_NAME` | Pinecone index name |
| `CURRENT_DATE` | Configurable "today" (default `2026-12-20`) |

---

## Run

**API**

```bash
uv run uvicorn rag_assignment.main:app --reload --app-dir src
```

Swagger UI: http://127.0.0.1:8000/docs

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo","message":"What is the return policy for electronics?"}'
```

**Streamlit UI (optional)**

```bash
uv run streamlit run app.py
```

**Test script**

```bash
uv run python test_script.py
```

Writes `test_output.txt` with responses for all 10 test queries plus a multi-turn memory test.

## Screenshots

### FastAPI `POST /chat` (Swagger UI)
![API Chat](screenshots/api_swagger_chat.png)

### Streamlit UI
![Streamlit UI](screenshots/streamlit_ui.png)

---

## Architecture

```text
User message (session_id, message)
        |
        v
FastAPI POST /chat --> LangGraph ReAct agent (MemorySaver per session_id)
                             |
             +---------------+------------------+
             v               v                  v
  search_policy_documents  get_order_details  check_return_eligibility
  (RAG: Jina embed ->      (orders.json)      (date/price rules in Python)
   Pinecone search ->                             |
   [Source: *.md] chunks)                         v
             |                            create_return_request
             |                            (re-validates, returns.json)
             v
       LLM answer with citations + tool results
```

The agent decides per turn whether to use documents (RAG), tools, both, or neither.

---

## Tools

| Tool | Description |
|---|---|
| `get_order_details(order_id)` | Reads order from `data/orders.json` |
| `create_return_request(order_id, reason)` | Validates eligibility, writes to `data/returns.json`, returns `RET1001`... |
| `check_return_eligibility(order_id)` | Eligibility check without creating a request |
| `search_policy_documents(query)` | RAG search over policy `.md` files |

---

## Key design decisions

- **RAG for policies, tools for orders** — policy text goes through vector search; order/return data goes through function calling. The LLM routes per turn.
- **Eligibility enforced in Python** — date and price rules run deterministically in `tools.py`; `create_return_request` re-validates so invalid returns cannot be written even if the model tries.
- **Configurable `CURRENT_DATE`** — default `2026-12-20`, overridable via `.env`.
- **Source-tagged chunks** — every chunk prefixed `[Source: file.md]` for reliable citations.
- **Memory** — LangGraph `MemorySaver` keyed by `session_id` for multi-turn conversations.
- **Guardrails** — no fabricated orders, asks for missing order ID, declines off-topic questions.

---

## Test results

All 10 queries + multi-turn memory test pass. See `test_output.txt`.

| # | Query | Result |
|---|---|---|
| 1 | Return policy for electronics | Cites `return_policy.md`, 7-day window |
| 2 | Where is ORD1002 | Shipped, BlueDart, expected 2026-12-22 |
| 3 | Return ORD1001 | Approved -> `RET1001` |
| 4 | Return ORD1003 | Rejected (19 days > 7) |
| 5 | Can I return ORD1004 | Eligible (12 days <= 15) |
| 6 | Return ORD1005 | Rejected (Rs.399 < Rs.500) |
| 7 | Water damage + ORD1003 | Not covered, cites `warranty_policy.md` |
| 8 | "I want to return my order" | Asks for order ID |
| 9 | Where is ORD9999 | Not found, no fabrication |
| 10 | Cricket match | Politely declined |

---

## Known limitations

- `orders.json` / `returns.json` are flat files (no transactional writes).
- `MemorySaver` is in-process; state resets on restart.
- No customer authentication on order lookups.
- No duplicate return request check.

## Possible improvements

- Persistent session store and duplicate return prevention.
- Customer identity verification.
- Automated evaluation assertions per test query.