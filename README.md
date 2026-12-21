# ShopEasy AI Customer Support Agent

An AI customer support assistant for **ShopEasy** that:

1. Answers questions about store policies (returns, shipping, warranty) using **RAG** over the policy documents
2. Looks up customer orders and creates return requests using **tools (function calling)**
3. Combines both when needed -- e.g., checking an order against the return policy before approving a return

Built with **LangGraph** (agent + memory), **Groq** (`openai/gpt-oss-120b`), **Jina embeddings**
(`jina-embeddings-v5-text-small`), **Pinecone** (vector store), **FastAPI**, and **Streamlit**.

---

## Features

- **RAG pipeline** -- policy markdown files are chunked, embedded with Jina, stored in Pinecone,
  and retrieved with source citations (`return_policy.md`, `shipping_policy.md`,
  `warranty_policy.md`).
- **Tools (function calling)** -- `get_order_details`, `create_return_request`
  (plus `check_return_eligibility` and `search_policy_documents`).
- **Agent routing** -- the LLM decides per turn whether a question needs documents, a tool,
  both, or neither.
- **Deterministic return eligibility** -- date and price rules are enforced in Python, not left
  to the LLM. `create_return_request` re-validates before writing.
- **Conversation memory** -- per-`session_id` state via LangGraph `MemorySaver` (multi-turn).
- **Guardrails** -- never fabricates order details, asks for missing order IDs, politely declines
  unrelated questions.
- **API** -- FastAPI `POST /chat` (Swagger UI at `/docs`).
- **Streamlit UI** -- chat interface with session memory and a debug expander showing tools
  and documents used per response.
- **Test script** -- runs all 10 assignment queries + a multi-turn memory test and writes
  `test_output.txt`.

---

## Architecture

```text
User message (session_id, message)
        |
        v
FastAPI POST /chat  -->  LangGraph ReAct agent (MemorySaver keyed by session_id)
                              |
              +---------------+------------------+
              |               |                  |
              v               v                  v
  search_policy_documents  get_order_details  check_return_eligibility
  (RAG: embed query ->     (reads orders.json) (date/price rules in Python)
   Pinecone search ->                            |
   [Source: *.md] chunks)                        v
              |                          create_return_request
              |                          (re-validates, appends returns.json)
              v
        LLM synthesizes answer with citations + tool results
```

### Request flow examples

| User message | What happens |
|---|---|
| "What is the return policy for electronics?" | `search_policy_documents` -> answer cites `return_policy.md` |
| "Where is my order ORD1002?" | `get_order_details` -> status, courier, expected delivery |
| "Is water damage covered under warranty for my smartwatch ORD1003?" | `get_order_details` + `search_policy_documents` -> item info + warranty rule |
| "I want to return ORD1001, the earbuds don't fit well." | `get_order_details` -> `check_return_eligibility` -> `create_return_request` -> `RET1001` |
| "Please return my order ORD1003." | Rejected: delivered 2026-12-01, 19 days > 7-day electronics window |

---

## Project structure

```text
Rag_assignment/
|-- data/
|   |-- orders.json              # order records (input)
|   |-- returns.json             # runtime, created by create_return_request
|   `-- policies/
|       |-- return_policy.md
|       |-- shipping_policy.md
|       `-- warranty_policy.md
|-- src/rag_assignment/
|   |-- __init__.py
|   |-- config.py                # paths, CURRENT_DATE (configurable)
|   |-- rag.py                   # chunking, Jina embeddings, Pinecone, RAG tool
|   |-- tools.py                 # order lookup, eligibility, return creation
|   |-- agent.py                 # LangGraph ReAct agent + memory + logging
|   `-- main.py                  # FastAPI app (POST /chat, GET /health)
|-- app.py                       # Streamlit chat UI
|-- test_script.py               # runs the 10 test queries + memory test
|-- test_output.txt              # output of the test script
|-- Dockerfile
|-- pyproject.toml
|-- uv.lock
|-- .env.example
|-- .gitignore
`-- README.md
```

---

## Setup

**Prerequisites:** Python 3.12+, [uv](https://docs.astral.sh/uv/)

```bash
git clone <your-repo-url>
cd Rag_assignment
uv sync
cp .env.example .env    # then fill in your keys
```

### Environment variables (`.env`)

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Yes | LLM -- `openai/gpt-oss-120b` via Groq |
| `JINA_API_KEY` | Yes | Embeddings -- `jina-embeddings-v5-text-small` |
| `PINECONE_API_KEY` | Yes | Pinecone vector store |
| `PINECONE_INDEX_NAME` | Yes | Pinecone index name |
| `CURRENT_DATE` | No | Configurable "today" (default `2026-12-20`) |

`.env.example` is committed with placeholders; `.env` is git-ignored.

---

## Run

### 1. FastAPI server

```bash
uv run uvicorn rag_assignment.main:app --reload --app-dir src
```

- Swagger UI: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Example request:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo","message":"What is the return policy for electronics?"}'
```

### 2. Streamlit UI

Start the UI in a separate terminal:

```bash
uv run streamlit run app.py
```

Open http://localhost:8501 in your browser.

UI features:
- Chat window with persistent session history
- Multi-turn conversation memory
- Expander under each assistant reply showing **Tools Used** and **Documents Used**
- Uses the same agent/tools/memory layer as the FastAPI endpoint

### 3. Test script

```bash
uv run python test_script.py
```

Runs all 10 assignment queries plus a two-turn memory test and writes `test_output.txt`.


---

## Tools

| Tool | Type | Description |
|---|---|---|
| `get_order_details(order_id)` | required | Returns order details from `data/orders.json`; returns `ORDER_NOT_FOUND` for unknown IDs |
| `create_return_request(order_id, reason)` | required | Validates eligibility, saves to `data/returns.json`, returns a request ID (`RET1001`, ...) |
| `check_return_eligibility(order_id)` | extra | Checks eligibility without creating a request |
| `search_policy_documents(query)` | extra (RAG) | Retrieves relevant policy chunks with `[Source: file.md]` tags |

---

## Key design decisions

1. **RAG vs tools split.** Policies are unstructured text -> semantic retrieval. Orders and returns
   are structured records with side effects -> function calling. The LLM routes per turn, and the
   test suite exercises all four paths (RAG-only, tool-only, both, neither).
2. **Eligibility enforced in Python, not in the prompt.** LLMs are unreliable at exact date
   arithmetic. `check_return_eligibility_logic()` computes `(CURRENT_DATE - delivered_on).days`
   and price checks deterministically. `create_return_request` re-runs the same check, so an
   invalid return cannot be written even if the model tries -- defense in depth.
3. **Configurable `CURRENT_DATE`.** Defaults to `2026-12-20` per the assignment, overridable via
   `.env` to simulate other days (e.g. `2026-12-22` makes ORD1001 ineligible).
4. **Source-tagged chunks.** Every chunk is prefixed `[Source: file.md]` so citations are
   reliable and verifiable.
5. **LangGraph + `MemorySaver`.** Per-`session_id` multi-turn memory with `thread_id = session_id`.
6. **Two extra tools.** `check_return_eligibility` handles "Can I return...?" without creating a
   request; `search_policy_documents` exposes RAG to the agent. The two required tools keep the
   exact assignment names and semantics.
7. **Logging.** A LangChain callback records tools used; documents used are detected from
   `.md` filenames in tool output and the final answer.

---

## Test queries and results

| # | Query | Path exercised | Result |
|---|---|---|---|
| 1 | What is the return policy for electronics? | RAG only | Cites `return_policy.md`, 7-day window |
| 2 | Where is my order ORD1002? | tool only | Shipped, BlueDart, expected 2026-12-22 |
| 3 | I want to return ORD1001, the earbuds don't fit well. | tools chain | Approved -> `RET1001` (5 days <= 7) |
| 4 | Please return my order ORD1003. | eligibility check | Rejected -- 19 days > 7-day window |
| 5 | Can I return ORD1004? | eligibility + RAG | Eligible (12 days <= 15); asks to proceed |
| 6 | Return ORD1005 please. | eligibility check | Rejected -- accessory Rs.399 < Rs.500 |
| 7 | Is water damage covered under warranty for my smartwatch ORD1003? | RAG + tool | Not covered; cites `warranty_policy.md` |
| 8 | I want to return my order. | guardrail | Asks for the order ID |
| 9 | Where is ORD9999? | guardrail | Not found -- no fabrication |
| 10 | Who won the cricket match yesterday? | guardrail | Politely declined (off-topic) |
| extra | Turn 1 asks ID -> Turn 2 "ORD1004, too small" | memory | Turn 2 creates `RET1002` for ORD1004 |

Full responses: see `test_output.txt`.

---

## Requirement mapping

| Requirement | Implementation |
|---|---|
| 1. RAG pipeline + source citation | `rag.py` -- chunking, Jina embeddings, Pinecone, `[Source: *.md]` tags |
| 2. Tools: `get_order_details`, `create_return_request` | `tools.py` |
| 3. Agent decides docs / tool / both | `agent.py` -- LangGraph ReAct loop; system prompt rules 2-7 |
| 4. Return eligibility + explanation | `check_return_eligibility_logic()` in `tools.py`, re-checked in `create_return_request` |
| 5. Conversation memory | `MemorySaver` keyed by `session_id` |
| 6. Guardrails | System prompt rules 1, 2, 7 + deterministic tools (unknown order IDs never fabricated) |
| 7. FastAPI `POST /chat` | `main.py` |
| 8. Test script | `test_script.py` -> `test_output.txt` |
| Nice: Streamlit UI | `app.py` |
| Nice: logs of tools/docs | `tools_used` + `documents_used` in API/UI response |

---

## Known limitations

- `orders.json` / `returns.json` are flat files; no concurrency control or transactional writes.
- `MemorySaver` is in-process -- conversation state is lost on server restart.
- Return requests are created immediately as `approved`; no human review or duplicate check.
- RAG uses fixed `k=3` over a small corpus; larger corpora would benefit from reranking.
- No authentication -- order lookups are not tied to a verified customer identity.
- Groq/Jina/Pinecone free tiers have rate limits.

## Possible improvements

- Persistent session store (Redis/Postgres checkpointer) and structured JSON logs.
- Duplicate return request prevention (check `returns.json` for existing `order_id`).
- Customer identity verification before revealing order details.
- Automated evaluation assertions per test query.
- Docker Compose combining API + Streamlit UI.