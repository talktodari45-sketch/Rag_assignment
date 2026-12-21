# ShopEasy AI Customer Support Agent

An AI customer support assistant for **ShopEasy** that:

1. Answers questions about store policies (returns, shipping, warranty) using **RAG** over the policy documents
2. Looks up customer orders and creates return requests using **tools (function calling)**
3. Combines both when needed — e.g., checking an order against the return policy before approving a return

Built with **LangGraph** (agent + memory), **Groq** (`openai/gpt-oss-120b`), **Jina embeddings**
(`jina-embeddings-v3`), a vector store (Pinecone / FAISS), and **FastAPI**.

---

## Features

- **RAG pipeline** — policy markdown files are chunked, embedded with Jina, stored in a vector
  store, and retrieved with source citations (`return_policy.md`, `shipping_policy.md`,
  `warranty_policy.md`).
- **Tools (function calling)** — `get_order_details`, `create_return_request`
  (plus `check_return_eligibility` and `search_policy_documents`).
- **Agent routing** — the LLM decides per turn whether a question needs documents, a tool,
  both, or neither.
- **Deterministic return eligibility** — date and price rules are enforced in Python, not left
  to the LLM. `create_return_request` re-validates before writing.
- **Conversation memory** — per-`session_id` state via LangGraph `MemorySaver` (multi-turn).
- **Guardrails** — never fabricates order details, asks for missing order IDs, politely declines
  unrelated questions.
- **API** — FastAPI `POST /chat`.
- **Test script** — runs all 10 assignment queries + a multi-turn memory test and logs which
  tools and documents were used per response (`test_output.txt`).
- — Streamlit UI

---

## Architecture


User message (session_id, message)
│
▼
FastAPI POST /chat ──► LangGraph ReAct agent (MemorySaver keyed by session_id)
│
┌───────────────┼──────────────────┐
▼ ▼ ▼
search_policy_documents get_order_details check_return_eligibility
(RAG: embed query → (reads orders.json) (date/price rules in Python)
vector search → │
[Source: *.md] chunks) ▼
│ create_return_request
│ (re-validates, appends returns.json)
▼
LLM synthesizes answer with citations + tool results



### Request flow examples

| User message | What happens |
|---|---|
| "What is the return policy for electronics?" | `search_policy_documents` → answer cites `return_policy.md` |
| "Where is my order ORD1002?" | `get_order_details` → status, courier, expected delivery |
| "Is water damage covered under warranty for my smartwatch ORD1003?" | `get_order_details` + `search_policy_documents` → combines item info + warranty rule |
| "I want to return ORD1001, the earbuds don't fit well." | `get_order_details` → `check_return_eligibility` → `create_return_request` → `RET1001` |
| "Please return my order ORD1003." | Rejected: delivered 2026-12-01, 19 days > 7-day electronics window |

---

## Project structure
Rag_assignment/
├── data/
│ ├── orders.json # order records (input)
│ ├── returns.json # created at runtime by create_return_request
│ └── policies/
│ ├── return_policy.md
│ ├── shipping_policy.md
│ └── warranty_policy.md
├── src/rag_assignment/
│ ├── init.py
│ ├── config.py # paths, CURRENT_DATE (configurable)
│ ├── rag.py # chunking, Jina embeddings, vector store, RAG tool
│ ├── tools.py # order lookup, eligibility, return creation
│ ├── agent.py # LangGraph ReAct agent + memory + tool logging
│ └── main.py # FastAPI app (POST /chat, GET /health)
├── app.py 
├── test_script.py # runs the 10 test queries + memory test
├── test_output.txt # output of the test script (submitted)
├── Dockerfile
├── pyproject.toml / uv.lock
├── .env.example
└── README.md



---

## Setup

**Prerequisites:** Python 3.12+, [uv](https://docs.astral.sh/uv/)

```bash
git clone <your-repo-url>
cd Rag_assignment
uv sync
cp .env.example .env    # then fill in your keys

