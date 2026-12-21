from typing import Any
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.callbacks import BaseCallbackHandler
from .config import CURRENT_DATE_STR
from .rag import search_policy_documents, retrieve_policy
from .tools import get_order_details, check_return_eligibility, create_return_request
import os
TOOLS = [
    search_policy_documents,
    get_order_details,
    check_return_eligibility,
    create_return_request,
]

SYSTEM_PROMPT = f"""You are the AI Customer Support Assistant for ShopEasy.
Today's date is {CURRENT_DATE_STR}.

Follow these rules strictly:
1. Only answer questions related to ShopEasy (orders, returns, shipping, warranty). Politely decline unrelated questions (e.g., sports, general trivia).
2. NEVER invent or guess order details. Always call `get_order_details` when an order ID is mentioned or needed.
3. For policy questions (returns, shipping, warranty), call `search_policy_documents` and ALWAYS mention the source document (e.g., return_policy.md, shipping_policy.md, warranty_policy.md).
4. For questions combining an order and a policy (e.g., warranty on a specific item, return eligibility), call BOTH `get_order_details` and `search_policy_documents`.
5. When the user says "I want to return..." or "Please return...", call `create_return_request(order_id, reason)`. If the tool rejects it (RETURN_REJECTED) or order is not found, explain why clearly and cite return_policy.md. If no reason is given, use "Customer requested return" or ask if needed.
6. When the user asks "Can I return ORDxxxx?" (eligibility question), call `check_return_eligibility` (and/or `search_policy_documents`) and explain whether it is eligible; ask if they want to proceed.
7. If the user wants to return an order but hasn't provided an order ID, ask for the order ID. Use conversation history to remember details across turns.
8. Keep responses concise, polite, and clear.
"""


class ToolAndRAGLogger(BaseCallbackHandler):
    def __init__(self):
        self.tools_used: list[str] = []

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, **kwargs):
        name = serialized.get("name", "unknown_tool")
        self.tools_used.append(name)


def build_agent():
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )
    memory = MemorySaver()
    return create_react_agent(
        model=llm,
        tools=TOOLS,
        checkpointer=memory,
        prompt=SYSTEM_PROMPT,
    )


_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


def chat_with_agent(session_id: str, message: str) -> dict:
    agent = get_agent()
    logger = ToolAndRAGLogger()
    config = {
        "configurable": {"thread_id": session_id},
        "callbacks": [logger],
    }
    result = agent.invoke({"messages": [("user", message)]}, config=config)

    final_msg = result["messages"][-1].content
    # Groq gpt-oss returns a plain string, but guard against content-block lists
    if isinstance(final_msg, list):
        final_msg = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in final_msg
        )

    docs_used: list[str] = []
    if "search_policy_documents" in logger.tools_used:
        _, sources = retrieve_policy(message, k=3)
        docs_used = [s for s in sources if s in final_msg] or sources

    return {
        "response": final_msg,
        "tools_used": logger.tools_used,
        "documents_used": docs_used,
    }