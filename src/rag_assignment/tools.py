import json
from datetime import date
from typing import Optional
from langchain_core.tools import tool
from .config import ORDERS_FILE, RETURNS_FILE, CURRENT_DATE

def _load_orders() -> list[dict]:
    if not ORDERS_FILE.exists():
        return []
    return json.loads(ORDERS_FILE.read_text(encoding="utf-8"))

def _find_order(order_id: str) -> Optional[dict]:
    order_id = order_id.strip().upper()
    for o in _load_orders():
        if o["order_id"].upper() == order_id:
            return o
    return None

def check_return_eligibility_logic(order: dict) -> tuple[bool, str]:
    status = order.get("status", "").lower()
    if status == "cancelled":
        return False, "Cancelled orders cannot be returned (Source: return_policy.md)."
    if status != "delivered":
        return False, (
            f"Order {order['order_id']} is currently '{status}' and not delivered yet. "
            "Only delivered items can be returned (Source: return_policy.md)."
        )

    delivered_str = order.get("delivered_on")
    if not delivered_str:
        return False, "Delivery date is unavailable; cannot verify return window."

    delivered_on = date.fromisoformat(delivered_str)
    days_since = (CURRENT_DATE - delivered_on).days
    category = order.get("category", "").lower()
    price = order.get("price", 0)

    if category == "electronics":
        if days_since <= 7:
            return True, f"Eligible: Electronics delivered {days_since} day(s) ago (within 7-day window)."
        return False, (
            f"Not eligible: Electronics can only be returned within 7 days of delivery. "
            f"Order {order['order_id']} was delivered on {delivered_str} ({days_since} days ago as of {CURRENT_DATE}). "
            "Items must also be unused and in original packaging (Source: return_policy.md)."
        )

    if category in ("clothing", "footwear"):
        if days_since <= 15:
            return True, f"Eligible: {category.title()} delivered {days_since} day(s) ago (within 15-day window with tags attached)."
        return False, (
            f"Not eligible: Clothing and footwear can only be returned within 15 days of delivery. "
            f"Order {order['order_id']} was delivered on {delivered_str} ({days_since} days ago as of {CURRENT_DATE}) "
            "(Source: return_policy.md)."
        )

    if category == "accessories":
        if price < 500:
            return False, (
                f"Not eligible: Accessories priced below ₹500 are non-returnable. "
                f"{order['item']} costs ₹{price} (Source: return_policy.md)."
            )
        if days_since <= 7:
            return True, f"Eligible: Accessory delivered {days_since} day(s) ago."
        return False, f"Not eligible: Return window exceeded for accessory (Source: return_policy.md)."

    return False, f"Category '{category}' is not eligible for return (Source: return_policy.md)."

@tool
def get_order_details(order_id: str) -> str:
    """Look up ShopEasy order details by order ID (e.g., ORD1001). Never guess order details."""
    order = _find_order(order_id)
    if not order:
        return f"ORDER_NOT_FOUND: No order exists with ID '{order_id}'."
    return json.dumps(order, ensure_ascii=False)

@tool
def check_return_eligibility(order_id: str) -> str:
    """Check whether an order is eligible for return under the ShopEasy return policy without creating a request."""
    order = _find_order(order_id)
    if not order:
        return f"ORDER_NOT_FOUND: No order exists with ID '{order_id}'."
    eligible, reason = check_return_eligibility_logic(order)
    return json.dumps({
        "order_id": order["order_id"],
        "item": order["item"],
        "eligible": eligible,
        "reason": reason
    }, ensure_ascii=False)

@tool
def create_return_request(order_id: str, reason: str) -> str:
    """Create a return request for an eligible order. Saves to returns.json and returns a request ID."""
    order = _find_order(order_id)
    if not order:
        return f"ORDER_NOT_FOUND: No order exists with ID '{order_id}'. Cannot create return request."

    eligible, explanation = check_return_eligibility_logic(order)
    if not eligible:
        return f"RETURN_REJECTED: {explanation}"

    existing = []
    if RETURNS_FILE.exists():
        existing = json.loads(RETURNS_FILE.read_text(encoding="utf-8"))

    request_id = f"RET{1000 + len(existing) + 1}"
    entry = {
        "request_id": request_id,
        "order_id": order["order_id"],
        "customer": order["customer"],
        "item": order["item"],
        "reason": reason,
        "created_on": str(CURRENT_DATE),
        "status": "approved"
    }
    existing.append(entry)
    RETURNS_FILE.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

    return json.dumps({
        "status": "success",
        "request_id": request_id,
        "order_id": order["order_id"],
        "message": f"Return request {request_id} created for {order['item']} ({order['order_id']}). Refund will be credited within 5-7 business days after pickup (Source: return_policy.md)."
    }, ensure_ascii=False)