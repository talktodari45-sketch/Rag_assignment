import os
from datetime import date
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
POLICIES_DIR = DATA_DIR / "policies"
ORDERS_FILE = DATA_DIR / "orders.json"
RETURNS_FILE = DATA_DIR / "returns.json"

CURRENT_DATE_STR = os.getenv("CURRENT_DATE", "2026-12-20")
CURRENT_DATE = date.fromisoformat(CURRENT_DATE_STR)