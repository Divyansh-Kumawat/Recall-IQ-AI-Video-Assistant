"""Central configuration.

Importing this module loads `.env` exactly once. Every other module reads
settings through the helpers below *at call time*, so it no longer matters
in which order modules are imported.
"""
import os

from dotenv import load_dotenv

load_dotenv()


def get_setting(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def require_setting(name: str) -> str:
    value = get_setting(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Add it to your .env file (see .env.example).")
    return value
