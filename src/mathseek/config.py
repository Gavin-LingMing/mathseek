"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE lines from `.env` without overriding existing env vars."""
    candidates = [env_path] if env_path is not None else [Path.cwd() / ".env"]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            # Strip inline comments only when value is unquoted.
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                val = val[1:-1]
            elif " #" in val:
                val = val.split(" #", 1)[0].strip()
            os.environ.setdefault(key, val)
        break


@dataclass(frozen=True)
class Settings:
    db_path: Path
    embed_provider: str
    embed_base_url: str
    embed_api_key: str
    embed_model: str
    st_model: str
    se_api_key: str
    web_search_provider: str
    web_search_api_key: str
    web_search_url: str
    web_search_cx: str

    @classmethod
    def from_env(cls, db_path: str | Path | None = None) -> "Settings":
        _load_dotenv()
        resolved_db = Path(db_path or os.getenv("MATHSEEK_DB_PATH", "mathseek.db"))
        return cls(
            db_path=resolved_db,
            embed_provider=os.getenv("MATHSEEK_EMBED_PROVIDER", "none").strip().lower(),
            embed_base_url=os.getenv("MATHSEEK_EMBED_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            embed_api_key=os.getenv("MATHSEEK_EMBED_API_KEY", "").strip(),
            embed_model=os.getenv("MATHSEEK_EMBED_MODEL", "text-embedding-3-small").strip(),
            st_model=os.getenv("MATHSEEK_ST_MODEL", "BAAI/bge-m3").strip(),
            se_api_key=os.getenv("MATHSEEK_SE_API_KEY", "").strip(),
            web_search_provider=os.getenv("MATHSEEK_WEB_SEARCH_PROVIDER", "none").strip().lower(),
            web_search_api_key=os.getenv("MATHSEEK_WEB_SEARCH_API_KEY", "").strip(),
            web_search_url=os.getenv("MATHSEEK_WEB_SEARCH_URL", "").strip().rstrip("/"),
            web_search_cx=os.getenv("MATHSEEK_WEB_SEARCH_CX", "").strip(),
        )
