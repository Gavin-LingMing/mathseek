# Contributing to MathSeek

Contributions are welcome! Whether it's expanding LaTeX parser coverage, adding compliant data importers (e.g., arXiv, AoPS, ProofWiki), improving structural ranking, or enhancing the UI, feel free to open an issue or pull request.

## Guidelines

1. **Fork & branch**: Create a feature branch from `main`.
2. **Keep core dependencies light**: The core engine (`math/` and `index/store.py`) should remain pure Python + SQLite without requiring heavy services.
3. **Compliant data ingestion only**: Do not submit scrapers that bypass login walls, CAPTCHAs, rate limits, or anti-bot protections. Use official APIs, public dumps, or user-exported local files.
4. **Add tests**: Run `pytest -v` before opening a PR.
