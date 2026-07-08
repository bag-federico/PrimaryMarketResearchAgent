# Contributing

Contributions are welcome. By submitting a pull request you agree to license your contribution under the [MIT License](LICENSE).

## Getting started

```bash
git clone https://github.com/your-org/PrimaryMarketResearchAgent
cd PrimaryMarketResearchAgent
cp .env.example .env   # fill in your values
pip install -r requirements.txt
cd frontend && npm install && cd ..
python3 -m pytest tests/ --timeout=120 -q
```

## Guidelines

- Run the test suite before opening a PR — all 327+ tests must pass.
- New features should include tests (unit or integration, following the existing layer pattern in `tests/`).
- Keep credential placeholders — never commit real API keys, tokens, or phone numbers. Use `.env` for local secrets; `.env.example` shows the required variables.
- Follow the existing code style (no comments unless the WHY is non-obvious).

## Reporting issues

Open a GitHub issue with a minimal reproduction: the command you ran, the error you saw, and your OS + Python version.
