# Agent Rules

- Never edit `generate_data.py` or `mock_llm.py`.
- Seed 42 everywhere. Relative paths. Docstring on every function.
- Allowed libraries only: stdlib, `pandas`, `numpy`, `scikit-learn`, `joblib`, `pydantic` v2, `langchain-core`, `chromadb`, `sentence-transformers`, `requests` (live mode only).
- Each script ends by printing a `CHECK` table: my value vs reference, `PASS`/`FAIL`.
- Each script writes `outputs/readme_<part>.md` with its result tables.
- If a number mismatches, STOP and explain the cause before changing code. Never hard-code reference numbers into logic.
- Never touch the test set before the final evaluation step.
- No URLs anywhere in `README.md`.
- All work goes on the single branch `main`. Never force-push.
