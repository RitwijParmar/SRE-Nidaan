# CI Strategy

Recommended jobs:

- `unit-backend`: run `python -m unittest tests.test_backend_runtime tests.test_product_strategy`.
- `full-tests`: run `python -m unittest discover -s tests`.
- `dependency-light`: confirm tests skip gracefully when optional FastAPI runtime dependencies are absent.

Use mocked LLM calls and static telemetry in CI to keep results deterministic.
