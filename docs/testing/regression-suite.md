# Regression Suite

Run focused backend and strategy tests:

```bash
python -m unittest tests.test_backend_runtime tests.test_product_strategy
```

Run all tests:

```bash
python -m unittest discover -s tests
```

Keep model calls mocked unless validating a dedicated live-inference environment.
