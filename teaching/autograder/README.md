Title: Autograder — Pytest-based Checks

- Provide fixtures and tests analogous to repository tests:
  - Quantifiers: [tests/test_quantifiers.py](tests/test_quantifiers.py:1)
  - Perception adapters: [tests/test_perception_adapters.py](tests/test_perception_adapters.py:1)

Usage
```bash
pytest -q
```

Notes
- Students implement functions in separate modules; autograder imports and evaluates.
