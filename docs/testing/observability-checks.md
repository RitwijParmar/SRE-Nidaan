# Observability Checks

Validate:

- `generation_metadata.source` identifies live, fallback, or grounded-fallback behavior.
- `generation_metadata.llm_reachable` reflects model availability.
- `grounding_evidence` is present when fallback analysis is used.
- Feedback persistence creates JSONL and SQLite records.
- Authorization responses expose status without leaking other tenant data.
