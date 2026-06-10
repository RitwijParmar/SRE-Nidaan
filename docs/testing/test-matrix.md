# Test Matrix

| Area | Test Type | Coverage Target | Priority |
| --- | --- | --- | --- |
| Telemetry MCP | Unit/API | valid snapshot, invalid payload filtering, unknown tools | P0 |
| Prompt builder | Unit | incident summary, telemetry, grounding, manual review constraints | P0 |
| Candidate sanitation | Unit | fenced JSON, DAG node IDs, `from`/`to` edge normalization | P0 |
| Analysis endpoint | FastAPI integration | grounded fallback, timeout fallback, invalid DAG fallback | P0 |
| Product strategy | Unit | evidence retrieval, generic rejection, safe fallback | P0 |
| Tenant controls | API integration | tenant header, cross-tenant rejection | P0 |
| Feedback store | API integration | JSONL and SQLite persistence | P1 |
| Intervention authorization | API integration | missing analysis and tenant mismatch | P1 |
