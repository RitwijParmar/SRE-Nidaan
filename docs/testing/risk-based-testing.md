# Risk-Based Testing

Highest risk areas:

- LLM output sanitation because malformed DAG edges can break UI and verification.
- Grounded fallback because it protects users when live inference fails.
- Tenant isolation because analysis history and intervention approvals are sensitive.
- Generic recommendation rejection because unsafe auto-scaling advice is explicitly disallowed.

Lower risk areas:

- Static product copy.
- Non-critical ordering of returned MCP tool descriptors.
