# Security Checks

Verify:

- API requests include a tenant header where required.
- Cross-tenant authorization attempts return 403.
- Missing analysis authorization returns 404.
- Risky changes require manual review or human approval language.
- MCP unknown tools raise explicit errors instead of returning ambiguous payloads.
