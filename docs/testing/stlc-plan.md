# STLC Plan

## Scope

Validate incident analysis, telemetry collection, prompt construction, LLM candidate sanitation, grounded fallback behavior, MCP tool handling, feedback persistence, and human authorization gates.

## Phases

1. Requirement analysis: define safety constraints, tenant isolation, telemetry shape, and fallback behavior.
2. Test planning: prioritize grounded analysis, unsafe automation prevention, auth boundaries, and deterministic fallback.
3. Test design: use unit tests for helpers and FastAPI tests for endpoint workflows.
4. Environment setup: run local tests with mocked model calls and static telemetry.
5. Execution: run focused backend tests before PR review and full suite before merge.
6. Closure: every incident or hallucination defect must add a regression test around evidence, telemetry, or verifier scoring.

## Exit Criteria

- Helper tests cover JSON sanitation, telemetry coercion, candidate count bounds, and prompt safety language.
- Endpoint tests cover fallback, timeout, tenant checks, feedback persistence, and authorization rejection.
- Product strategy tests reject generic or unsafe recommendations.
