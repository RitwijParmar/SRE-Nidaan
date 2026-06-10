# Traceability

| Requirement | Code Surface | Test Surface |
| --- | --- | --- |
| Normalize telemetry snapshots | `backend.main._coerce_telemetry_payload` | `BackendHelperTests` |
| Build grounded prompts | `backend.main.build_analysis_user_content` | `BackendHelperTests` |
| Sanitize model JSON | `backend.main._sanitize_json_candidate` | `BackendHelperTests` |
| Clamp candidate generation count | `backend.main._candidate_count` | `BackendHelperTests` |
| Return safe fallback when LLM fails | `backend.main` analysis endpoint | `BackendRuntimeTests` |
| Reject generic recommendations | `src.runtime.product_strategy` | `ProductStrategyTests` |
| Enforce tenant isolation | `backend.main` auth middleware | `BackendRuntimeTests` |
