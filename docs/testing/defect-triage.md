# Defect Triage

## Severity

- S0: unsafe intervention authorization, tenant leakage, or hallucinated action accepted as grounded.
- S1: broken fallback analysis, telemetry parsing failure, invalid DAG accepted, or feedback persistence loss.
- S2: weak evidence ranking, prompt wording drift, or non-critical MCP schema mismatch.

## Required Evidence

Capture incident summary, telemetry snapshot, grounding evidence IDs, selected candidate index, verifier score, fallback source, tenant ID, and analysis ID.
