# Debugging Playbook

1. Reproduce with static telemetry and a short incident summary.
2. Inspect prompt content from `build_analysis_user_content`.
3. Sanitize the raw model output before debugging Pydantic validation.
4. Check verifier score and rejection reasons.
5. Confirm fallback source in `generation_metadata`.
6. For authorization bugs, inspect `analysis_id`, cached tenant, requested tenant, and persisted store state.
