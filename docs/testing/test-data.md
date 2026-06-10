# Test Data

Default telemetry:

- `frontend`: 503 gateway timeout and elevated error rate.
- `auth_service`: 96 percent CPU, high latency, five replicas.
- `database`: near-saturated connections and ClientRead waits.

Boundary data:

- Telemetry payload with invalid service keys should filter invalid entries.
- Empty valid telemetry map should raise validation.
- Candidate count below one should clamp to one.
- Candidate count above eight should clamp to eight.
