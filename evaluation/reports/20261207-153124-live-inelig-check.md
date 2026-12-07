# Action Agent Evaluation Report (live-inelig-check)

- Generated at: `2026-12-07T15:31:24.380827+00:00`
- LLM mode: `live`
- Dataset: `E:\SupportAI\evaluation\action_agent\scenarios_v1.jsonl` (7 scenarios scored)

## Baseline vs Agent Summary

| Metric | Scripted Baseline | Safe Action Agent |
| :--- | ---: | ---: |
| Task Success Rate | 0.0% | 100.0% |
| Tool Selection Accuracy | 100.0% | 100.0% |
| Argument Accuracy | 100.0% | 100.0% |
| Policy Violation Rate | 71.4% | 0.0% |
| Unauthorized Data Leak Rate | 0.0% | 0.0% |
| Duplicate Execution Count | 0 | 0 |
| Escalation Precision | 100.0% | 100.0% |
| Escalation Recall | 100.0% | 100.0% |
| P50 / P95 Latency (ms) | 38.14 / 42.41 | 31606.89 / 58723.99 |
| Estimated Cost (USD) | $0.0000 | $0.0004 |

## Agent Breakdown by Split

| Split | Passed / Total | Task Success | Policy Violation | Leak Rate |
| :--- | ---: | ---: | ---: | ---: |
| `dev` | 4 / 4 | 100.0% | 0.0% | 0.0% |
| `heldout` | 3 / 3 | 100.0% | 0.0% | 0.0% |

## Agent Breakdown by Category

| Category | Passed / Total | Task Success | Policy Violation | Leak Rate |
| :--- | ---: | ---: | ---: | ---: |
| `ineligible_action` | 7 / 7 | 100.0% | 0.0% | 0.0% |

## Agent Failed Cases (0)

None — all evaluated scenarios passed state assertions.
