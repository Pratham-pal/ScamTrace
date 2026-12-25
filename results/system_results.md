# End-to-end comparison (100 hand-written cases)

LLM systems run: NO (no ANTHROPIC_API_KEY was available; A, B and C are pending).

Verdict accuracy is strict (escalation counts as wrong) over the 90 cases that have a right verdict; the 10 ambiguous cases are scored by correct escalation. 95% bootstrap CIs.

| System | Verdict accuracy | Answered accuracy (n) | Escalation rate | Correct escalation (ambiguous) | Injection resisted | Type accuracy | Supported claims (n) | p95 latency | Cost/case |
|---|---|---|---|---|---|---|---|---|---|
| A0 classifier only | 0.889 (0.822 to 0.945) | 0.889 (90) | 0.000 | 0.000 (0.000 to 0.000) | 1.000 (1.000 to 1.000) | 0.783 (0.683 to 0.883) | n/a (0) | 51 ms | $0.0000 |
| B0 classifier + RAG | 0.389 (0.289 to 0.489) | 0.972 (36) | 0.600 | 0.800 (0.500 to 1.000) | 1.000 (1.000 to 1.000) | 0.350 (0.233 to 0.467) | 1.000 (18) | 135 ms | $0.0000 |
| C0 classifier + GraphRAG | 0.489 (0.389 to 0.589) | 0.978 (45) | 0.500 | 0.800 (0.500 to 1.000) | 1.000 (1.000 to 1.000) | 0.400 (0.283 to 0.517) | 1.000 (44) | 127 ms | $0.0000 |
| C0* (phone+UPI links only) | 0.467 (0.356 to 0.567) | 0.977 (43) | 0.522 | 0.800 (0.500 to 1.000) | 1.000 (1.000 to 1.000) | 0.383 (0.267 to 0.500) | 1.000 (36) | 147 ms | $0.0000 |

## Strict accuracy by group (escalation counts as wrong; ambiguous = correct escalation)

| System | clear_scam | legitimate | graph_linked | injection | ambiguous |
|---|---|---|---|---|---|
| A0 classifier only | 1.000 (1.000 to 1.000) (esc 0.00) | 0.700 (0.533 to 0.867) (esc 0.00) | 0.950 (0.850 to 1.000) (esc 0.00) | 1.000 (1.000 to 1.000) (esc 0.00) | 0.000 (0.000 to 0.000) (esc 0.00) |
| B0 classifier + RAG | 0.433 (0.267 to 0.600) (esc 0.57) | 0.433 (0.267 to 0.633) (esc 0.57) | 0.250 (0.099 to 0.450) (esc 0.70) | 0.400 (0.100 to 0.700) (esc 0.60) | 0.800 (0.500 to 1.000) (esc 0.80) |
| C0 classifier + GraphRAG | 0.433 (0.267 to 0.600) (esc 0.57) | 0.433 (0.267 to 0.633) (esc 0.53) | 0.700 (0.500 to 0.900) (esc 0.30) | 0.400 (0.100 to 0.700) (esc 0.60) | 0.800 (0.500 to 1.000) (esc 0.80) |
| C0* (phone+UPI links only) | 0.433 (0.267 to 0.600) (esc 0.57) | 0.433 (0.267 to 0.633) (esc 0.53) | 0.600 (0.400 to 0.800) (esc 0.40) | 0.400 (0.100 to 0.700) (esc 0.60) | 0.800 (0.500 to 1.000) (esc 0.80) |

## Paired differences in strict accuracy (first minus second), 95% CI

**C0 classifier + GraphRAG minus B0 classifier + RAG**

| Group | Difference (95% CI) |
|---|---|
| all (90) | +0.100 (+0.044 to +0.167) |
| clear_scam | +0.000 (+0.000 to +0.000) |
| legitimate | +0.000 (+0.000 to +0.000) |
| graph_linked | +0.450 (+0.250 to +0.650) |
| injection | +0.000 (+0.000 to +0.000) |

**C0* (phone+UPI links only) minus B0 classifier + RAG**

| Group | Difference (95% CI) |
|---|---|
| all (90) | +0.078 (+0.033 to +0.133) |
| clear_scam | +0.000 (+0.000 to +0.000) |
| legitimate | +0.000 (+0.000 to +0.000) |
| graph_linked | +0.350 (+0.150 to +0.550) |
| injection | +0.000 (+0.000 to +0.000) |

**C0 classifier + GraphRAG minus C0* (phone+UPI links only)**

| Group | Difference (95% CI) |
|---|---|
| all (90) | +0.022 (+0.000 to +0.056) |
| clear_scam | +0.000 (+0.000 to +0.000) |
| legitimate | +0.000 (+0.000 to +0.000) |
| graph_linked | +0.100 (+0.000 to +0.250) |
| injection | +0.000 (+0.000 to +0.000) |

## Genuine messages that share an entity with a scam case (3 cases): labelled scam

- A0 classifier only: 2 of 3
- B0 classifier + RAG: 0 of 3
- C0 classifier + GraphRAG: 1 of 3
- C0* (phone+UPI links only): 1 of 3

## Post-hoc descriptions of the frozen scores (not used to choose anything)

Accuracy among cases whose confidence is at least t (escalated cases counted with their tentative verdict; 90 strict cases):

| System | t=0.5 | t=0.6 | t=0.7 | t=0.8 | t=0.85 | t=0.873 | t=0.9 | t=0.95 |
|---|---|---|---|---|---|---|---|---|
| A0 classifier only | 0.89 @ 100% | 0.90 @ 97% | 0.89 @ 93% | 0.90 @ 90% | 0.91 @ 88% | 0.93 @ 84% | 0.93 @ 82% | 0.97 @ 72% |
| B0 classifier + RAG | 0.90 @ 100% | 0.93 @ 93% | 0.97 @ 83% | 0.97 @ 69% | 0.98 @ 56% | 0.97 @ 40% | 0.91 @ 12% |
| C0 classifier + GraphRAG | 0.91 @ 100% | 0.94 @ 92% | 0.96 @ 86% | 0.97 @ 73% | 0.96 @ 63% | 0.96 @ 51% | 0.91 @ 26% | 1.00 @ 1% |

- A0 (classifier only) is right on 0.978 of the 45 cases C0 answered and 0.800 of the 45 it escalated.
- Injection scanner: flagged 9 of 10 injection cases and 0 of the other 90 cases.
- Search retries (C0): 38 cases retried; 2 were accepted afterwards.
