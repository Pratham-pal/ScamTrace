# Graph results (synthetic cases)

Graph: 269 earlier cases (119 from 14 rings, 6 unrelated cases that reuse a ring's entity). Queries: 45 new ring messages and 40 new unrelated scams.

| Linking configuration | Link rate | Precision | Ceiling (1 hop) | Ring coverage when linked | False-link rate | Cases returned | ms/lookup |
|---|---|---|---|---|---|---|---|
| phone + UPI, 1 hop (README default) | 0.556 | 0.965 | 0.556 | 0.296 | 0.000 | 1.3 | 0.010 |
| phone + UPI + URL, 1 hop | 0.933 | 0.947 | 0.933 | 0.317 | 0.000 | 2.5 | 0.009 |
| phone + UPI, 2 hops | 0.556 | 0.969 | 0.556 | 0.324 | 0.000 | 1.4 | 0.009 |
| phone + UPI + URL, 2 hops | 0.933 | 0.958 | 0.933 | 0.386 | 0.000 | 3.2 | 0.022 |
| phone + UPI, 1 hop, NO normalisation | 0.311 | 0.952 | 0.556 | 0.210 | 0.000 | 0.5 | 0.009 |
| brand only (strawman) | 0.244 | 0.258 | n/a | 0.337 | 0.375 | 2.8 | 0.030 |
| phone + UPI + brand (strawman) | 0.689 | 0.476 | 0.556 | 0.331 | 0.375 | 3.7 | 0.040 |
