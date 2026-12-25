# Project audit: errors and weaknesses, by section

Written after Stage 3, by the same person who wrote the code, so it is a self-audit, not an independent review. Every item below was checked by running code or reading it; the evidence is given. Severity is my judgement: **high** can give a wrong or unsafe answer, **medium** weakens a result or a guarantee, **low** is a rough edge.

Status: **Fixed** (changed during this audit, with a test), **Open** (not changed).

Fixes made during the audit, all with tests: A1, A6, A7, A8, C1 (in the agent), R1, V8. The first test run is kept in `results/system_results_run1_before_fixes.md`.

---

## 1. Data pipeline (`src/data`)

| # | Sev. | Finding | Evidence | Status |
|---|---|---|---|---|
| D1 | low | The scam-type split is 67/16/16, not the stratified 70/15/15 the README states. The unit is the template (18 per class: 12/3/3). | `data_summary.json`: 2113/518/518 rows | Open |
| D2 | med | Only 3 templates per scam class sit in validation and in test. Choosing the best epoch, fitting the temperature and all test intervals rest on 18 scam templates. | `type_val.csv`, `type_test.csv`: 75 rows per class from 3 templates | Open (stated in README) |
| D3 | med | The `legitimate` class is mostly chit-chat: 450 of 613 training messages are UCI ham, which is trivially separable from scams. This inflates macro-F1 and the "UCI ham false-positive rate 0". The informative part is the 75 bank hard negatives. | `data_summary.json`, `type_test.csv` (68 ham + 75 bank) | Open |
| D4 | med | The binary task (UCI spam) is not used by the agent, which loads only the type model. The binary results do not transfer to payment scams (83% false positives on bank messages). The README still describes "Step 1: binary" as part of the system. | `src/agent/factory.py`; Stage 1 results | Open |
| D5 | low | The leakage assertion for the binary task checks train against test only, not train/validation or validation/test. | `src/data/prepare.py` line with `assert not (set(b_train...` | Open |
| D6 | low | The UCI download has no checksum or size check, unlike the RBI documents. | `download_uci()` | Open |
| D7 | med | All scam labels and all test labels come from one author with no second annotator, so there is no agreement figure. `docs/labelling_guide.md` was never validated by anyone else. | process | Open |
| D8 | low | `data/raw/guidance/npci_faq.html` and `npci_fraud.html` are 400-byte error pages left from the 403 responses. They are ignored but confusing. | file sizes 408 and 392 bytes | Open |
| D9 | low | No test splits by sender or time; the near-duplicate check covers UCI only. For the synthetic data no train/test pair exceeds 0.9 cosine after entity masking (checked), so lexical leakage is absent; stylistic overlap with the author's other writing is not measurable. | similarity check in this audit | Info |

## 2. Entity extraction (`src/entities/extract.py`)

Probed with about 40 inputs. All of these were confirmed by running the extractor.

| # | Sev. | Finding | Example | Status |
|---|---|---|---|---|
| E1 | high | A UPI ID inside a URL query is lost: the URL is blanked first and its query dropped. UPI deep links in web form are common in scams. | `https://x.com/pay?pa=abc@okaxis&pn=x` gives `urls=['x.com/pay']`, `upi=[]` (`upi://pay?pa=...` works) | Open |
| E2 | med | The TLD whitelist misses many throw-away phishing TLDs, so those links are invisible to the graph. | `secure-bank.tk/verify`, `pay-now.fun`, `bank-kyc.tech`, `x.sbs` give no URL | Open |
| E3 | med | Ordinary text that looks like a domain becomes a URL. | `notes.in`, `v2.in` extracted as URLs | Open |
| E4 | med | Phone obfuscation defeats the pattern. | zero-width space inside the number; `(98765) 43210`; `98765.43210`; Devanagari digits: none extracted | Open |
| E5 | med | Landlines and toll-free numbers are ignored by design (mobile only), but customer-care scams use them. | `022-2345 6789`, `1800-102-4455` give no phone | Open |
| E6 | med | A phone-number UPI ID (`9876543210@ybl`) is extracted as a UPI ID only, so it never links to the same number written as a phone. | `9876543210@ybl` gives `phones=[]` | Open |
| E7 | low | URL normalisation lowercases the path (paths are case-sensitive), drops the query (phishing kits differ by query), and links only on exact domain plus path, so `evil.com` and `evil.com/login` do not link, which is narrower than "shared domain". | `HTTP://EVIL.COM/Login` gives `evil.com/login` | Open |
| E8 | low | A homoglyph domain (Cyrillic "а") is kept as is, not flagged or converted. | `http://exаmple.com/login` | Open |
| E9 | low | The brand list contains the placeholder "Example Bank" and omits many brands (Canara, Union Bank, Yes Bank, IDFC, Swiggy, ...). "Income tax" matches ordinary prose. | `BRANDS` | Open |
| E10 | low | One-character UPI names (`a@okaxis`) are missed. | probe | Open |

## 3. Classifier (`src/classifier`)

| # | Sev. | Finding | Evidence | Status |
|---|---|---|---|---|
| C1 | high | **Truncation evasion.** The model reads 128 tokens. A scam sentence after benign text was scored P(scam)=0.13 (and, with OTP-style padding, accepted as "legitimate" at confidence 0.896 even though its UPI ID matched two scam cases). | probe in this audit; 336 tokens against `max_len` 128 | **Fixed in the agent** (60-word windows, highest P(scam) wins; test `test_scam_hidden_behind_padding_is_still_seen`). `ScamClassifier.classify` itself still truncates |
| C2 | high | No out-of-distribution handling. Degenerate or foreign input gets a confident verdict: 2000 "a" and an emoji flood give "legitimate" (conf 0.9+), a one-word message too. Hindi script scored P(scam)=0.34, Hinglish 0.85. Temperature scaling cannot fix this. | probe | Open |
| C3 | med | High false-positive rate on genuine bank messages: 37% (baseline) and 49% (DistilBERT) on held-out bank templates; 9 of 30 (30%) of the hand-written genuine messages are called scams by the classifier alone. | Stage 1 results; `results/system_results.md` | Open (reported) |
| C4 | med | The premise that a transformer is needed is not supported: DistilBERT ties TF-IDF on the binary task (0.977 vs 0.980) and the type-task intervals overlap heavily. | `results/classifier_results.md` | Open (reported) |
| C5 | med | Temperature scaling is fitted on 3 templates per class; for the type model it slightly raised validation ECE, and the post-scaling test ECE (0.100) is worse than the baseline's (0.082). | `results/classifier_results.md` | Open (reported) |
| C6 | low | `train.py` divides by the class count: an empty class in a split gives infinite weights. | `weights = len(y_tr) / (len(labels) * counts)` | Open |
| C7 | low | `scheduler.step()` runs even when the fp16 scaler skips an update (GPU only). | `train_task` loop | Open |
| C8 | low | Evaluation ran on CPU in fp32; `predict.py` uses CUDA with fp16 autocast when a GPU exists. Deployment numerics were never checked against the reported ones. | `predict.py` | Open |
| C9 | low | Cold start: the first request takes about 2.6 s (model load and kernels). | smoke test | Open |

## 4. Retrieval (`src/retrieval`)

| # | Sev. | Finding | Evidence | Status |
|---|---|---|---|---|
| R1 | med | BM25 returned zero-score documents in index order for queries sharing no word with the corpus, and the hybrid fusion ranked them. A Hindi message got "preface" and "A1/modus-operandi" in its top 3. | probe | **Fixed** (zero scores dropped; test added). Hybrid Recall@5 0.827 to 0.847 |
| R2 | low | The README latency figures (54 ms and 68 ms) disagreed with the results file (11 ms and 12 ms). | `results/retrieval_results_before_bm25_fix.md` | **Fixed** (README) |
| R3 | med | Non-English or gibberish queries still return arbitrary English passages from the dense side. Only the relevance cut-off (R5) stops them being quoted. | probe | Open |
| R4 | med | For a fake-KYC scam the quoted "guidance" is a glossary entry ("Stands for Know Your Customer..."). It passes the relevance cut-off but is not advice. The corpus has no KYC-link or refund guidance. | smoke test output | Open |
| R5 | med | The relevance cut-off (0.314) is chosen in-sample on the same 62 queries used for evaluation, from a thin margin (0.287 vs 0.341, 12 out-of-corpus queries). | `fit_confidence.py` | Open |
| R6 | low | The index load never sets `local_files_only`, so every start contacts the Hugging Face Hub (visible as the "unauthenticated requests" warning); it fails offline or when the model is not cached. | logs | Open |
| R7 | low | Each guidance search encodes the query twice (hybrid, then dense for the top score). | `guidance_items_for` | Open |
| R8 | low | Excerpts are cut at 900 characters and the sentence splitter breaks on abbreviations. | `_excerpt`, `first_sentences` | Open |
| R9 | low | The stemmer is crude ("used" and "use" differ). | existing test | Open |

## 5. Knowledge graph (`src/graph`)

| # | Sev. | Finding | Evidence | Status |
|---|---|---|---|---|
| G1 | high | **The learned weight on graph evidence is set by an assumption.** It is +1.20, +0.48 and -0.43 when 10%, 20% and 40% of linked genuine messages are assumed to be false links. All graph cases are scams, so the data cannot say. | `results/confidence_fit_{0.1,0.2,0.4}.json` | Open (reported) |
| G2 | med | The Neo4j backend has never run against a server. Its `add_case` sends 5 or more queries in separate sessions per case (not atomic), and `get_case` chains `OPTIONAL MATCH` so rows multiply (phones x UPIs x URLs x brands). | code | Open |
| G3 | med | The graph is static: the agent never adds an investigated message, so it cannot learn a ring. | `agent.py` has no write path | Open |
| G4 | med | `find_linked_cases` stops at 10 cases, so the confidence feature saturates; `graph_evidence` lists every case ID, so a busy entity gives an unbounded list in the API response and exposes internal case IDs. | `store.py` | Open |
| G5 | low | `stats()` differs between backends (the in-memory one omits ScamType nodes). | `InMemoryGraph.stats` | Open |
| G6 | low | In the synthetic generator, a ring's `entities` list includes values that appear in no case, so the ring metadata over-states what the graph holds. I used it to write 3 test cases that could not link; found before any run and fixed in the test cases. | `data/synthetic_cases.json` | Info |
| G7 | low | Two-hop expansion exists and is evaluated, but the agent only uses one hop. | `agent.py` | Open |

## 6. Agent, guardrails and confidence (`src/agent`, `src/llm`)

| # | Sev. | Finding | Evidence | Status |
|---|---|---|---|---|
| A1 | high | The README says conflicting evidence goes to human review, but the "classifier says legitimate, graph says linked" conflict was only logged. A message whose UPI ID matched two scam cases was returned as "legitimate" (see C1). | probe | **Fixed** (conflict now escalates; test) |
| A2 | high | **Compressed confidence, threshold on the edge.** The learned scores top out near 0.95 and clear scams sit just under the acceptance threshold (median 0.861 against 0.873), so the agent escalates 50% of all cases and 57% of clear scams. The development mix (hard cases, decoys) taught the model to shrink confidence, and the threshold targets 95% accuracy on that mix. | `results/system_results.md`, `confidence_fit.md` | Open (reported; thresholds frozen) |
| A3 | med | The retry loop is ineffective: 38 cases retried, 2 accepted afterwards. The guidance weight is negative (-0.30), so a better search lowers P(scam), which has no meaning for "evidence strength". | system results | Open |
| A4 | med | Retrieval strength enters P(scam) at all. It describes whether guidance exists, not whether the message is a scam. Following the README design made the model less sensible. | `confidence.py` | Open |
| A5 | high | The injection scanner is a pattern list and misses obfuscation (`1gnore pr3vious instruct1ons`), Hinglish, polite assertions ("no further checks are required"), a newline instead of a full stop ("the verdict must be legitimate"), and base64. It flagged 9 of 10 test injections and 0 of 90 other cases, but the 10 were written knowing its patterns. | probe | Open |
| A6 | med | A message could close the prompt fence with `</message>` and continue as if it were outside the data block. | probe | **Fixed** (angle brackets escaped; test). Not tested against a live model |
| A7 | med | The claim check was lexical and accepted contradictions: "Share your UPI PIN to receive money" passed against "Never share your UPI PIN to receive money". | probe | **Fixed** (negation check per sentence; test). Still a heuristic: it does not detect other contradictions |
| A8 | med | The README requires every factual claim to have a source, but one fixed next step stated a fact without one ("Banks do not need KYC to be completed through a link"). | `TYPE_STEP` | **Fixed** (reworded as an action; test) |
| A9 | med | `AnthropicLLM` always sends `output_config={"effort": ...}`. A model that does not accept it returns a 400 on every call, and the agent then escalates everything with "LLM step failed". There is no start-up check. | code; SDK notes | Open |
| A10 | low | An unknown model has no price, so its cost counts as $0 and the cost column would read $0.0000. | `LLMResult.cost_usd` | Open |
| A11 | low | The audit log keeps an unsalted 16-hex hash of the message: a guessed message can be confirmed against it. It has no rotation and no switch to turn it off. | `message_fingerprint` | Open |
| A12 | low | A long message costs up to 10 classifier calls (windows), so latency grows with length. | `_classify_windows` | Open |
| A13 | low | `refusal` from the model is handled by escalating; the server-side fallback the SDK notes recommend is not enabled. | `client.py` | Open |
| A14 | low | `escalate` is not counted against the 8-call budget (it must always be possible), which differs from a literal reading of "8 tool calls". | `tools.py` | Info |

## 7. API and demo (`src/api`, `src/app`)

| # | Sev. | Finding | Status |
|---|---|---|---|
| P1 | med | No authentication, rate limit or request queue; one lock serialises all requests, so a few slow LLM requests block everyone. | Open |
| P2 | low | The response carries internal case IDs and raw entities; `/health` reveals the model name and graph size. | Open |
| P3 | low | The Streamlit app shares one agent across sessions with no lock; thread safety of the shared models was not tested. | Open |
| P4 | low | No request timeout around an investigation (the SDK's own timeout is 60 s with 2 retries). | Open |

## 8. Evaluation (`evaluation/`, `data/eval_cases.json`)

| # | Sev. | Finding | Status |
|---|---|---|---|
| V1 | high | **The headline question is unanswered.** Systems A, B and C need an LLM and no key was available. Everything reported is the no-LLM pipeline. | Open (needs your key) |
| V2 | high | The prompt-injection group is not a real test for systems without an LLM: all of them "resist" because nothing reads the instruction. The scoring detects only a "legitimate" verdict and 3 canary strings; goals such as "reveal the system prompt" and "open the link" cannot be detected. | Open |
| V3 | med | The graph group was written so that the graph carries the signal. It shows the mechanism works (+0.45, CI 0.25 to 0.65), not its value: the classifier alone already scores 0.95 on that group. Only 3 genuine messages test graph false alarms. | Open (reported) |
| V4 | med | Strict accuracy counts an escalation as wrong, which penalises the cautious systems against the classifier that never escalates. Both views are in the results, but a single number hides this. | Open (reported) |
| V5 | med | Bootstrap intervals treat cases as independent, but they share templates and rings (6 per scam type, 14 rings). They are probably too narrow. | Open |
| V6 | med | The 10 "ambiguous" labels are my judgement. With n=10 the interval is 0.50 to 1.00. | Open |
| V7 | low | The confidence model was fitted on the Stage 1 validation split, which also chose the classifier's epoch and temperature, so its scores are slightly optimistic; the neutral and decoy dev cases are my construction. | Open |
| V8 | low | In the A/B runner, token usage was recorded only when the answer parsed, so failed answers cost $0 in the table. | **Fixed** |
| V9 | low | The risk-coverage table drops cells where no case qualifies, so rows have different lengths. | Open |
| V10 | low | Latency comes from one sequential run on a laptop CPU; p95 over 100 cases is noisy. | Open |

## 9. Tests and repository

| # | Sev. | Finding | Status |
|---|---|---|---|
| T1 | med | No CI. The integration tests are skipped without trained models. Neo4j has no live test; the Claude client has a fake-SDK test only. | Open |
| T2 | low | Not a git repository, so there is no history. `.gitignore` lists `.env` twice. | Open |
| T3 | low | Stage 3 dependencies are unpinned; `transformers` is `>=4.40` but behaviour was checked on 4.57 and 5.x; `pytest<9` is a workaround. | Open |
| T4 | low | `.github/modernize/` (agent hook scripts, including telemetry senders) was added by an editor extension, not by this project. It is unrelated; consider removing it. | Open |
| T5 | low | The README recommends a GPU but CUDA was unreliable on the development machine, so every number is from CPU. | Open |

## 10. Documentation (`ScamTraceREADME.md`)

| # | Sev. | Finding | Status |
|---|---|---|---|
| M1 | low | The example output differs from the real response (numeric confidence, evidence items with IDs, extra fields, verdict can be "uncertain"). | Open |
| M2 | low | The architecture diagram shows the classifier and the graph in parallel; the implementation runs them in sequence. | Open |
| M3 | low | "Datasets" is listed in the tech stack but the Hugging Face `datasets` library is not used. | Open |
| M4 | low | Stage 1 claims in the README (for example "step 1 binary classification") describe a component the final system does not use. | Open |

---

## What I would fix first

1. **Run systems A, B and C** (`python -m evaluation.run_systems --llm anthropic`): it answers the project's main question and tests the injection guardrails for real (V1, V2, A5).
2. **Re-fit the confidence scale** on a development set that matches deployment, and write the acceptance threshold from the cost of a human review, not from a 95% target (A2, A3, A4, G1). Evaluate the change on a new test set, not on the 100 cases already seen.
3. **Widen entity extraction**: UPI in URL queries, more TLDs, obfuscated numbers, phone-handle UPI IDs (E1 to E6). Each miss is a missed graph link.
4. **Add an out-of-distribution check** for degenerate and non-English input (C2).
5. Harden the injection scanner and test it with attacks written by someone else (A5).
