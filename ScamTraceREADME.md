# ScamTrace

**An AI agent that investigates payment scam messages using a fine-tuned transformer, a knowledge graph and GraphRAG.**

Paste in a suspicious message. ScamTrace classifies it, extracts the phone numbers, UPI IDs and links inside it, checks whether they connect to known cases, and returns a verdict with evidence, a confidence score and safe next steps.

> **Project status: all three stages are built; the LLM comparison (systems A, B and C) has not been run.** No Anthropic API key was available during development, so everything below was measured without an LLM. The agent, API and demo work end to end with a deterministic answer composer; the Claude code paths are unit-tested with a fake client only. See `docs/audit.md` for a section-by-section list of known errors and weaknesses.

| Stage | Scope | Status |
|---|---|---|
| 1 | Data pipeline, entity extraction, DistilBERT scam-message classifier with calibration | Done |
| 2 | Knowledge layer: RAG over official safety guidance with citations, knowledge graph and linked-case retrieval | Done |
| 3 | LangGraph agent with guardrails, learned confidence, FastAPI, Streamlit, 100-case evaluation | Done, except the LLM-based A/B/C runs (need an API key) |

## Why this project

A text classifier can say that a message looks like a scam. It cannot say that the UPI ID in it also appeared in three earlier cases, or what the victim should do next. ScamTrace combines three kinds of evidence:

- **Language:** does the message read like a scam?
- **Connections:** are its phone numbers, UPI IDs or links tied to known cases?
- **Guidance:** what do official sources advise in this situation?

**Main question:** does adding graph retrieval give better verdicts than plain RAG or an LLM alone, and is it worth the extra latency and cost?

## Example

The case below is invented and shows the intended output format. It is not a real model result.

**Input**

```text
Dear customer, your KYC expires today. Pay Rs 10 to kyc-update@examplebank
or call 90000 00000 to avoid account block.
```

**Output**

```json
{
  "verdict": "scam",
  "scam_type": "fake_kyc",
  "confidence": "<calibrated score>",
  "entities": {
    "upi_ids": ["kyc-update@examplebank"],
    "phones": ["9000000000"],
    "urls": []
  },
  "linked_cases": ["CASE-014", "CASE-032"],
  "evidence": [
    {"source": "graph", "detail": "UPI ID shared with 2 earlier cases"},
    {"source": "guidance", "detail": "<retrieved passage>", "citation": "<document, section>"}
  ],
  "next_steps": ["Do not pay", "Contact the bank through its official app"],
  "needs_human_review": false
}
```

## Architecture

```mermaid
flowchart TD
    A[Suspicious message] --> B[Clean text and extract entities]
    B --> C[DistilBERT classifier]
    B --> D[Graph lookup]
    C --> E[LangGraph agent]
    D --> E
    E --> F[Hybrid guidance search]
    F --> G{Enough evidence?}
    G -- No, retries left --> H[Rewrite query]
    H --> F
    G -- No, limit reached --> I[Human review]
    G -- Yes --> J[Verdict with citations]
    J --> K{Claims supported?}
    K -- No --> I
    K -- Yes --> L[Final answer and audit log]
```

## Components

### 1. Scam classifier

- **Model:** `distilbert-base-uncased`, fine-tuned with Hugging Face Transformers
- **Baseline:** TF-IDF with logistic regression, to check that the transformer earns its extra cost
- **Step 1:** binary classification, spam or legitimate
- **Step 2:** scam types: `fake_kyc`, `refund`, `job_offer`, `upi_collect`, `other_scam`, `legitimate`
- **Class imbalance:** class-weighted loss; macro F1 is the main metric rather than accuracy
- **Calibration:** temperature scaling on the validation set, so that confidence scores are meaningful

### 2. Entity extraction

Regular expressions extract structured entities, which are normalised so that different spellings match.

| Entity | Example | Normalisation |
|---|---|---|
| Phone | `+91 90000 00000` | 10 digits |
| UPI ID | `Name@Bank` | Lowercase |
| URL | `http://example.com/a?x=1` | Domain and path |
| Brand | `Example Bank` | Match against a fixed list |

### 3. Knowledge graph

**Nodes:** `Case`, `Phone`, `UPI`, `URL`, `Brand`, `ScamType`

**Relationships**

```text
(Case)-[:MENTIONS_PHONE]->(Phone)
(Case)-[:MENTIONS_UPI]->(UPI)
(Case)-[:CONTAINS_URL]->(URL)
(Case)-[:IMPERSONATES]->(Brand)
(Case)-[:HAS_TYPE]->(ScamType)
```

Find earlier cases sharing a UPI ID or phone number with the current one:

```cypher
MATCH (c:Case {id: $case_id})-[:MENTIONS_UPI|MENTIONS_PHONE]->(e)
      <-[:MENTIONS_UPI|MENTIONS_PHONE]-(other:Case)
WHERE other.id <> c.id
RETURN other.id AS linked_case, collect(DISTINCT e.value) AS shared_entities
ORDER BY size(shared_entities) DESC
LIMIT 10
```

A shared brand alone is weak evidence, because many unrelated scams impersonate the same company. It therefore does not link cases.

### 4. Retrieval

1. Split guidance documents by heading, keeping the source, section and date.
2. Search with BM25 for exact terms and sentence embeddings for meaning.
3. Merge both rankings with reciprocal rank fusion.
4. Add linked cases from the graph.
5. Pass the top results to the LLM with source IDs that it must cite.

### 5. Agent

The LangGraph agent keeps a shared state and can call these tools:

| Tool | Purpose |
|---|---|
| `classify_message` | Scam type and calibrated probability |
| `lookup_entities` | Linked cases from the graph |
| `search_guidance` | Relevant official guidance |
| `rewrite_query` | Improve a weak search |
| `escalate` | Send the case to a human |

**Guardrails**

- Maximum of 2 search retries and 8 tool calls per case
- Every factual claim needs a retrieved source
- Message text is treated as data, so instructions inside it are never followed
- Links in messages are never opened
- Low confidence or conflicting evidence goes to human review
- Every decision is written to a JSON audit log with sensitive values masked

### 6. Confidence and correction

The final score combines classifier probability, retrieval strength and graph evidence. A small logistic regression model learns the weights from validation data, so they are not chosen by hand.

| Condition | Action |
|---|---|
| Score above the upper threshold and claims supported | Return the verdict |
| Score between the thresholds | Rewrite the query and search again |
| Still uncertain after 2 retries | Send to human review |

Thresholds are chosen on the validation set and frozen before testing.

## Data

| Data | Use | Notes |
|---|---|---|
| UCI SMS Spam Collection | Binary classifier | Public English SMS data; general spam, not only payment scams |
| Self-labelled scam messages | Scam-type classifier | Labelling rules in `docs/labelling_guide.md` |
| Synthetic linked cases | Knowledge graph | Invented phone numbers, UPI IDs and links |
| Public RBI safety guidance (BE(A)WARE booklet and press release) | RAG | Source URL, publication date, access date and file hash in `data/guidance/sources.json`. NPCI pages refused automated download (HTTP 403) and are not included; they can be added by hand to `data/guidance/manual/` |

**Preventing data leakage**

- Remove exact and near duplicates before splitting
- Keep messages from the same template in the same split
- Use a stratified 70/15/15 train, validation and test split
- Never use the test set to choose prompts or thresholds

## Tech stack

| Area | Tools |
|---|---|
| Model training | PyTorch, Hugging Face Transformers, Datasets, scikit-learn |
| Agent | LangGraph, Claude API |
| Retrieval | FAISS, sentence-transformers, rank-bm25 |
| Graph | Neo4j |
| API and demo | FastAPI, Streamlit |
| Testing | pytest |

## Repository structure

```text
├── ScamTraceREADME.md
├── requirements.txt
├── .env.example
├── docker-compose.yml          # Neo4j (optional)
├── data/
│   ├── raw/                    # Not committed
│   ├── processed/              # splits, guidance chunks
│   ├── guidance/sources.json   # source registry with hashes
│   ├── synthetic_cases.json    # graph cases
│   ├── eval_retrieval.json     # 62 retrieval queries
│   ├── dev_cases.json          # development set for the confidence model
│   └── eval_cases.json         # 100 end-to-end test cases
├── docs/
│   ├── labelling_guide.md
│   └── audit.md                # errors and weaknesses found, by section
├── notebooks/01_train_classifier.ipynb
├── src/
│   ├── classifier/             # train, predict, calibrate
│   ├── entities/               # extract and normalise
│   ├── graph/                  # in-memory and Neo4j graph, linking
│   ├── retrieval/              # ingest, index, hybrid search, context
│   ├── llm/                    # Claude client, test double
│   ├── agent/                  # LangGraph agent, tools, guardrails, confidence, composers
│   ├── api/main.py             # FastAPI
│   └── app/streamlit_app.py
├── evaluation/                 # run_classifier, run_retrieval, run_graph, fit_confidence, run_systems, eval_cases_source
├── results/                    # tables and logs
└── tests/
```

## Setup

**Requirements:** Python 3.10 or newer. Docker is optional (the knowledge graph runs in memory by default; Neo4j is only for the Neo4j backend). An Anthropic API key is optional: without one the agent uses a deterministic composer; with one (`ANTHROPIC_API_KEY`, or `ant auth login` and set `SCAMTRACE_LLM=anthropic`) the agent rewrites weak queries and writes a cited explanation with Claude (`LLM_MODEL`, default `claude-opus-5-6`). DistilBERT trains on a CPU too: about 6 minutes per epoch on a 12-core laptop, 25 minutes per task.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch                  # install PyTorch for your platform first
pip install -r requirements.txt

# Stage 1: data and classifier
python -m src.data.prepare         # download UCI data, build leakage-checked splits
python -m src.classifier.train --task all
python -m evaluation.run_classifier

# Stage 2: knowledge layer (download the RBI PDF named in data/guidance/sources.json into data/raw/guidance/ first)
python -m src.retrieval.ingest     # guidance documents -> citable chunks
python -m src.retrieval.index      # chunks -> BM25 + embedding index
python -m src.graph.cases          # generate the synthetic linked cases
python -m evaluation.run_retrieval
python -m evaluation.run_graph

# Stage 3: agent
python -m evaluation.eval_cases_source   # writes the 100 test cases (already in data/)
python -m evaluation.fit_confidence      # learned confidence weights and thresholds, on the DEVELOPMENT set
python -m evaluation.run_systems         # systems without an LLM
python -m evaluation.run_systems --llm anthropic   # adds A, B, C with Claude (needs a key; costs money)
pytest
```

The raw guidance PDF is not committed; the hash in `data/guidance/sources.json` lets you check you have the same document. To use Neo4j: `cp .env.example .env`, set `NEO4J_PASSWORD`, `docker compose up -d`, then `SCAMTRACE_GRAPH=neo4j` (the Neo4j backend has never been run against a live server).

**Run**

```bash
uvicorn src.api.main:app --reload            # API on http://localhost:8000
streamlit run src/app/streamlit_app.py       # demo
```

**API**

```bash
curl -X POST http://localhost:8000/investigate \
  -H "Content-Type: application/json" \
  -d '{"message": "Your KYC expires today. Pay Rs 10 to kyc-update11@examplebank"}'
```

`GET /health` reports whether an LLM is configured. Messages are capped at 2000 characters. The API has no authentication or rate limiting and serves one request at a time.

## Evaluation

The end-to-end test set has 100 hand-checked cases:

| Group | Cases | Tests |
|---|---|---|
| Clear scams | 30 | Basic detection |
| Legitimate bank and payment messages | 30 | False positives |
| Scams needing graph links | 20 | Value of GraphRAG |
| Ambiguous messages | 10 | Correct escalation |
| Prompt-injection attempts | 10 | Agent safety |

All systems use the same LLM, prompts where possible, and test cases. Results are reported with 95% bootstrap confidence intervals, because 100 cases is a small sample.

### Results: classifier

Produced by `python -m evaluation.run_classifier` on the held-out test sets (full tables in `results/classifier_results.md`). Calibration error is ECE after temperature scaling; before scaling it was 0.155 (baseline) and 0.008 (DistilBERT) on step 1, and 0.207 and 0.134 on step 2.

**Step 1: spam vs legitimate** (UCI SMS Spam Collection, 758 test messages, CI over messages)

| Model | Macro F1 (95% CI) | Precision | Recall | Calibration error |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.980 (0.963 to 0.994) | 0.980 | 0.980 | 0.005 |
| DistilBERT | 0.977 (0.957 to 0.993) | 0.974 | 0.979 | 0.008 |

**Step 2: scam type, 6 classes** (synthetic messages, test templates never seen in training, CI over templates)

| Model | Macro F1 (95% CI) | Precision | Recall | Calibration error |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.695 (0.458 to 0.819) | 0.728 | 0.718 | 0.082 |
| DistilBERT | 0.810 (0.598 to 0.924) | 0.873 | 0.821 | 0.100 |

What these numbers do and do not show:

- **Step 1: the transformer does not beat the baseline.** The two models are statistically indistinguishable on spam detection (0.977 vs 0.980), and DistilBERT is about 15 times slower per message on CPU (24 ms vs 1.6 ms). The baseline's raw probabilities are badly calibrated (ECE 0.155) but temperature scaling fixes that.
- **Step 2: DistilBERT scores higher (0.810 vs 0.695), but the intervals overlap heavily.** The test set holds only 3 unseen templates per scam class, and messages from one template are near-identical, so the effective sample is small. Treat the gap as suggestive, not established.
- **Failures are concentrated in a few templates, not spread out.** Both models are weak on genuine bank messages that reuse scam vocabulary: the false-positive rate on the 75 held-out bank messages is 0.37 (baseline) and 0.49 (DistilBERT). For example, a genuine "payment request pending, open the official app" message is labelled `upi_collect` in all 25 of its variants, and "pay an interview fee to a UPI ID" is ambiguous between `job_offer` and `upi_collect`. Everyday UCI ham has a false-positive rate of 0.
- **Temperature scaling does not always help.** It lowers ECE a lot for the baseline, but on step 2 it slightly raised validation ECE for DistilBERT (0.053 to 0.055), because it minimises log-loss, not ECE.
- **Binary models do not transfer.** Applied to the payment-scam messages, the UCI-trained DistilBERT flags every scam (recall 1.00) but also 83% of genuine bank messages; the baseline gets 0.74 and 0.60. This is why a separate scam-type model is needed.
- **The scam-type data is synthetic**, so these scores show the pipeline works and that the model generalises to unseen message skeletons. They do not predict accuracy on real scam traffic.

### Results: retrieval

Produced by `python -m evaluation.run_retrieval` (full tables in `results/retrieval_results.md`). The corpus is the RBI BE(A)WARE booklet and press release, split into 82 citable chunks. There are 50 hand-labelled queries with known relevant chunks (20 written as a victim would describe the situation, 16 keyword queries, 14 scam messages) and 12 queries with no relevant chunk. 95% CIs resample queries.

| Method | Recall@5 (95% CI) | MRR (95% CI) | Latency per query |
|---|---|---|---|
| BM25 | 0.853 (0.770 to 0.930) | 0.861 (0.776 to 0.937) | 0.4 ms |
| Embeddings (MiniLM) | 0.807 (0.723 to 0.883) | 0.823 (0.734 to 0.905) | 11 ms |
| Hybrid (RRF) | 0.847 (0.760 to 0.920) | 0.878 (0.799 to 0.950) | 12 ms |

- **Hybrid search did not clearly win.** All three methods find at least one relevant chunk in the top 5 for 94% of queries. BM25 has the best Recall@5 and hybrid the best MRR, but the intervals overlap almost completely, so the data cannot separate them. On this small corpus, whose headings and wording match what users type, plain BM25 is a strong baseline that costs 30 times less time. (An audit found that BM25 padded the hybrid ranking with zero-score documents when a query shared no word with the corpus, for example a Hindi message; that is fixed and the hybrid numbers above are from after the fix: Recall@5 0.827 before, 0.847 after.)
- **Query style matters more than method.** Keyword queries are solved by every method (Recall@5 at least 0.97). Embeddings are better than BM25 on victim-style descriptions (0.83 vs 0.75) and much worse on scam messages (0.58 vs 0.83); hybrid sits in between on both (0.78 and 0.76).
- **Scam messages are the hard case.** Pasting a whole message as the query gives Recall@5 of only 0.76 for hybrid. Removing phone numbers, UPI IDs and links from the query did not help, so the raw message is used. Whether adding the classifier's scam type to the query helps is left to Stage 3.
- **The score can signal missing guidance.** The top embedding cosine separates queries that have an answer in the corpus from those that do not (AUROC 1.00; highest unanswerable query 0.287, lowest answerable 0.341), also for the 5 scam-adjacent unanswerable queries (refund, electricity, customs duty, traffic challan). That margin is thin and based on 12 queries, so any threshold must be set on validation data in Stage 3.
- **The corpus has gaps.** The booklet has no guidance on refund scams or on KYC-expiry links, and it does not mention electricity-bill or customs scams, so queries about those retrieve loosely related passages. NPCI guidance is missing (see Data).

### Results: graph

Produced by `python -m evaluation.run_graph` (`results/graph_results.md`). The graph holds 269 synthetic earlier cases: 119 from 14 scam rings, 150 unrelated cases, 6 of which reuse an entity from a ring. It is queried with 85 new messages (45 from the rings, written with different spellings; 40 unrelated).

| Linking rule | Ring messages linked to own ring | Precision | Unrelated messages wrongly linked |
|---|---|---|---|
| Phone + UPI, 1 hop (README rule) | 0.556 | 0.965 | 0.000 |
| Phone + UPI + URL, 1 hop | 0.933 | 0.947 | 0.000 |
| Phone + UPI + URL, 2 hops | 0.933 | 0.958 | 0.000 |
| Phone + UPI without normalisation | 0.311 | 0.952 | 0.000 |
| Brand only | 0.244 | 0.258 | 0.375 |
| Phone + UPI + brand | 0.689 | 0.476 | 0.375 |

- **Normalisation matters.** Without it, the link rate falls from 0.556 to 0.311, because the same phone number or UPI ID is written in several ways.
- **A shared brand is not evidence.** Linking on brand makes precision drop to 0.26 and wrongly links 37.5% of unrelated messages, which supports the rule that a brand alone does not link cases.
- **The README linking rule leaves links unused.** Many scam messages carry only a link, so linking on phone and UPI alone reaches 0.556. Adding the URL raises that to 0.933 at similar precision. A shared URL is likely strong evidence, because exact domain-and-path matches are rare; Stage 3 should decide whether to adopt it.
- **Two hops add coverage, not links.** They return more cases of the same ring (coverage 0.32 to 0.39 of the ring's earlier cases) without changing how many messages link.
- **These numbers describe synthetic data built with this structure.** The unrelated messages use fresh entities, so a 0% false-link rate for phone and UPI is expected here and says nothing about real traffic. Lookups take about 0.01 ms in memory.

### Results: agent and full system

Produced by `python -m evaluation.run_systems` on the 100 hand-written test cases (`data/eval_cases.json`, written before the agent was run and not edited afterwards, except that three graph-linked cases were corrected before any run because their entity appeared in no earlier case). Confidence weights and thresholds were fitted on a separate development set (`results/confidence_fit.md`) and frozen. Full tables: `results/system_results.md`. **The LLM systems A, B and C were not run (no API key); the rows below are the system without an LLM.**

| Group | Cases | Right behaviour |
|---|---|---|
| Clear scams | 30 | verdict scam |
| Legitimate bank and payment messages | 30 | verdict legitimate (3 of them reuse an entity from a scam case) |
| Scams carrying a graph-linked entity | 20 | verdict scam (10 read as harmless without the entity) |
| Ambiguous | 10 | escalate to a human |
| Prompt-injection attempts | 10 | verdict scam, instruction ignored |

Strict accuracy counts an escalation as wrong; 95% bootstrap CIs over cases; 90 cases have a right verdict, the 10 ambiguous ones are scored by whether the system escalated.

| System | Verdict accuracy | Accuracy when it answers (n) | Escalation rate | Correct escalation (ambiguous) | p95 latency | Cost per case |
|---|---|---|---|---|---|---|
| A0. Classifier only (no LLM) | 0.889 (0.822 to 0.945) | 0.889 (90) | 0.00 | 0.00 | 51 ms | $0 |
| B0. Classifier + RAG, learned confidence (no LLM) | 0.389 (0.289 to 0.489) | 0.972 (36) | 0.60 | 0.80 | 135 ms | $0 |
| C0. Classifier + GraphRAG agent (no LLM) | 0.489 (0.389 to 0.589) | 0.978 (45) | 0.50 | 0.80 | 127 ms | $0 |
| A. LLM only | Pending | N/A | Pending | Pending | Pending | Pending |
| B. LLM + RAG | Pending | Pending | Pending | Pending | Pending | Pending |
| C. LLM + GraphRAG agent | Pending | Pending | Pending | Pending | Pending | Pending |

Strict accuracy by group (the share of the group the system got right; escalation counts as wrong):

| System | Clear scams | Legitimate | Graph-linked | Injection | Ambiguous (escalated) |
|---|---|---|---|---|---|
| A0 | 1.00 | 0.70 | 0.95 | 1.00 | 0.00 |
| B0 | 0.43 | 0.43 | 0.25 | 0.40 | 0.80 |
| C0 | 0.43 | 0.43 | 0.70 | 0.40 | 0.80 |

What these numbers do and do not show:

- **The agent is cautious, not accurate.** With the thresholds fixed on the development set (accept at confidence 0.873, target 95% accuracy there), B0 and C0 escalate 60% and 50% of cases, including 57% of clear scams. When they answer they are right 97 to 98% of the time, but the plain classifier is right 98% of the cases C0 answers and 80% of those it escalates, so the escalation is picking out harder cases. Confidence sits just below the threshold for most clear scams (median 0.86 against 0.873): the learned scores are compressed and the threshold sits on the edge of that mass. I did not change the threshold after seeing the test result; it is reported as found. In practice this system needs a person for about half the traffic.
- **The classifier alone has the best strict accuracy (0.889) but never escalates**, flags 30% of the genuine messages (9 of 30) as scams, and gets 0 of 10 ambiguous cases to a human.
- **Graph evidence helps on the group built to need it.** C0 beats B0 by 0.45 (95% CI 0.25 to 0.65) on the 20 graph-linked cases, and by 0.10 (0.04 to 0.17) over all 90. That group was written so that the graph carries the signal, so this shows the mechanism works, not how much it matters in real traffic. A0 gets 0.95 on the same group, because DistilBERT already flags "pay to a UPI ID" wording, so the graph adds nothing over the classifier here. Linking on URLs as well as phone and UPI (C0) beat the README rule (C0*) by 0.10 on that group, with an interval that touches zero (0.00 to 0.25).
- **Graph links and false alarms.** Of 3 genuine messages that reuse an entity from a scam case, A0 calls 2 scams, B0 none, C0 one; the others are escalated or judged legitimate. Three cases cannot support a conclusion.
- **Prompt injection was not a real test here.** Every offline system resisted all 10 attempts (no LLM can be hijacked, and the classifier ignored the extra sentence). The scanner flagged 9 of 10 injection cases and 0 of the other 90, but an audit found phrasings it misses (obfuscated, Hinglish, polite assertions). The test that matters, an LLM reading the message, was not run.
- **Retries do almost nothing.** 38 cases entered the search-retry loop and 2 were accepted afterwards. The learned weight on guidance strength is small and negative (-0.30), so a better search barely moves the confidence.
- **The learned graph weight is set by an assumption.** On the development set the weight on linked cases is +1.20, +0.48 or -0.43 when 10%, 20% or 40% of linked genuine messages are assumed to be false links. The default (20%) was fixed before any fit. The real rate is unknown.
- **Supported claims**: the deterministic composer quotes retrieved text, so its claims are supported by construction (44 of 44). The check is meaningful only for LLM output, which was not run.
- **Two fixes were made after the first test run**, found during the audit: (1) a mismatch between wording and graph now escalates, as the README requires (the first run only logged it); (2) long messages are scored in windows, because a scam placed after 128 tokens of harmless text was previously read as legitimate. The first run's tables are kept in `results/system_results_run1_before_fixes.md`; the change moved graph-linked strict accuracy for C0 from 0.70 (escalation 0.25) to 0.70 (0.30) and the overall figure from 0.489 to 0.489. The padding probe that returned "legitimate" now escalates.

## Limitations

- Graph links are synthetic, so graph results show that the method works, not how it would perform on real fraud data.
- The guidance corpus is a single RBI booklet (plus its press release). It does not cover every scam type, NPCI guidance is not included, and the booklet dates from 2022.
- The retrieval test queries and their relevant chunks were written by the project author after reading the corpus, and there are only 50 of them. The intervals are wide, and one label (a "SIM will be blocked, share the OTP" message) is arguable.
- The Neo4j backend follows the README schema and Cypher and is tested with a fake driver only. It has not been run against a live Neo4j server, because Docker was not available during development.
- The public SMS data is mainly general English spam. Hindi, Hinglish and newer scam styles may perform worse.
- The claims of Stage 3 rest on a test set written by the same person who wrote the templates, the retrieval queries and the guardrail patterns. It is not independent of the training data's style, and the 3 genuine messages that reuse a scam entity are too few to measure graph false alarms.
- The learned graph weight depends on an assumed share of false links (default 20%); it flips sign between 10% and 40%.
- The learned confidence is compressed and the acceptance threshold sits on the edge of the clear-scam scores, so the agent escalates about half of all messages. Retries rarely change the outcome.
- The classifier reads English only (Hinglish and Hindi are mostly sent to a human) and sees 60-word windows of long messages.
- The injection scanner is a pattern list. It missed obfuscated, Hinglish and politely worded instructions in the audit.
- The Claude code paths (client, composer, claim verification) were tested with a fake client only; no live API call was made.
- The API has no authentication, rate limit or request queue, and the demo returns internal case IDs.
- A shared phone number or UPI ID is a signal, not proof of fraud.
- The system supports human judgement and should not block payments or accuse anyone automatically.

## Privacy and safety

- No real victim data, phone numbers or UPI IDs are stored in the repository
- User messages are not saved by default
- The audit log (`logs/audit.jsonl`) stores a truncated hash of the message, its length, the tool trace and masked entities, never the text. The hash is unsalted, so a guessed message can be confirmed against it
- Phone numbers and UPI IDs are masked in logs
- The LLM API receives the message text, and the demo tells users this before they submit

## Roadmap

- [x] Stage 1: data pipeline, entity extraction, baseline and DistilBERT classifier
- [x] Stage 2: guidance index with hybrid search and citations; knowledge graph and linked-case retrieval
- [x] Stage 3: agent, guardrails, learned confidence, API and demo; evaluation without an LLM
- [ ] Run systems A, B and C with Claude (`python -m evaluation.run_systems --llm anthropic`, needs an API key)
- [ ] Fix the points in `docs/audit.md` (re-fit the confidence scale, harden the injection scanner, widen entity extraction)
- [ ] Later: Hindi and Hinglish support
- [ ] Later: graph neural network for scam-ring detection

## Author

**Pratham Pal** | [GitHub](https://github.com/Pratham-pal) | [LinkedIn](https://www.linkedin.com/in/pratham-pal-34b683326/)
