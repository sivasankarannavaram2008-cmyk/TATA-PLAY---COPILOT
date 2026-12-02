## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### 1. Chat API Client (`llm_client.py`)

Set `LLM_MODE=live` and `OPENROUTER_API_KEY` in the environment (never in code or committed files) to route `call_llm` through `requests.post` against the live endpoint instead of `mock_llm.post`.

| Demonstration | Observed Result |
|---|---|
| (a) Missing `Authorization` header / wrong URL | HTTP `401` / HTTP `404` (400 no-retry raised: `True`) |
| (b) `max_tokens=3` truncation | `finish_reason = "length"` (`"I am"`) |
| (c) Stateless single-turn vs multi-turn | Alone: `"I do not know your name."` / With history: `"Your name is Asha."` |
| (d) 30-call loop rate-limit recovery | `3` rate limits (429) recovered; `33` total `post` calls |

### 2. Ticket Classification (Weak vs Zero-Shot vs Few-Shot)

| Prompt | Readable Tickets | Valid Labels | Correct | Accuracy | 429s Recovered |
|---|---:|---:|---:|---:|---:|
| `weak` | 146 | 0 | 0 | 0.00% | 18 |
| `zero_shot` | 146 | 146 | 123 | 84.25% | 18 |
| `few_shot` | 146 | 146 | 142 | 97.26% | 18 |

#### Few-Shot Misclassified Tickets

| Ticket ID | True Category | Zero-Shot | Few-Shot | Text |
|---|---|---|---|---|
| T0041 | plan_change | billing | billing | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | signal | cancellation | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | signal | cancellation | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

### 3. Validated Structured Extraction (`TicketRecord`)

#### Pydantic Validation Checks

| Input | Outcome | Field | Error Type |
|---|---|---|---|
| `urgency="3"` | coerced to 3 (int) | `urgency` | `none` |
| `urgency=9` | ValidationError | `urgency` | `less_than_equal` |
| `category="refund"` | ValidationError | `category` | `literal_error` |

#### Extraction Pipeline Outcomes (150 Tickets)

| Metric | Count |
|---|---:|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| `manual_review` after max retries | 4 |
| Rate limits (429) recovered | 23 |
| Valid records with `wants_refund = true` | 31 |
| Valid records with `subscriber_id = null` | 75 |

#### First-Attempt Failures Breakdown

| Failure Category | Subtype | Count |
|---|---|---:|
| Not valid JSON | Chatty prose wrapper | 12 |
| Not valid JSON | Unreadable ticket (`...`) | 4 |
| Valid JSON breaking schema | `urgency = 7` (out of 1-5) | 6 |
| Valid JSON breaking schema | Invalid `category` | 10 |
| **Total first-attempt failures** | | **32** |

### 4. Retrieval-Augmented Policy Assistant (`chromadb` + `all-MiniLM-L6-v2`)

- **Embedder & vector store:** In-memory `chromadb.Client()` with explicit `hnsw:space = cosine` (`similarity = 1 - distance`) and `SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2')`.

#### (a) Policy Chunk Counts (`size=400, overlap=60`)

| Policy File | Chunks |
|---|---:|
| `cancellation_policy.txt` | 2 |
| `plan_change_policy.txt` | 3 |
| `recharge_and_refund_policy.txt` | 3 |
| `retention_offers_policy.txt` | 3 |
| `technical_support_policy.txt` | 2 |
| **Total** | **13** |

#### (c)-(d) Retrieval, Keyword Baseline & Grounded QA (`400/60`)

| Metric | Value |
|---|---|
| Answerable top-3 file hits | 12 / 12 |
| Answerable top-1 file hits | 12 / 12 |
| Answerable top-1 similarity range | 0.334 to 0.637 (mean 0.514) |
| Unanswerable top-1 similarities | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline top-1 accuracy | 9 / 12 |
| Computed midpoint threshold | 0.3188 (margin / window width: 0.0303) |
| Grounded answers containing expected fact | 12 / 12 |
| Unanswerable questions returning exact fallback | 4 / 4 |
| Distinct ungrounded answers across 16 questions | 1 ("As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.") |

#### (e) Chunk-Size Comparison (`400/60` vs `200/30` on 12 Answerable Questions)

| Chunk Config | Total Chunks | Expected Fact in Top-3 Chunks | Grounded Answer Contains Fact |
|---|---:|---:|---:|
| `size=400, overlap=60` | 13 | 12 / 12 | 12 / 12 |
| `size=200, overlap=30` | 25 | 11 / 12 | 8 / 12 |

### 5. Retention Copilot (`copilot.py`)

- **Valid & consistent briefs:** 15 / 15 (max model re-score diff: `0.00e+00`).
- **Risk band counts:** High: 14, Medium: 1.

#### Recommended Action Counts

| Recommended Action | Count |
|---|---:|
| Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| Offer a free add-on pack for 2 months. | 6 |
| No retention offer applies; keep monitoring the account. | 1 |

#### Policy Offer Rule Verification (All 15 Priority Subscribers)

| Subscriber ID | Prob | Risk Band | Tenure (mo) | Failed (6m) | Segment | Recommended Action | Policy Source |
|---|---:|---|---:|---:|---|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Premium | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
| TP02346 | 0.7270 | High | 52 | 4 | Premium | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
| TP02228 | 0.5828 | High | 22 | 1 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| TP00923 | 0.5319 | High | 46 | 1 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| TP00986 | 0.7046 | High | 0 | 0 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP00453 | 0.5758 | High | 6 | 1 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP00061 | 0.6887 | High | 0 | 0 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP01620 | 0.6533 | High | 5 | 1 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP00188 | 0.6572 | High | 38 | 3 | Engaged Loyalists | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
| TP02317 | 0.4429 | High | 34 | 2 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| TP01548 | 0.3662 | Medium | 34 | 2 | Premium | No retention offer applies; keep monitoring the account. | `retention_offers_policy.txt` |
| TP01015 | 0.4021 | High | 16 | 2 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| TP00834 | 0.6513 | High | 10 | 2 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP00447 | 0.4435 | High | 1 | 0 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP02113 | 0.7454 | High | 50 | 3 | Engaged Loyalists | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
