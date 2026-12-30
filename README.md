<img src="assets/icon.svg" width="64" height="64" alt="">

# Fraud analyst

Detects suspicious payments with machine learning, then helps a human analyst understand why each one was flagged. The model scores, the language model explains, and a person decides.

**[Try the demo](https://anushkamohan18.github.io/fraud-analyst/)** (synthetic data, reports written in advance by Claude Haiku 5.5)

The main system runs on **synthetic** data, because no public dataset has the customer, device, merchant and reporting-date fields it needs. Those results compare methods and don't predict performance on real payments. The modelling approach is also tested on real card fraud.

## Results on real card payments

The public [ULB dataset](https://zenodo.org/records/7395559) has 284,807 payments by European cardholders over two days, 492 of them fraud. The model trains on the first 36 hours and is tested on the last 12.

| Model | PR-AUC | Precision | Recall | Fraud caught | Fraud missed | False alarms | Correctly passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.705 | 72.5% | 69.3% | 79 | 35 | 30 | 92,054 |
| **LightGBM** | 0.791 | 85.3% | 76.3% | 87 | 27 | 15 | 92,069 |

LightGBM's PR-AUC gain is 0.086, 95% interval 0.043 to 0.143. With only 114 frauds in the test hours, precision and recall are uncertain by several points. The bank removed all customer, device and merchant IDs, so this tests the model, the chronological validation and the choice of cutoff. It says nothing about the behaviour, graph or context features.

## Results on synthetic payments

Tested on the last two months. Fraud is 1.9% of these 70,123 payments.

| Model | PR-AUC | Precision | Recall | F1 | Fraud value caught |
|---|---:|---:|---:|---:|---:|
| LightGBM, transaction only | 0.196 | 22.1% | 28.5% | 0.249 | 56.2% |
| + customer behaviour | 0.386 | 31.8% | 46.7% | 0.378 | 70.1% |
| + graph | 0.478 | 31.2% | 55.4% | 0.399 | 75.3% |
| **+ context** (served) | 0.618 | 38.6% | 69.7% | 0.497 | 87.0% |
| XGBoost, same features | 0.614 | 37.6% | 69.2% | 0.488 | 86.7% |

- **Graph features** (who shares devices, IPs and cards) add 0.093 PR-AUC, 95% interval 0.072 to 0.113.
- **Context features** (new devices and IPs, merchant surges, recent fraud reports) add 0.140, interval 0.123 to 0.160.
- **Similar cases:** 65% of retrieved cases share the payment's true fraud type, against 9% for random cases.
- **Speed:** scoring takes about 10 ms, measured in-process on a laptop.

### Confusion matrix by flagging rule

The same model can catch more fraud or raise fewer false alarms. Set `FRAUD_RULE` before training to change the default.

| Rule | Fraud caught | Fraud missed | False alarms | Correctly passed | Precision | Recall | Accuracy | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Balanced** (default) | 906 | 393 | 1,440 | 67,384 | 38.6% | 69.7% | 97.39% | ₹15.8 lakh |
| Precise | 539 | 760 | 122 | 68,702 | 81.5% | 41.5% | 98.74% | ₹44.2 lakh |
| Savings | 524 | 775 | 773 | 68,051 | 40.4% | 40.3% | 97.79% | ₹18.8 lakh |

- **Balanced** flags the likeliest payments, with a cutoff that gave 25 reviews a day on earlier months. It gave 38 a day in the test months.
- **Precise** flags only the clearest cases.
- **Savings** flags a payment when a review should pay for itself. Its cutoff was the cheapest on earlier months, but not in the test months.

**Accuracy is a poor guide here.** Flagging nothing at all would score 98.15%, because fraud is rare. Costs are assumptions, set in `config.py`: ₹60 per review, ₹150 per wrongly flagged customer, and the full amount for missed fraud. With no model, fraud would cost ₹94.0 lakh.

### Check on unseen datasets

The main test months were looked at during development, and an early result prompted the merchant features. The balanced rule was also chosen after seeing test results on the main dataset and dataset A. So the whole pipeline was rerun on two new datasets from the same generator. Dataset B was created only after every choice was final.

| Dataset | PR-AUC | Balanced: precision / recall | Precise: precision / recall |
|---|---:|---:|---:|
| Main dataset (seed 42) | 0.618 | 38.6% / 69.7% | 81.5% / 41.5% |
| Unseen dataset A (seed 90210) | 0.659 | 40.7% / 73.0% | 83.2% / 47.1% |
| Unseen dataset B (seed 31337) | 0.663 | 37.5% / 78.2% | 74.0% / 52.5% |

These share the generator's assumptions, so they show the results aren't luck on one dataset, not that they carry over to real payments.

## Run it

Needs [uv](https://docs.astral.sh/uv/). On macOS, also run `brew install libomp`.

```bash
uv sync
uv run python -m data_generation.generate --size full   # synthetic data
uv run python -m fraud_analyst.train                    # train, compare and save models
uv run python -m fraud_analyst.cases                    # embed case notes, for questions
uv run uvicorn fraud_analyst.api:app                    # http://127.0.0.1:8000
```

Reports are written by Claude if credentials are available, and by a fixed template otherwise:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

| Also available | Command |
|---|---|
| Tests | `uv run pytest` |
| MCP server, read-only | `uv run python -m fraud_analyst.mcp_server` |
| Experiment history | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| Retrieval and latency benchmark | `uv run python -m fraud_analyst.benchmark` |
| Label leakage experiment | `uv run python -m fraud_analyst.leakage` |
| Real card-fraud benchmark, downloads 150 MB | `uv run python -m fraud_analyst.real_data` |
| LLM claim check on 20 reports, billed | `uv run python -m fraud_analyst.benchmark --llm 20` |
| Static demo with template reports | `uv run python -m fraud_analyst.demo --out site` |
| Demo with Claude reports, billed (about $0.70) | `uv run python -m fraud_analyst.demo --claude --out site` |
| Docker, after training | `docker compose up --build` |

There is no login, so keep the app on your own machine.

## How it works

```
payments ─> point-in-time features ─> LightGBM ─> probability ─> review queue
                                          └─> SHAP ─┬─> evidence ─> LLM ─> checks ─> report ─> analyst
past cases ─────────────> FAISS ────────────────────┘
```

**Features use only the past.** `FeatureState` replays payments in order. A payment at time *t* sees only earlier payments and fraud reports received before *t*. Training and live scoring share this code.

**Validation rolls forward.** Four consecutive blocks before the test period are each scored by a model trained only on earlier payments and the reports known at that point.

**Labels arrive late.** A payment made in January may be reported in March. The model trains on reports that had arrived by its build date, leaves out reports that investigators have cleared, and is tested against the hidden truth. Ignoring the delay would raise PR-AUC from 0.61 to a false 0.74.

**Similar cases are matched on reasons.** In version 1, comparing SHAP vectors matched the fraud type 49% of the time on validation payments. Embedding the case text managed 18%, so text search is used only for typed questions.

**Reports are checked twice.** The LLM receives numbered evidence and has no tools. Code withholds a claim that cites missing evidence, uses a figure its evidence lacks, says an action was taken, or declares fraud. A second Claude call then compares the meaning of each claim with the evidence it cites. If that call fails, the report says so.

To test the code checks, correct claims from 200 payments were broken on purpose:

| Mistake | Withheld by code |
|---|---:|
| Missing or invented citation, invented case, declared fraud, claimed action, reversed effect | 100% |
| Changed figure | 99% |
| Figure cited to the wrong evidence | 97% |
| Invented fact with no figures ("the customer has complained before") | **0%** |
| Correct claim (should not be withheld) | 0% |

The second call closes that gap. False claims without new figures were mixed into 30 live drafts (20 reports and 10 answers):

| Planted false claim | Tried | Withheld by the second call |
|---|---:|---:|
| Invented fact | 90 | 90 |
| Past case's fact given to this payment | 18 | 18 |
| Contradicts its evidence | 13 | 13 |

These are for Claude Haiku 5.5, the default model. Of its own 400 claims in those drafts, 13 were withheld. Most had a real fault, such as a detail the cited case does not contain. The rest were correct claims blocked by mistake. An earlier run with Claude Opus 5.6 had 3 of 404 withheld, but costs roughly 30 times as much. Set `FRAUD_LLM_MODEL` to change the model. The checks were tuned on drafts for other payments.

Limits: the 90 invented facts reuse 16 sentences, which are blunter than the mistakes a model is likely to make. The same model writes and reviews, so the two can share a blind spot. No fraud analyst has graded the reports, so each claim is still shown with its evidence.

**Spending is capped.** `artifacts/llm_spend.json` keeps an estimated running total, and calls stop at $25. Change the limit with `FRAUD_LLM_BUDGET`. Set a limit on the API key too, since that one is enforced by Anthropic.

## Publish the demo

GitHub Pages can host the demo as it is: reports are written before publishing, so no API key is needed online. Typed questions need a server to keep the key secret. This version adds one for Vercel:

```bash
uv run python -m fraud_analyst.demo --claude --live --out site
cd site
npx vercel link
npx vercel env add ANTHROPIC_API_KEY production    # paste the key here, never into a file
npx vercel deploy --prod
```

Visitors can only ask about demo payments, in up to 300 characters, five times a minute. Those limits are per running copy of the function, so use a separate key with a small spending limit.

## Layout

| Path | Contents |
|---|---|
| `src/fraud_analyst/` | Features, training, evaluation, reports, API, dashboard, MCP server |
| `data_generation/` | Synthetic data generator |
| `notebooks/01_eda.ipynb` | Exploratory analysis of the training period |
| `docs/DATA_CONTRACT.md` | Table definitions and rules |
| `docs/DATASET.md` | How the data is made, and its limits |
