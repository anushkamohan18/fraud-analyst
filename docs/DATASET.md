# Dataset card: synthetic payment fraud

**Everything here is synthetic.** It is produced by a program, from assumptions written by the
authors. No real customer, bank, merchant or payment is represented, and bank names are invented.
Results on this data show that a method works on this simulation. They are not evidence of
performance on real payments.

The table and column definitions are in [DATA_CONTRACT.md](DATA_CONTRACT.md).

## Reproduce

```bash
uv run --no-sync python -m data_generation.generate --size sample   # about 2 seconds
uv run --no-sync python -m data_generation.generate --size full     # about 15 seconds
uv run --no-sync python -m data_generation.validate --size full     # prints every figure below
uv run --no-sync pytest tests/test_data_generation.py
```

`data/` is ignored by git, so generate it after cloning. The default seed is 42 (`--seed` changes
it). The same seed gives byte-identical files with the same library versions. Files are written to a
temporary directory and renamed into place. `manifest.json` records the seed and row counts.

## Contents

| Table | sample | full |
|---|---:|---:|
| customers | 455 | 5,764 |
| accounts | 681 | 8,474 |
| devices | 809 | 9,962 |
| merchants | 420 | 2,200 |
| transactions | 30,951 | 403,878 |
| fraud_reports | 274 | 3,297 |
| cases | 232 | 2,770 |

The sample is a separate small population, not a subset of the full data. It uses smaller fraud
groups so that all five types appear.

## How it is generated

1. **Customers** get a segment, home city, spend level, active hours, payment-method preferences,
   favourite merchants, phones, network addresses and trips. These habits last all year.
2. **Legitimate payments** follow those habits and a calendar of Indian festivals and weekends.
3. **Fraud campaigns** use the same payment function and override only what the attacker changes.
   Each campaign has a camouflage level, so some fraud follows the customer's normal habits.
   Amounts, timestamps, IDs and failure reasons are otherwise produced in the same way.
4. **Reports** arrive later, per victim and week, with a delay that depends on the source.
5. **Cases** are written by code that receives only the visible tables, never `ground_truth`.

### Fraud types

| Type | Behaviour | Change over the year |
|---|---|---|
| Account takeover | One to several payments on a victim's account, larger and more resaleable than usual | Moves from new devices to the victim's own device |
| Shared-device ring | New and compromised accounts worked together for 1 to 4 weeks, then dropped | Later rings share networks or e-mail more than devices |
| Card testing | Small payments on several cards, then a large one on some | Declines and becomes slower |
| Mule account | Medium to large payments passing through ordinary-looking accounts, mostly on their own device | Grows steadily |
| Merchant collusion | Inflated sales to a group of accounts at one merchant | First appears in 2026 |

### Legitimate activity that looks suspicious

Families and shops sharing a device, shared office or hostel networks, travel, new phones,
late-night payers, festival spikes, large one-off purchases, bursts of payments, failed payments
with retries, and a small trial payment before a large one.

## Measured properties (full, seed 42)

- **Fraud rate:** 1.31% (sample 1.47%).
- **By type:** account takeover 1,587; shared-device ring 1,057; card testing 974; mule account 959;
  merchant collusion 702.
- **Payment methods:** UPI 63%, card 21%, wallet 10%, netbanking 6%. About 5% of attempts fail.

| Month | Rate | Takeover | Ring | Card testing | Mule | Collusion |
|---|---:|---:|---:|---:|---:|---:|
| 2025-07 | 1.17% | 99 | 109 | 120 | 6 | 0 |
| 2025-08 | 1.31% | 131 | 97 | 151 | 35 | 0 |
| 2025-09 | 1.33% | 109 | 110 | 185 | 25 | 0 |
| 2025-10 | 1.23% | 189 | 128 | 170 | 4 | 0 |
| 2025-11 | 1.27% | 134 | 82 | 72 | 98 | 0 |
| 2025-12 | 1.11% | 111 | 138 | 67 | 71 | 0 |
| 2026-01 | 0.68% | 128 | 37 | 38 | 25 | 0 |
| 2026-02 | 0.89% | 97 | 64 | 34 | 46 | 32 |
| 2026-03 | 1.17% | 133 | 52 | 40 | 125 | 81 |
| 2026-04 | 1.71% | 172 | 78 | 17 | 173 | 147 |
| 2026-05 | 1.78% | 168 | 112 | 23 | 197 | 143 |
| 2026-06 | 1.93% | 116 | 50 | 57 | 154 | 299 |

### Labels

40.7% of fraudulent attempts are never reported. The share ranges from 25% for account takeover to
59% for merchant collusion. 5.0% of reports concern legitimate payments, and 4.1% of reports arrive
after the period ends.

| Days from payment to report | 10% | Median | 90% | 99% |
|---|---:|---:|---:|---:|
| Bank alert | 0.2 | 1.0 | 4.3 | 7.8 |
| Customer report | 0.9 | 2.7 | 9.6 | 40.8 |
| Analyst review | 4.0 | 10.6 | 30.4 | 145.8 |
| Chargeback | 16.0 | 34.0 | 72.6 | 153.8 |
| All | 0.5 | 3.8 | 34.5 | 86.7 |

### Leakage and difficulty

The best single column is `device_id` with ROC-AUC 0.73 (sample 0.78). Categories and IDs were scored
by their true fraud rate in the first nine months and tested on the last three. The next best are
`merchant_id` (0.70), merchant category (0.70) and `email_id` (0.68). `amount_inr` alone gives 0.66.

A small gradient-boosting model was trained on payments before 2026-04-01 and tested on the rest
(1.81% fraud), using only simple customer-habit features from the past:

| Training labels | ROC-AUC | PR-AUC | Precision in top 1% | Recall in top 1% |
|---|---:|---:|---:|---:|
| Reports known at the cut-off | 0.878 | 0.376 | 0.55 | 0.31 |
| Hidden truth (upper reference) | 0.884 | 0.417 | 0.60 | 0.33 |

Recall in the top 1% differs by type with reported labels: card testing 0.70, takeover 0.48, ring
0.46, mule 0.27, collusion 0.07. The generator was adjusted for plausibility, not for any
model or feature family.

### Case notes

Outcomes are 1,196 confirmed, 1,188 cleared and 386 inconclusive. A case is confirmed only if a fraud
report was on file at closure. As a result 8.5% of cleared cases were truly fraud, and 7.2% of
confirmed ones were legitimate. Tests recompute the evidence for every sample case independently,
then check that each amount, date, ID and number in the text matches it.

`typology` is inferred from visible evidence and can disagree with the hidden `fraud_type`. Cleared
cases use `BENIGN_*` or `NO_PATTERN_FOUND`; the others use the five fraud type names or
`UNCLASSIFIED`.

## Using it correctly

- `outcome`, `typology` and `summary` reveal the result of an investigation. When retrieving past
  cases for a payment at time `t`, use only cases with `closed_at < t`.
- Never show the assistant the case for the payment it is explaining.
- Some `reported_at` and `closed_at` values fall after 2026-06-30. This is intended.
- `ground_truth.ring_id` is set only on fraudulent payments, for groups of more than one account.
  Ordinary payments made by ring accounts are labelled legitimate.
- Failed fraudulent attempts count as fraud. They are reported less often and never by chargeback.
- Recent payments have incomplete labels, because reports have not arrived yet.

## Known limitations

- Behaviour is designed, not learned from real data. Rates, delays and tactics are assumptions, not
  published statistics.
- Accounts are not blocked and cards are not replaced after a report, so a victim can continue to
  show fraud when a real bank would have stopped it.
- The data has no incoming payments, balances, refunds or beneficiary accounts. Mule activity is
  therefore visible only from the spending side.
- `device_id` is never null, so in-person card payments are linked to the payer's phone.
- Device, network and e-mail tokens are cleaner than real ones, which helps any linking method.
- There are only a few dozen campaigns per organised type. Monthly rates are uneven, and results for
  one type depend on a small number of groups, especially in the sample. The sample has no card
  testing after March 2026, so it cannot measure that type in a late test window.
- Case notes come from templates. They are varied but more regular than real analyst writing.
- Customer attributes are independent of fraud risk except through behaviour. Do not use the data
  to study fairness or demographic effects.
