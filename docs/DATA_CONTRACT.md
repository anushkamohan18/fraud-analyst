# Data contract

The interface between `data_generation/` (producer) and `src/fraud_analyst/` (consumer).
All data is **synthetic**. Bank names are fictional; no real person, bank or merchant is represented.

Output: Parquet files in `data/sample/` (about 30k transactions) and `data/full/` (about 400k),
with identical schemas. Period: 2025-07-01 to 2026-06-30, timestamps timezone-naive IST
(`datetime64`). IDs are opaque strings that must not encode fraud status.

## Tables visible to the model and application

**customers**: `customer_id`, `created_at`, `home_city`, `home_state`, `segment`

**accounts**: `account_id`, `customer_id`, `issuer_bank` (fictional), `opened_at`, `account_type`

**devices**: `device_id`, `device_type` (mobile/desktop/tablet), `os`, `first_seen_at`

**merchants**: `merchant_id`, `category`, `city`, `onboarded_at`

**transactions** (sorted by `timestamp`, then `transaction_id`)

| Column | Notes |
|---|---|
| `transaction_id` | unique |
| `timestamp` | when the payment was attempted |
| `customer_id`, `account_id`, `device_id`, `merchant_id` | foreign keys, never null |
| `ip_id`, `email_id` | opaque tokens, never null |
| `card_id` | null unless `payment_method == "CARD"` |
| `amount_inr` | float, > 0 |
| `payment_method` | UPI / CARD / NETBANKING / WALLET |
| `city` | where the payment was made |
| `status` | SUCCESS / FAILED |
| `failure_reason` | null when SUCCESS |

**fraud_reports**: what the business learns, and when. At most one row per transaction.
`transaction_id`, `reported_at` (strictly after the transaction), `source`
(CHARGEBACK / CUSTOMER_REPORT / BANK_ALERT / ANALYST_REVIEW). Some true fraud is never reported,
and a small share of reports concern legitimate payments (friendly fraud or mistakes).

**cases**: historical investigations, for a subset of transactions.
`case_id`, `transaction_id`, `opened_at`, `closed_at`, `outcome`
(CONFIRMED_FRAUD / CLEARED / INCONCLUSIVE), `typology`, `summary` (free text), `is_synthetic` (always true).
`summary` may only state facts true in the other tables as of `closed_at`.

## Evaluation only

**ground_truth**: `transaction_id`, `is_fraud` (0/1), `fraud_type` (null if legitimate),
`ring_id` (null if none). Never used as a feature, in the application, or in case text.

## Rules

1. A feature for a transaction at time `t` may use only transactions before `t`
   and fraud reports with `reported_at < t`.
2. Models train on reported labels known at the training cut-off, not on `ground_truth`.
3. No single raw column or simple rule may separate fraud almost perfectly.
