# Reconciliation

## Daily balance
After every load, the reconciliation job compares row counts and premium totals between the staging tables and the warehouse. Results are written to the balance log before 06:00 Eastern.

## Tolerance
Row counts must match exactly. Premium totals may differ by up to one dollar per file, which allows for rounding in the older source systems. Any larger gap opens a break.

## Working a break
Start with the balance log to find the entity that is out. Then compare the two sides by policy number using a full outer join, which shows rows missing from either side as well as rows whose amounts disagree.

## Break ageing
A break should be closed within two business days. After five business days it is escalated to the data governance lead.

## Month-end sign-off
The finance controller signs off the month-end balance on the third business day. No restatement is allowed after sign-off without a change ticket.
