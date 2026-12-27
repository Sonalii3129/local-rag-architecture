# Reject Handling

## Reject table
Failed rows are stored in `stg_reject` with the original record, the rule that failed and the load ID. Nothing is corrected in place.

## Ownership
The team that owns the source system fixes rejected rows at the source and resends them. The data team does not edit values, even when the right answer looks obvious.

## Retention
Rows stay in the reject table for 90 days. Quarantined files are kept for 30 days and then deleted.

## Exception report
The exception report is emailed at 07:00 Eastern to each source owner. It lists new rejects and warnings from the last load, grouped by rule.
