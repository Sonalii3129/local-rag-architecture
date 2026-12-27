# Reruns and Recovery

## When to rerun
Rerun a load only after the cause of the failure is understood. A second failure with the same error means the problem is in the data or the code, and another attempt will not help.

## How reruns stay safe
Each load deletes the rows for its business date and inserts them again in one transaction. Running the same date twice therefore leaves the same result as running it once.

## Partial failures
If the job dies midway, the transaction rolls back and the target tables are unchanged. The run is marked failed in the job log and can be started again from the beginning.

## Backfills
Backfills covering more than 30 business dates run at the weekend, one date at a time from oldest to newest. They need approval from the platform team because they compete with reporting queries.
