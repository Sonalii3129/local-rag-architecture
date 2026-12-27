# Validation Rules

## Severity levels
Rules have one of two severities. A blocking rule rejects the row. A warning lets the row load but adds it to the morning exception report.

## Required fields
Policy number, effective date and premium amount must be present. A missing value in any of these is blocking. A missing agent code is only a warning.

## Date checks
The effective date must fall on or before the termination date. Dates before 1 January 1950 are treated as placeholder values and rejected.

## Amount checks
Premium amounts are stored with two decimal places and cannot be negative. Refunds arrive in a separate extract, so a negative premium means the source system mixed the two.

## Reject threshold
If more than 2 percent of the rows in a file fail a blocking rule, the load stops and nothing from that file is committed. Below that level, the good rows load and the failed rows go to the reject table.
