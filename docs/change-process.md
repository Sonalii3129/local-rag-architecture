# Change Process

## Rule changes
New or changed validation rules are run in shadow mode for five business days. In shadow mode a rule logs what it would have rejected but does not reject anything.

## Code review
Every change needs one reviewer who did not write it. Changes to reconciliation logic need a second reviewer from finance systems.

## Release window
Releases go out Tuesday to Thursday before 15:00 Eastern. Nothing is released during the first three business days of a month, when finance is closing the books.

## Rollback
Each release keeps the previous version deployed alongside it for one week. Rolling back means switching the job schedule to the older version, which takes about ten minutes.
