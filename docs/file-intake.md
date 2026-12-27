# File Intake

## Delivery window
Source systems deliver their nightly extracts to the landing folder between 01:00 and 03:30 Eastern. A file that arrives after 03:30 is held for the next night's load unless the on-call analyst approves a late run.

## File naming
Every extract is named `system_entity_YYYYMMDD.csv`, using the business date rather than the delivery date. Files that do not match this pattern are moved to quarantine and are never renamed by hand.

## Control file
Each extract comes with a control file that states the row count and the sum of the amount column. The loader compares both values with what it actually read. If either one differs, the whole extract is rejected.

## Duplicate deliveries
The loader stores a SHA-256 checksum for each file it accepts. If the same checksum arrives again, the second copy is ignored and a notice is logged. A corrected file has a different checksum and replaces the earlier version for that business date.
