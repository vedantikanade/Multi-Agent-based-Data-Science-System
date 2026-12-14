---
name: data-audit
description: Audit a tabular classification dataset before splitting or modeling, checking target meaning, provenance, columns, missingness, duplicates, and class balance.
metadata:
  contract:
    target: HadHeartAttack
    labels: ["No", "Yes"]
    reject_missing_target: true
---

# Data audit

Inspect the raw table without fitting transformations. Identify the target and unit of observation. Report row count, column names, target counts, missingness, and exact duplicate count. Do not silently discard rows or infer that identical survey responses are the same person. Apply the frontmatter contract to reject invalid targets. State the source and limitations of the sample.
