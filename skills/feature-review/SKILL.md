---
name: feature-review
description: Review candidate survey predictors for target leakage, temporal ambiguity, derived labels, and information unavailable at the stated prediction point.
metadata:
  contract:
    numeric: [BMI, SleepHours]
    categorical: [AgeCategory, Sex, SmokerStatus, PhysicalActivities, HadDiabetes]
    forbidden: [HadHeartAttack, HadAngina, HadStroke, ChestScan]
---

# Feature review

Define the prediction question before selecting inputs. Apply the frontmatter allowlist and forbidden list. Reject the target, other direct cardiovascular diagnoses (`HadAngina`, `HadStroke`), `ChestScan`, identifiers, target-derived columns, and unreviewed columns. A high score never overrides this contract. Explain that cross-sectional survey answers do not establish future risk or causality.
