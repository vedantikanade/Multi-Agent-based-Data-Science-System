# Skill-guided multi-agent heart survey analysis

This project asks: **Can a small set of 2022 survey responses distinguish people who report having had a heart attack from those who do not?** It is a retrospective classroom classification task, not a prediction of future heart attacks or a clinical tool.

## Source and data

Use `2022/heart_2022_no_nans.csv` from [Kaggle: Indicators of Heart Disease (2022 Update)](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease), derived from the [CDC 2022 BRFSS](https://www.cdc.gov/brfss/annual_data/annual_2022.html). The Kaggle publisher describes the dataset as CC0. Download the CSV from Kaggle and put it at `data/heart_2022_no_nans.csv`; raw data is ignored by Git because the full source is already public and large.

## Run

```bash
uv sync --extra test --python 3.11
uv run python heart_team.py --data data/heart_2022_no_nans.csv --output artifacts
uv run python report.py
uv run python -m pytest -q
```

The run produces `artifacts/results.json` and four figures: [class balance](artifacts/class_balance.png), [development model comparison](artifacts/model_comparison.png), [hold-out precision–recall curve](artifacts/precision_recall_curve.png), and [confusion matrix](artifacts/confusion_matrix.png). `report.py` produces a readable [report](artifacts/report.md) with all four figures. The code reads three reusable `SKILL.md` files and executes four specialized agents with explicit handoffs: data audit, feature review, modeling, and evaluation critic. Each skill has an executable contract in its YAML metadata, which controls target validation, feature selection, or evaluation settings. These agents are deterministic Python components, not autonomous LLMs; the run is reproducible and requires no paid API. Each can reject a bad handoff. The roles and contracts are recorded in the output. The default uses all available rows; `--sample 30000` permits a reproducible stratified quick run.

## Evaluation contract

- Target: `HadHeartAttack` (`Yes` is positive). Never use the target as an input.
- Allowlisted inputs: `AgeCategory`, `Sex`, `BMI`, `SmokerStatus`, `PhysicalActivities`, `SleepHours`, `HadDiabetes`.
- Excluded: `HadAngina`, `HadStroke`, `ChestScan`, and every other unreviewed field. These choices reduce the risk of a model learning a closely related diagnosis or later care.
- Stratified 80/20 development/test split with a fixed seed. The test portion is not used for model selection.
- Three-fold stratified cross-validation on development data. Preprocessing is inside each candidate pipeline. The majority-class baseline uses identical folds.
- Select the model by development average precision, then evaluate once on the hold-out. Report several metrics, not accuracy alone.

The survey has no person identifier in this Kaggle table. Exact full-row repeats are counted and removed before splitting to avoid identical records on both sides; they could still represent different respondents with the same answers. Complete-case data may underrepresent people with unanswered questions. Survey associations do not imply causation. See `artifacts/results.json` for the actual run, including sample size and class prevalence.

## Verified full-data result

The source file had 246,022 rows; nine exact full-row repeats were removed before splitting. Logistic regression won by development average precision (0.172, versus 0.055 for the majority baseline and 0.136 for random forest). On the 49,203-row hold-out, average precision was 0.167, ROC AUC 0.789, recall 0.756, precision 0.121, and accuracy 0.686. The high recall comes with 14,774 false positives; see [the full report](artifacts/report.md) and [confusion matrix](artifacts/confusion_matrix.png). These are survey classification metrics, not evidence of clinical utility.

## Video explanation

[Watch the project walkthrough on YouTube](https://youtu.be/s4YMnZgP3C8).

## References

- Dataset: Kamil Pytlak, [Indicators of Heart Disease (2022 Update)](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease).
- Source survey: [CDC BRFSS 2022 data and documentation](https://www.cdc.gov/brfss/annual_data/annual_2022.html).
- Design inspiration: [AI Data Science Team](https://github.com/business-science/ai-data-science-team) (specialized roles) and [data-science-agent-skills](https://github.com/Emily2040/data-science-agent-skills) (decision contracts). The code and skills here are original and scoped to this experiment.
