# Heart survey classification: verified run

## Question and provenance

Can seven concurrent survey fields distinguish respondents who reported having had a heart attack? This is retrospective classification, not future risk prediction.

Source: https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease (`heart_2022_no_nans.csv`).
File SHA-256: `f5eddf47d85170f2f7bc3ba523c275d705ddf22518f95d50aa33ddcfd786a94f`.
Rows: 246,022; Yes: 13,435; No: 232,587; exact full-row duplicates: 9 (removed before splitting).
Analysis rows: 246,013.
Selected inputs: BMI, SleepHours, AgeCategory, Sex, SmokerStatus, PhysicalActivities, HadDiabetes.
Missing entries in selected inputs and target: 0.

## Evaluation design

Stratified 80/20 split, seed 42: 196,810 development and 49,203 hold-out rows. Positive prevalence: 5.46% in hold-out.
Three-fold stratified cross-validation used development rows only. Imputation, scaling, and encoding were fitted inside every model pipeline. The winner was selected by development average precision.

## Development comparison (cross-validation mean)

| Model | Average precision | ROC AUC | Accuracy | Recall | Precision | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| majority baseline | 0.055 | 0.500 | 0.945 | 0.000 | 0.000 | 0.500 |
| logistic regression | 0.172 | 0.791 | 0.686 | 0.766 | 0.122 | 0.723 |
| random forest | 0.136 | 0.751 | 0.844 | 0.390 | 0.148 | 0.631 |

Selected model: **logistic regression**. The majority baseline has zero recall, showing why its high accuracy is not sufficient.

## Final hold-out (excluded from model selection)

accuracy: **0.686**, average precision: **0.167**, roc auc: **0.789**, balanced accuracy: **0.719**, precision: **0.121**, recall: **0.756**, f1: **0.208**.
Confusion matrix, actual No/Yes by predicted No/Yes: [[31,742, 14,774], [655, 2,032]].
The selected model catches many respondents who report a prior heart attack, but many positive predictions are false positives. A positive prediction is not a diagnosis.

## Agent decisions and limits

The data auditor, feature reviewer, modeler, and evaluation critic all returned `go`. The critic checked disjoint row indices, the feature allowlist, pipeline-contained preprocessing, development-only selection, and one hold-out scoring step.
- Retrospective, self-reported outcome; not future risk or clinical diagnosis.
- Complete-case Kaggle file may introduce selection bias.
- Survey weights are not applied; metrics describe this sample, not population prevalence.
- No respondent identifier is present, so person-level independence cannot be verified.
- One random hold-out does not measure performance in another population or year.
- The program was rerun during implementation to fix code and duplicate handling; no model or hyperparameter choice was made from hold-out scores.

## Figures

![Source class balance](class_balance.png)
![Development model comparison](model_comparison.png)
![Hold-out precision–recall curve](precision_recall_curve.png)
![Hold-out confusion matrix](confusion_matrix.png)
