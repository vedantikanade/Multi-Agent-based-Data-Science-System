import pandas as pd
import pytest

from heart_team import DATA_SKILL, FEATURES, TARGET, DataAuditAgent, FeatureReviewAgent, run


def test_end_to_end_and_leakage_gate(tmp_path):
    # Synthetic fixture tests behavior only; it is not assignment evidence.
    rows = []
    for i in range(120):
        rows.append({
            TARGET: "Yes" if i % 5 == 0 else "No",
            "BMI": 20.0 + i % 13,
            "SleepHours": 5.0 + i % 5,
            "AgeCategory": f"Age {30 + (i % 7) * 5} to {34 + (i % 7) * 5}",
            "Sex": "Female" if i % 2 else "Male",
            "SmokerStatus": "Never smoked" if i % 3 else "Current smoker",
            "PhysicalActivities": "Yes" if i % 2 else "No",
            "HadDiabetes": "Yes" if i % 4 == 0 else "No",
            "HadAngina": "Yes" if i % 5 == 0 else "No",
            "ChestScan": "Yes" if i % 5 == 0 else "No",
        })
    path = tmp_path / "fixture.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    result = run(path, tmp_path / "artifacts", sample=0)
    assert result["handoffs"][-1]["decision"] == "go"
    assert result["handoffs"][1]["selected"] == FEATURES
    assert "HadAngina" not in result["handoffs"][1]["selected"]
    assert (tmp_path / "artifacts" / "results.json").is_file()
    assert (tmp_path / "artifacts" / "confusion_matrix.png").is_file()


def test_bad_target_stops_before_modeling(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({TARGET: ["No", "Unknown"], **{c: [1, 2] for c in FEATURES}}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Expected Yes/No"):
        DataAuditAgent().run(path)


def test_review_never_passes_target_or_diagnosis_fields():
    frame = pd.DataFrame({TARGET: ["Yes", "No"], "HadAngina": ["Yes", "No"],
                          **{c: [1, 2] for c in FEATURES}})
    x, _, _ = FeatureReviewAgent().run(frame)
    assert TARGET not in x and "HadAngina" not in x


def test_data_auditor_applies_skill_contract(tmp_path, monkeypatch):
    path = tmp_path / "valid.csv"
    pd.DataFrame({TARGET: ["Yes", "No"], **{c: [1, 2] for c in FEATURES}}).to_csv(path, index=False)
    monkeypatch.setitem(DATA_SKILL["contract"], "labels", ["No", "Maybe"])
    with pytest.raises(ValueError, match="Expected Yes/No"):
        DataAuditAgent().run(path)
