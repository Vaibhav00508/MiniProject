from unittest import mock

from intellirecourse.llm import ollama_client
from intellirecourse.llm.grounding import parse_numbers, validate_output
from intellirecourse.reports.report import build_markdown, markdown_to_html
from intellirecourse.storage import db

FACTS = {"mode": "loan", "synthetic_data": True, "decision": {"approved": False, "probability_pct": 23.4},
         "best_option": {"probability_pct": 61.2, "actions": ["Increase credit score from 610 to 680",
                                                             "Reduce monthly debt payments from $1,200 to $800"]}}


def test_parse_numbers():
    nums = [n for n, _ in parse_numbers("Score 610, debt $1,200 and 23.4% chance")]
    assert nums == [610, 1200, 23.4]


def test_grounded_output_passes():
    text = "The model estimates a 23.4% approval chance. Raising your credit score from 610 to 680 and cutting debt to $800 gives 61.2%."
    assert validate_output(text, FACTS)["valid"]


def test_invented_number_fails():
    v = validate_output("If you earn $95,000 your chance rises to 88%.", FACTS)
    assert not v["valid"] and "$95,000" in v["unsupported_numbers"]


def test_guarantee_claim_fails_but_disclaimer_ok():
    assert not validate_output("You will be approved after these steps.", FACTS)["valid"]
    assert validate_output("Approval is not guaranteed.", FACTS)["valid"]


def test_explain_falls_back_when_ollama_down():
    with mock.patch.object(ollama_client, "is_available", return_value=(False, [])):
        out = ollama_client.explain(FACTS)
    assert out["source"] == "template"
    assert validate_output(out["text"], FACTS)["valid"]


def test_explain_rejects_hallucination():
    with mock.patch.object(ollama_client, "is_available", return_value=(True, ["m"])), \
         mock.patch.object(ollama_client, "_chat", return_value="You have a 97% chance with $50,000 more income."):
        out = ollama_client.explain(FACTS, model="m")
    assert out["source"] == "template" and out["validation"]["unsupported_numbers"]


def test_explain_accepts_grounded_llm():
    with mock.patch.object(ollama_client, "is_available", return_value=(True, ["m"])), \
         mock.patch.object(ollama_client, "_chat", return_value="The model estimates 23.4%. Following the plan gives about 61.2%."):
        out = ollama_client.explain(FACTS, model="m")
    assert out["source"] == "llm"


def test_sqlite_roundtrip(tmp_path):
    path = tmp_path / "nested" / "t.db"
    aid = db.save_assessment("card", {"credit_score": 700}, {"probability": 0.7, "approved": True, "model_name": "x"}, path=path)
    hist = db.list_assessments("card", path=path)
    assert len(hist) == 1 and hist.iloc[0]["id"] == aid
    assert db.get_assessment(aid, path=path)["applicant"]["credit_score"] == 700
    db.clear_history(path=path)
    assert db.list_assessments(path=path).empty


def test_report_contains_disclaimer():
    from intellirecourse.data.schema import get_schema

    a = get_schema("loan").defaults()
    md = build_markdown(
        "loan", a, {"approved": False, "probability": 0.3, "threshold": 0.5, "model_name": "m", "is_synthetic": True},
        checklist=[{"action": "Reduce debt", "est_months": 3, "tip": "Pay down"}],
        credit={"readiness_score": 70.0, "readiness_grade": "Good", "card_actions": ["Keep utilization low"]},
    )
    assert "SYNTHETIC" in md and "Disclaimer" in md
    assert "Readiness score" in md and "Keep utilization low" in md
    rendered = markdown_to_html(md)
    assert "<table>" in rendered
    assert "<blockquote>" in rendered
    assert "<em>Generated" in rendered
    assert "&#9744;" in rendered
