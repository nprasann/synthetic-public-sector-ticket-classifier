import pytest

from ticket_classifier.compare_baselines import main, summarize
from ticket_classifier.rules_baseline import MANUAL_REVIEW, classify_rules


def test_rules_handle_case_and_word_boundaries():
    assert classify_rules("Please ENROLL the group.").label == "training_request"
    assert classify_rules("Preregistered participants").label == MANUAL_REVIEW


def test_conflicting_phrases_request_review():
    result = classify_rules("I can sign in but the folder says permission denied.")
    assert result.label == MANUAL_REVIEW
    assert result.reason == "conflicting_categories"


def test_unknown_wording_requests_review():
    assert classify_rules("Please help with this request.").reason == "no_phrase_matched"


def test_abstentions_are_counted_as_misses():
    metrics = summarize(["login_issue", "document_access"], ["login_issue", MANUAL_REVIEW])
    assert metrics["accuracy"] == .5
    assert metrics["coverage"] == .5
    assert metrics["accuracy_when_answered"] == 1
    assert metrics["manual_review"] == 1
    assert metrics["confusion_matrix"][5][6] == 1


def test_all_abstentions_have_no_conditional_accuracy():
    assert summarize(["login_issue"], [MANUAL_REVIEW])["accuracy_when_answered"] is None


def test_empty_file_rejected_before_loading_model(tmp_path):
    data = tmp_path / "empty.jsonl"
    data.write_text("")
    with pytest.raises(SystemExit):
        main(["--test", str(data), "--model-dir", str(tmp_path), "--output-dir", str(tmp_path / "results")])
