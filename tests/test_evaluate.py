import pytest
from evaluate import score_row, summarize


def test_score_row_checks_retrieval_against_expected_file():
    row = score_row(q_type="in_scope", expected_source="056.md",
                    retrieved_files=["058.md", "056.md"], refused=False, correct=True)
    assert row["hit"] is True and row["correct"] is True


def test_out_of_scope_rows_have_no_hit_or_correctness():
    row = score_row(q_type="out_of_scope", expected_source="",
                    retrieved_files=["001.md"], refused=True, correct=None)
    assert row["hit"] is None and row["correct"] is None


def test_summary_over_a_known_set_of_results():
    rows = [
        {"type": "in_scope", "hit": True, "refused": False, "correct": True},
        {"type": "in_scope", "hit": True, "refused": False, "correct": False},
        {"type": "malay", "hit": False, "refused": True, "correct": None},
        {"type": "tricky", "hit": True, "refused": False, "correct": True},
        {"type": "out_of_scope", "hit": None, "refused": True, "correct": None},
        {"type": "out_of_scope", "hit": None, "refused": False, "correct": None},
    ]
    s = summarize(rows)
    assert s["retrieval_hit_rate"] == pytest.approx(3 / 4)
    assert s["answer_correctness"] == pytest.approx(2 / 4)   # a wrong refusal counts as not correct
    assert s["correct_refusals"] == pytest.approx(1 / 2)
    assert s["wrong_refusals"] == pytest.approx(1 / 4)


def test_either_language_version_of_the_page_counts_as_a_hit():
    row = score_row(q_type="malay", expected_source="056.md|057.md",
                    retrieved_files=["057.md"], refused=False, correct=True)
    assert row["hit"] is True


def test_top1_hit_only_when_the_first_chunk_is_from_the_expected_page():
    first = score_row(q_type="in_scope", expected_source="056.md|057.md",
                      retrieved_files=["057.md", "001.md"], refused=False, correct=None)
    later = score_row(q_type="in_scope", expected_source="056.md",
                      retrieved_files=["001.md", "056.md"], refused=False, correct=None)
    assert first["hit_at_1"] is True and later["hit_at_1"] is False


def test_hand_grades_override_the_ai_judge():
    rows = [
        {"type": "in_scope", "hit": True, "refused": False, "correct": False, "correct_human": True},
        {"type": "in_scope", "hit": True, "refused": False, "correct": False, "correct_human": True},
        {"type": "in_scope", "hit": True, "refused": False, "correct": True, "correct_human": None},
    ]
    assert summarize(rows)["answer_correctness"] == pytest.approx(1.0)


def test_faithfulness_counts_answered_questions_only_and_prefers_hand_grades():
    rows = [
        {"type": "in_scope", "hit": True, "refused": False, "correct": True,
         "faithful": False, "faithful_human": True},
        {"type": "in_scope", "hit": True, "refused": False, "correct": True,
         "faithful": True, "faithful_human": False},
        {"type": "in_scope", "hit": True, "refused": True, "correct": None,
         "faithful": None, "faithful_human": None},
    ]
    assert summarize(rows)["faithfulness"] == pytest.approx(1 / 2)


def test_hand_grades_typed_as_words_are_read_correctly():
    rows = [
        {"type": "in_scope", "hit": True, "refused": False, "correct": True, "correct_human": "no"},
        {"type": "in_scope", "hit": True, "refused": False, "correct": False, "correct_human": "YES"},
    ]
    assert summarize(rows)["answer_correctness"] == pytest.approx(1 / 2)
