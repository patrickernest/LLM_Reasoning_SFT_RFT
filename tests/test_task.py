from reasoning.task import extract_answer, is_correct, make_dataset, target_text


def test_reference_solutions_verify():
    for p in make_dataset(500, seed=3):
        assert is_correct(target_text(p), p.answer)


def test_extraction():
    assert extract_answer("so <answer> 42 </answer>") == 42
    assert extract_answer("no tag 42") is None
    assert not is_correct("<answer>41</answer>", 42)


def test_deterministic():
    assert [p.question for p in make_dataset(5, 1)] == [p.question for p in make_dataset(5, 1)]
