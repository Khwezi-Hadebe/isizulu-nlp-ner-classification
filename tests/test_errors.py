from isizulu_nlp.errors import ErrorType, NerExample, analyse

TOKENS = ["uSifiso", "Sibisi", "udlalela", "iChiefs", "eGoli", "namhlanje"]
GOLD = ["B-PER", "I-PER", "O", "B-ORG", "B-LOC", "O"]


def errors_for(predicted: list[str]) -> list[ErrorType]:
    summary = analyse([NerExample(TOKENS, GOLD, predicted)])
    return sorted(e.error_type for e in summary.errors)


def test_perfect_prediction_has_no_errors() -> None:
    summary = analyse([NerExample(TOKENS, GOLD, GOLD)])
    assert summary.errors == []
    assert summary.correct == summary.gold_entities == 3


def test_type_error_keeps_boundaries() -> None:
    assert errors_for(["B-PER", "I-PER", "O", "B-PER", "B-LOC", "O"]) == [ErrorType.TYPE]


def test_boundary_error_keeps_type() -> None:
    assert errors_for(["B-PER", "O", "O", "B-ORG", "B-LOC", "O"]) == [ErrorType.BOUNDARY]


def test_missed_and_spurious() -> None:
    predicted = ["B-PER", "I-PER", "O", "O", "B-LOC", "B-DATE"]
    assert errors_for(predicted) == [ErrorType.MISSED, ErrorType.SPURIOUS]


def test_both_wrong_type_and_boundary() -> None:
    assert errors_for(["B-ORG", "O", "O", "B-ORG", "B-LOC", "O"]) == [ErrorType.BOTH]


def test_recall_split_by_attached_prefix() -> None:
    # Gold entities: uSifiso Sibisi (prefixed), iChiefs (prefixed), eGoli (prefixed).
    tokens = ["uSifiso", "Sibisi", "noThabo", "Durban"]
    gold = ["B-PER", "I-PER", "B-PER", "B-LOC"]
    predicted = ["B-PER", "I-PER", "O", "B-LOC"]
    summary = analyse([NerExample(tokens, gold, predicted)])
    assert summary.gold_prefixed == 2
    assert summary.recall_prefixed == 0.5
    assert summary.recall_bare == 1.0


def test_type_confusions_count_gold_and_predicted_types() -> None:
    summary = analyse([NerExample(TOKENS, GOLD, ["B-PER", "I-PER", "O", "B-PER", "B-ORG", "O"])])
    assert summary.type_confusions() == {("ORG", "PER"): 1, ("LOC", "ORG"): 1}


def test_recall_by_type_separates_prefixed_and_bare_names() -> None:
    tokens = ["uSibisi", "noThabo", "Zuma", "izolo", "ngoMashi"]
    gold = ["B-PER", "B-PER", "B-PER", "B-DATE", "B-DATE"]
    predicted = ["B-PER", "O", "B-PER", "O", "B-DATE"]
    summary = analyse([NerExample(tokens, gold, predicted)])
    assert summary.recall("PER", prefixed=True) == 0.5
    assert summary.recall("PER", prefixed=False) == 1.0
    assert summary.recall("DATE", prefixed=False) == 0.0
    assert summary.recall("DATE") == 0.5
    assert summary.recall() == 0.6
