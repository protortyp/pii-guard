from pii_guard.redactor import merge_bio_spans


def test_merge_bio_spans_basic():
    text = "Email jane@acme.org or call 415-555-0192."
    id2label = {0: "O", 1: "B-EMAIL", 2: "I-EMAIL", 3: "B-PHONE", 4: "I-PHONE"}
    offsets = [(0, 5), (6, 10), (10, 19), (20, 22), (23, 27), (28, 35), (35, 40)]
    ids = [0, 1, 2, 0, 0, 3, 4]
    scores = [0.99, 0.98, 0.96, 0.99, 0.99, 0.95, 0.97]
    spans = merge_bio_spans(text, ids, scores, offsets, id2label)
    assert [(s.label, s.text, s.start, s.end) for s in spans] == [
        ("EMAIL", "jane@acme.org", 6, 19),
        ("PHONE", "415-555-0192", 28, 40),
    ]


def test_merge_bio_spans_min_score_filter():
    text = "Alice Smith"
    id2label = {0: "O", 1: "B-PERSON", 2: "I-PERSON"}
    spans = merge_bio_spans(text, [1, 2], [0.4, 0.5], [(0, 5), (6, 11)], id2label, min_score=0.6)
    assert spans == []
