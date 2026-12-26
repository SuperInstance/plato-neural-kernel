"""Tests for plato-neural-kernel — trace-to-pair extraction, scoring and export."""
import json

import pytest

from plato_neural_kernel import NeuralKernel, TraceEvent, TrainingPair


@pytest.fixture
def kernel():
    return NeuralKernel()


def event(kind, content):
    return TraceEvent(type=kind, content=content, timestamp=0.0)


def test_extract_pairs_pairs_command_with_response(kernel):
    pairs = kernel.extract_pairs([event("command", "ls -la"), event("response", "total 0")])
    assert len(pairs) == 1
    assert pairs[0].prompt == "ls -la"
    assert pairs[0].completion == "total 0"
    assert pairs[0].source == "extract_pairs:command+response"


def test_state_change_becomes_context(kernel):
    pairs = kernel.extract_pairs([
        event("state_change", "cwd is /tmp"),
        event("command", "ls"),
        event("response", "a b"),
    ])
    assert pairs[0].prompt.startswith("cwd is /tmp")
    assert "ls" in pairs[0].prompt


def test_error_becomes_negative_example(kernel):
    pairs = kernel.extract_pairs([event("error", "boom")])
    assert len(pairs) == 1
    assert pairs[0].prompt == "boom"
    assert pairs[0].completion == ""
    assert pairs[0].source == "extract_pairs:error"


def test_response_without_command_is_framed(kernel):
    pairs = kernel.extract_pairs([event("response", "orphan output")])
    assert len(pairs) == 1
    assert pairs[0].source == "frame_event:response"
    assert pairs[0].completion == "orphan output"


def test_extract_pairs_of_empty_trace(kernel):
    assert kernel.extract_pairs([]) == []


def test_frame_event_command(kernel):
    pair = kernel.frame_event(event("command", "make build"))
    assert pair.prompt == "make build"
    assert pair.completion == ""


def test_frame_event_state_change(kernel):
    pair = kernel.frame_event(event("state_change", "room opened"))
    assert pair.prompt == "State changed: room opened"
    assert pair.completion == "Acknowledged."


def test_frame_event_error(kernel):
    pair = kernel.frame_event(event("error", "bad"))
    assert pair.completion == "ERROR"


def test_frame_event_unknown_type(kernel):
    pair = kernel.frame_event(event("mystery", "???"))
    assert pair.source == "frame_event:unknown:mystery"


def test_score_pair_is_bounded(kernel):
    pair = TrainingPair(prompt="run the test suite", completion="all tests passed", source="x", quality=0.0)
    score = kernel.score_pair(pair)
    assert 0.0 <= score <= 1.0


def test_score_pair_prefers_actionable_content(kernel):
    good = kernel.score_pair(TrainingPair(prompt="run tests", completion="build passed", source="x", quality=0.0))
    bad = kernel.score_pair(TrainingPair(prompt="zzz", completion="qqq", source="x", quality=0.0))
    assert good > bad


def test_dedup_pairs_removes_near_duplicates(kernel):
    pairs = [
        TrainingPair(prompt="run the tests", completion="a", source="s", quality=0.5),
        TrainingPair(prompt="run the tests", completion="b", source="s", quality=0.5),
        TrainingPair(prompt="totally different words here", completion="c", source="s", quality=0.5),
    ]
    deduped = kernel.dedup_pairs(pairs)
    assert len(deduped) == 2


def test_jaccard_similarity(kernel):
    assert kernel._jaccard_similarity("a b c", "a b c") == 1.0
    assert kernel._jaccard_similarity("", "") == 1.0
    assert kernel._jaccard_similarity("a b", "c d") == 0.0


def test_export_jsonl(kernel, tmp_path):
    pairs = [TrainingPair(prompt="p", completion="c", source="s", quality=0.5)]
    path = tmp_path / "out.jsonl"
    kernel.export_jsonl(pairs, str(path))
    record = json.loads(path.read_text().strip())
    assert record == {"prompt": "p", "completion": "c", "source": "s", "quality": 0.5}
