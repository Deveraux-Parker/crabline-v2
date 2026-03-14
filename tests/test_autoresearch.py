"""Tests for the autoresearch workflow."""

import json
import pytest
from workflows.autoresearch import AutoresearchWorkflow, _parse_val_bpb, _parse_proposals, _select_best_proposal


def test_autoresearch_metadata():
    wf = AutoresearchWorkflow()
    assert wf.name == "autoresearch"
    assert "thinker" in wf.roles
    assert "builder" in wf.roles


def test_parse_val_bpb_equals():
    assert _parse_val_bpb("val_bpb=1.234") == pytest.approx(1.234)


def test_parse_val_bpb_colon():
    assert _parse_val_bpb("val_bpb: 0.999") == pytest.approx(0.999)


def test_parse_val_bpb_last_match():
    assert _parse_val_bpb("val_bpb=1.5\nval_bpb=0.999\ndone") == pytest.approx(0.999)


def test_parse_val_bpb_no_match():
    assert _parse_val_bpb("no metrics here") is None


def test_parse_proposals_json():
    raw = json.dumps({
        "proposals": [
            {"title": "Test", "summary": "Try X", "change_class": "intra_harness",
             "expected_upside": "better", "risk": "low", "patch_hint": "train.py"}
        ]
    })
    proposals = _parse_proposals(raw)
    assert len(proposals) == 1
    assert proposals[0]["title"] == "Test"


def test_parse_proposals_fenced():
    raw = 'Here are my proposals:\n```json\n{"proposals": [{"title": "A"}]}\n```\n'
    proposals = _parse_proposals(raw)
    assert len(proposals) == 1
    assert proposals[0]["title"] == "A"


def test_parse_proposals_empty():
    assert _parse_proposals("no json here") == []


def test_select_best_proposal():
    proposals = [
        {"title": "LR tweak", "summary": "tune lr", "change_class": "intra_harness",
         "expected_upside": "marginal", "risk": "low", "patch_hint": "train.py"},
        {"title": "New arch", "summary": "add skip connections for better gradient flow across deep layers",
         "change_class": "harness_mutation",
         "expected_upside": "significant improvement in training stability", "risk": "medium", "patch_hint": "train.py"},
    ]
    selected = _select_best_proposal(proposals)
    assert selected["title"] == "New arch"
