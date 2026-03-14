from core.state import StateManager


def test_save_and_load(tmp_path):
    sm = StateManager(tmp_path)
    sm.save("experiments", "exp-001", {"val_bpb": 1.23, "kept": True})
    loaded = sm.load("experiments", "exp-001")
    assert loaded == {"val_bpb": 1.23, "kept": True}


def test_load_missing_returns_none(tmp_path):
    sm = StateManager(tmp_path)
    assert sm.load("experiments", "nonexistent") is None


def test_load_corrupt_json_returns_none(tmp_path):
    sm = StateManager(tmp_path)
    cat_dir = tmp_path / "experiments"
    cat_dir.mkdir()
    (cat_dir / "bad.json").write_text("not json{{{")
    assert sm.load("experiments", "bad") is None


def test_list_empty(tmp_path):
    sm = StateManager(tmp_path)
    assert sm.list("experiments") == []


def test_list_returns_all(tmp_path):
    sm = StateManager(tmp_path)
    sm.save("experiments", "a", {"n": 1})
    sm.save("experiments", "b", {"n": 2})
    results = sm.list("experiments")
    assert len(results) == 2


def test_list_with_filter(tmp_path):
    sm = StateManager(tmp_path)
    sm.save("experiments", "a", {"kept": True})
    sm.save("experiments", "b", {"kept": False})
    kept = sm.list("experiments", filter_fn=lambda r: r.get("kept"))
    assert len(kept) == 1
    assert kept[0]["kept"] is True


def test_generate_id_format(tmp_path):
    sm = StateManager(tmp_path)
    id_ = sm.generate_id("exp")
    assert id_.startswith("exp-")
    parts = id_.split("-")
    assert len(parts) >= 3
