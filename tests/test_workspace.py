from core.workspace import prepare_workspace, diff_workspaces, promote_workspace, cleanup_workspace

EXCLUDES = {".git", "__pycache__", ".venv", "state", "crabline", "crabline-v2", "IDEA"}


def test_prepare_workspace(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.py").write_text("x = 1")
    (source / ".git").mkdir()
    (source / ".git" / "HEAD").write_text("ref")

    state_dir = tmp_path / "state"
    ws = prepare_workspace(source, "test-exp", state_dir=state_dir, excludes=EXCLUDES)

    assert ws.exists()
    assert (ws / "train.py").read_text() == "x = 1"
    assert not (ws / ".git").exists()


def test_diff_workspaces(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "a.py").write_text("original")
    (base / "b.py").write_text("keep")

    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "a.py").write_text("modified")
    (candidate / "b.py").write_text("keep")
    (candidate / "c.py").write_text("new")

    diff = diff_workspaces(base, candidate)
    assert "a.py" in diff["modified"]
    assert "c.py" in diff["added"]
    assert "b.py" not in diff["modified"]


def test_promote_workspace(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.py").write_text("original")

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "train.py").write_text("modified")
    (scratch / "new_file.py").write_text("new")

    promote_workspace(scratch, source)
    assert (source / "train.py").read_text() == "modified"
    assert (source / "new_file.py").read_text() == "new"


def test_cleanup_workspace(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "file.txt").write_text("data")
    cleanup_workspace(ws)
    assert not ws.exists()
