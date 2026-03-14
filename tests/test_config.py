from pathlib import Path
from core.config import load_config


def test_load_defaults(tmp_path):
    defaults = tmp_path / "defaults.yaml"
    defaults.write_text("docker:\n  image: test-image\nroles:\n  thinker: gemini\n")
    cfg = load_config(defaults_path=defaults)
    assert cfg["docker"]["image"] == "test-image"
    assert cfg["roles"]["thinker"] == "gemini"


def test_cli_overrides_merge(tmp_path):
    defaults = tmp_path / "defaults.yaml"
    defaults.write_text("docker:\n  image: test-image\nroles:\n  thinker: gemini\n")
    cfg = load_config(defaults_path=defaults, overrides={"roles": {"thinker": "claude"}})
    assert cfg["roles"]["thinker"] == "claude"
    assert cfg["docker"]["image"] == "test-image"


def test_missing_defaults_returns_empty():
    cfg = load_config(defaults_path=Path("/nonexistent/defaults.yaml"))
    assert isinstance(cfg, dict)
