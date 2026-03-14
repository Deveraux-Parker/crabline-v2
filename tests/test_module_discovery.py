from modules import discover_modules, get_module, load_enabled_modules, _reset_registry


def setup_function():
    _reset_registry()


def test_discover_finds_stubs():
    modules = discover_modules()
    names = {m.name for m in modules}
    assert "github_hub" in names
    assert "dashboard" in names
    assert "bootstrap" in names


def test_discover_returns_list():
    modules = discover_modules()
    assert isinstance(modules, list)


def test_get_module_by_name():
    _reset_registry()
    module = get_module("dashboard")
    assert module.name == "dashboard"


def test_get_module_unknown_raises():
    import pytest
    _reset_registry()
    with pytest.raises(ValueError, match="Unknown module"):
        get_module("nonexistent")


def test_load_enabled_modules():
    _reset_registry()
    config = {"modules": ["dashboard"]}
    loaded = load_enabled_modules(config)
    assert len(loaded) == 1
    assert loaded[0].name == "dashboard"


def test_load_no_modules():
    loaded = load_enabled_modules({"modules": []})
    assert loaded == []


def test_load_unknown_module_skipped():
    _reset_registry()
    loaded = load_enabled_modules({"modules": ["nonexistent"]})
    assert loaded == []
