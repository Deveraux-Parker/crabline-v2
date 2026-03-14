from workflows import discover_workflows, get_workflow, _reset_registry
import pytest


def setup_function():
    _reset_registry()


def test_discover_returns_list():
    workflows = discover_workflows()
    assert isinstance(workflows, list)


def test_get_workflow_unknown_raises():
    with pytest.raises(ValueError, match="Unknown workflow"):
        get_workflow("nonexistent_workflow_xyz")
