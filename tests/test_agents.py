"""Tests for agent adapters — command building, event parsing, credentials."""

import json

from agents.claude import ClaudeAdapter
from agents.gemini import GeminiAdapter
from agents.codex import CodexAdapter


# --- Claude ---

def test_claude_build_command_basic():
    a = ClaudeAdapter()
    cmd = a.build_command("hello world")
    assert cmd[0] == "claude"
    assert "-p" in cmd
    assert "hello world" in cmd
    assert "--output-format" in cmd
    assert "--dangerously-skip-permissions" in cmd
    assert "--no-session-persistence" in cmd


def test_claude_build_command_with_model():
    a = ClaudeAdapter()
    cmd = a.build_command("test", model="opus")
    assert "--model" in cmd
    assert "opus" in cmd


def test_claude_build_command_with_system_prompt():
    a = ClaudeAdapter()
    cmd = a.build_command("test", system_prompt="be concise")
    assert "--append-system-prompt" in cmd
    assert "be concise" in cmd


def test_claude_build_command_default_model_omitted():
    a = ClaudeAdapter()
    cmd = a.build_command("test", model="default")
    assert "--model" not in cmd


def test_claude_parse_event_valid_json():
    a = ClaudeAdapter()
    line = json.dumps({"type": "assistant", "content": [{"text": "hi"}]})
    event = a.parse_event(line)
    assert event is not None
    assert event["type"] == "assistant"


def test_claude_parse_event_empty_line():
    a = ClaudeAdapter()
    assert a.parse_event("") is None
    assert a.parse_event("   ") is None


def test_claude_parse_event_non_json():
    a = ClaudeAdapter()
    event = a.parse_event("some raw text output")
    assert event is not None
    assert event["type"] == "raw_text"


def test_claude_extract_text():
    a = ClaudeAdapter()
    events = [
        {"type": "assistant", "content": [{"type": "text", "text": "hello "}]},
        {"type": "assistant", "content": [{"type": "text", "text": "world"}]},
        {"type": "result", "result": "done"},
    ]
    text = a.extract_text(events)
    assert "hello" in text
    assert "world" in text


def test_claude_credential_mounts():
    a = ClaudeAdapter()
    mounts = a.credential_mounts()
    # May or may not find credentials depending on host
    assert isinstance(mounts, list)


def test_claude_container_env():
    a = ClaudeAdapter()
    env = a.container_env()
    assert env.get("CLAUDE_CODE_SKIP_FIRST_RUN") == "1"


# --- Gemini ---

def test_gemini_build_command_basic():
    a = GeminiAdapter()
    cmd = a.build_command("hello")
    assert cmd[0] == "gemini"
    assert "-y" in cmd
    assert "-p" in cmd
    assert "--output-format" in cmd


def test_gemini_system_prompt_folded_into_prompt():
    a = GeminiAdapter()
    cmd = a.build_command("hello", system_prompt="be concise")
    assert "--append-system-prompt" not in cmd
    prompt_idx = cmd.index("-p") + 1
    assert "be concise" in cmd[prompt_idx]


def test_gemini_extract_text():
    a = GeminiAdapter()
    events = [
        {"type": "message", "delta": "hello "},
        {"type": "message", "delta": "world"},
        {"type": "result", "result": "done"},
    ]
    text = a.extract_text(events)
    assert "hello" in text
    assert "world" in text


def test_gemini_parse_event_valid():
    a = GeminiAdapter()
    line = json.dumps({"type": "message", "delta": "hi"})
    event = a.parse_event(line)
    assert event is not None
    assert event["type"] == "message"


def test_gemini_credential_mounts():
    a = GeminiAdapter()
    mounts = a.credential_mounts()
    assert isinstance(mounts, list)


# --- Codex ---

def test_codex_build_command_basic():
    a = CodexAdapter()
    cmd = a.build_command("hello")
    assert cmd[0] == "codex"
    assert cmd[1] == "exec"
    assert "--json" in cmd
    assert "--ephemeral" in cmd
    assert "--skip-git-repo-check" in cmd
    assert "--dangerously-bypass-approvals-and-sandbox" in cmd
    assert cmd[-1] == "hello"


def test_codex_build_command_model():
    a = CodexAdapter()
    cmd = a.build_command("test", model="o3")
    assert "-m" in cmd
    assert "o3" in cmd


def test_codex_extract_text():
    a = CodexAdapter()
    events = [
        {"type": "item.completed", "item": {
            "type": "agent_message",
            "content": [{"type": "text", "text": "hello world"}],
        }},
    ]
    text = a.extract_text(events)
    assert "hello world" in text


def test_codex_prompt_is_positional():
    a = CodexAdapter()
    cmd = a.build_command("fix the bug")
    assert "-p" not in cmd
    assert cmd[-1] == "fix the bug"
