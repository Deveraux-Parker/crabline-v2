"""Typed data structures for the harness."""

from __future__ import annotations

from typing import TypedDict


class DockerConfig(TypedDict, total=False):
    image: str
    memory_limit: str
    cpus: int | float
    pids_limit: int
    timeout: int


class AutoresearchConfig(TypedDict, total=False):
    source_repo: str
    train_command: str
    time_budget: int
    track_id: str


class CrablineConfig(TypedDict, total=False):
    docker: DockerConfig
    roles: dict[str, str]
    workflow: str
    modules: list[str]
    state_dir: str
    autoresearch: AutoresearchConfig


class CommandResult(TypedDict):
    stdout: str
    stderr: str
    exit_code: int
    duration: float


class WorkspaceDiff(TypedDict):
    added: list[str]
    modified: list[str]
    deleted: list[str]
