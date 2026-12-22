"""Shared fixtures for TaskGenie tests."""

from __future__ import annotations

import pytest

from taskgenie.org import current_org


@pytest.fixture(autouse=True)
def clean_agent_registry():
    """Each test starts with no agents, and leaves the default org's folders as
    they were: one that set them (many do) had a later test's CEO working in
    its workspace, and refused for the files it found there. And not paused:
    every later test's agents held, each until its time ran out."""
    org = current_org()
    roots = org.scratch_root, org.workspace_root
    org.agents.clear()
    yield
    org.agents.clear()
    org.scratch_root, org.workspace_root = roots
    org.holding = False


@pytest.fixture
def tmp_workspace(tmp_path):
    """Provide a temporary workspace directory."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    current_org().workspace_root = str(workspace)
    yield workspace
    current_org().workspace_root = None


@pytest.fixture
def tmp_scratch(tmp_path):
    """Provide a temporary scratch directory."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    current_org().scratch_root = str(scratch)
    yield scratch
    current_org().scratch_root = None
