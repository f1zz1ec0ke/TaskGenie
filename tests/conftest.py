"""Shared fixtures for TaskGenie tests."""

from __future__ import annotations

import pytest

from taskgenie.org import current_org


@pytest.fixture(autouse=True)
def clean_agent_registry():
    """Ensure current_org().agents is clean before and after each test."""
    current_org().agents.clear()
    yield
    current_org().agents.clear()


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
