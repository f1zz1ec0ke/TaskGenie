"""Paths an agent names stay inside its folders: nothing is read, written or
listed through a link, a hard link, `..` or a name with a control character
in it -- and a name an agent is given never becomes a path.

Standalone: `python -m tests.test_file_safety`. No model is used.
"""

from __future__ import annotations

import asyncio
import errno
import os
import sys
import tempfile
from pathlib import Path
from typing import ClassVar

from taskgenie.org import current_org
from taskgenie.tools import work
from taskgenie.tools.work import (
    _read_workspace,
    _safe_path,
    _UnsafeOpenError,
    _write_text_safe,
    _write_workspace,
)
from taskgenie.web.server import _list_files
from tests.fakes import ScriptLLM
from tests.helpers import has_symlink_support, install, make_team

# -- which paths are taken ----------------------------------------------------------


def test_safe_path_accepts_valid_child(tmp_path: Path) -> None:
    base = tmp_path / "scratch"
    base.mkdir()
    result = _safe_path(str(base), "subdir/file.txt")
    assert result == (base / "subdir" / "file.txt").resolve()
    print("[safe_path_accepts_valid_child] OK")


def test_safe_path_accepts_base_itself(tmp_path: Path) -> None:
    """An empty rel_path resolves to the base directory itself; this is a
    common idiom and must not be flagged as an escape."""
    base = tmp_path / "scratch"
    base.mkdir()
    result = _safe_path(str(base), ".")
    assert result == base.resolve()
    print("[safe_path_accepts_base_itself] OK")


def test_safe_path_rejects_sibling_with_shared_prefix(tmp_path: Path) -> None:
    """The classic startswith bug: /tmp/scratch-evil shares a prefix with
    /tmp/scratch. The fix must reject it."""
    base = tmp_path / "scratch"
    base.mkdir()
    sibling = tmp_path / "scratch-evil"
    sibling.mkdir()
    (sibling / "secret.txt").write_text("naughty", encoding="utf-8")

    # Attempt to escape via .. into the sibling.
    try:
        _safe_path(str(base), "../scratch-evil/secret.txt")
    except ValueError as e:
        assert "leads outside your scratch dir" in str(e), e
        print("[safe_path_rejects_sibling_with_shared_prefix] OK")
        return
    raise AssertionError("expected ValueError but _safe_path accepted the sibling")


def test_safe_path_rejects_absolute_escape(tmp_path: Path) -> None:
    """Absolute paths outside base should also be rejected. Path('/etc/passwd')
    fully replaces the relative join."""
    base = tmp_path / "scratch"
    base.mkdir()
    try:
        _safe_path(str(base), "/etc/passwd")
    except ValueError:
        print("[safe_path_rejects_absolute_escape] OK")
        return
    raise AssertionError("expected ValueError for absolute path outside base")


def test_safe_path_rejects_nul_byte(tmp_path: Path) -> None:
    """R33: NUL bytes (and other control chars; R68) in paths should be
    rejected upfront rather than surfacing as confusing OSError further
    down the stack."""
    base = tmp_path / "scratch"
    base.mkdir()
    try:
        _safe_path(str(base), "foo\x00bar")
    except ValueError as e:
        assert "control character" in str(e) and "\\x00" in str(e), e
    else:
        raise AssertionError("expected ValueError for NUL byte")

    # Round-three R68: newlines and other control chars are also rejected.
    try:
        _safe_path(str(base), "foo\nbar")
    except ValueError as e:
        assert "control character" in str(e), e
    else:
        raise AssertionError("expected ValueError for newline in path")

    print("[safe_path_rejects_nul_byte] OK")


def test_safe_path_rejects_newline(tmp_path: Path) -> None:
    base = tmp_path / "scratch"
    base.mkdir()
    try:
        _safe_path(str(base), "foo\nbar")
    except ValueError as e:
        assert "control character" in str(e), e
    else:
        raise AssertionError("expected ValueError for newline in path")
    print("[safe_path_rejects_newline] OK")


def test_hired_names_never_become_paths() -> None:
    restore = install(ScriptLLM({}))
    try:
        _ceo, mgr, _dev = make_team()
        root = os.path.realpath(current_org().scratch_root)
        for name in (
            "../../escaped",
            "C:/Windows/abs",
            "/etc/x",
            "Writer: Chapter 1",
            "QA/Tester",
        ):
            out = mgr._tool_hire(name=name, role_type="worker", role_prompt="x")
            assert "agent_id" in out, out
            child = current_org().agents[out["agent_id"]]
            assert child.name == name
            scratch = os.path.realpath(child.scratch_dir)
            assert os.path.dirname(scratch) == root, (name, scratch)
            assert all(ch.isalnum() or ch in "-_" for ch in child.id), child.id
        legacy = work.scratch_for("../../old-session-id", current_org().scratch_root)
        assert os.path.dirname(os.path.realpath(legacy)) == root, legacy
    finally:
        restore()
    print("[hired_names_never_become_paths] OK")


# -- links --------------------------------------------------------------------------


# Symlink TOCTOU -- _safe_path validation + O_NOFOLLOW open refuses to
# follow planted symlinks for both create and overwrite modes.
async def test_write_workspace_refuses_to_follow_planted_symlink(
    tmp_path: Path,
) -> None:
    """Two layers of defense:

    1. `_safe_path`'s .resolve() chases a pre-existing symlink and, if it
       resolves outside `base`, rejects ("... leads outside your scratch dir").
    2. If a symlink is planted AFTER validation passes (the TOCTOU race),
       the actual open call uses O_NOFOLLOW and refuses to follow it.

    Either path is acceptable as long as the sentinel file outside the
    workspace is NOT overwritten. The second-layer behavior is tested
    explicitly below in test_write_text_safe_refuses_symlink_at_leaf.
    """
    if not has_symlink_support():
        print("[symlink_planted] SKIP (no symlink support)")
        return

    base = tmp_path / "ws"
    base.mkdir()
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("OUTSIDE-DO-NOT-OVERWRITE", encoding="utf-8")

    # Plant a symlink at the target path BEFORE the write call.
    target_path = base / "victim.txt"
    os.symlink(str(sentinel), str(target_path))

    class _FakeAgent:
        workspace_dir = str(base)
        scratch_dir = str(base)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    # _safe_path resolves through the existing symlink, target lands
    # outside base, ValueError is the surface. The dispatcher wraps that
    # — for now we accept it propagating out, but verify sentinel
    # survives either way.
    try:
        result = await _write_workspace(
            _FakeAgent(), {"path": "victim.txt", "content": "owned", "mode": "create"}
        )
        # If we got here, _safe_path didn't reject (target was inside
        # base after all) -- but the open must have refused.
        assert "ERROR" in result, result
    except ValueError as e:
        assert "leads outside the workspace" in str(e), e
    assert sentinel.read_text(encoding="utf-8") == "OUTSIDE-DO-NOT-OVERWRITE", (
        f"sentinel was overwritten via symlink! contents={sentinel.read_text()!r}"
    )
    print("[write_workspace_refuses_to_follow_planted_symlink] OK")


async def test_write_text_safe_refuses_symlink_at_leaf(tmp_path: Path) -> None:
    """Direct test of the O_NOFOLLOW guard in _write_text_safe.

    This is the layer that catches a true TOCTOU race -- a symlink
    planted at the leaf path AFTER _safe_path validated it. We simulate
    by planting a symlink at a path within the base (so .resolve() of
    the target leads to /etc/passwd which IS outside, BUT we bypass
    _safe_path here to test the open layer alone).
    """
    if not has_symlink_support():
        print("[write_text_safe_refuses_symlink_at_leaf] SKIP (no symlink support)")
        return

    from taskgenie.tools.work import _write_text_safe

    base = tmp_path / "ws"
    base.mkdir()
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("DO-NOT-TOUCH", encoding="utf-8")

    leaf = base / "leaf.txt"
    os.symlink(str(sentinel), str(leaf))

    for mode in ("create", "overwrite", "append"):
        try:
            _write_text_safe(leaf, base, "boom", mode)
        except (FileExistsError, OSError) as e:
            # Both are acceptable -- create gets EEXIST (the symlink IS
            # a file from open()'s POV); overwrite/append get ELOOP.
            if isinstance(e, OSError) and e.errno not in (errno.ELOOP, errno.EEXIST):
                raise
        else:
            raise AssertionError(
                f"_write_text_safe({mode!r}) wrote through the symlink!"
            )
    assert sentinel.read_text(encoding="utf-8") == "DO-NOT-TOUCH"
    print("[write_text_safe_refuses_symlink_at_leaf] OK")


def test_parent_component_symlink_refused_by_realpath_check(tmp_path: Path) -> None:
    """Simulates the parent-symlink TOCTOU: validate `subdir/file.txt`,
    then plant `subdir -> outside`. The post-open realpath check catches
    the resulting fd being outside the base."""
    if not has_symlink_support():
        print("[parent_component_symlink_refused] SKIP (no symlink support)")
        return

    base = tmp_path / "ws"
    base.mkdir()
    outside = tmp_path / "outside-dir"
    outside.mkdir()

    # Skip if /proc/self/fd is unavailable (non-Linux); the protection
    # there is degraded.
    if not os.path.exists("/proc/self/fd"):
        print("[parent_component_symlink_refused] SKIP (no /proc/self/fd)")
        return

    # Plant subdir as symlink to outside-dir.
    os.symlink(str(outside), str(base / "subdir"))

    # Call `_write_text_safe` directly with a leaf inside the planted-
    # symlink parent. _safe_path would have CAUGHT this in `.resolve()`
    # because the parent symlink exists at validation time; so to truly
    # simulate post-validation TOCTOU we bypass _safe_path and just go
    # straight to the open layer.
    leaf = base / "subdir" / "file.txt"
    try:
        _write_text_safe(leaf, base, "PWN", "create")
    except (_UnsafeOpenError, OSError):
        # Either ELOOP, EMLINK, or our custom error -- all acceptable
        # "I refused to write" outcomes.
        pass
    else:
        raise AssertionError("expected _write_text_safe to refuse parent-symlink path")

    # The sentinel directory should NOT contain a file.txt that we wrote.
    assert not (outside / "file.txt").exists(), (
        "wrote into outside dir via parent symlink!"
    )
    print("[parent_component_symlink_refused_by_realpath_check] OK")


def _has_hardlink_support() -> bool:
    if not hasattr(os, "link"):
        return False
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        with open(src, "w") as f:
            f.write("x")
        try:
            os.link(src, os.path.join(d, "dst"))
            return True
        except (OSError, NotImplementedError):
            return False


# Hardlink protection on writes AND reads.
async def test_hardlink_write_through_refused(tmp_path: Path) -> None:
    if not _has_hardlink_support():
        print("[hardlink_write_through_refused] SKIP (no hardlink support)")
        return

    base = tmp_path / "ws"
    base.mkdir()
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("ORIGINAL", encoding="utf-8")

    # Plant a HARDLINK (not symlink) -- shares inode, fresh dirent.
    target = base / "harmless.md"
    os.link(str(sentinel), str(target))

    class _FakeAgent:
        workspace_dir = str(base)
        scratch_dir = str(base)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    # mode='overwrite' is the dangerous path (mode='create' would EEXIST).
    result = await _write_workspace(
        _FakeAgent(),
        {"path": "harmless.md", "content": "PWNED", "mode": "overwrite"},
    )
    assert "ERROR" in result and "hardlink" in result.lower(), result
    assert sentinel.read_text(encoding="utf-8") == "ORIGINAL", (
        f"sentinel was overwritten through hardlink! got "
        f"{sentinel.read_text(encoding='utf-8')!r}"
    )
    print("[hardlink_write_through_refused] OK")


async def test_hardlink_read_disclosure_refused(tmp_path: Path) -> None:
    if not _has_hardlink_support():
        print("[hardlink_read_disclosure_refused] SKIP (no hardlink support)")
        return

    base = tmp_path / "ws"
    base.mkdir()
    secret = tmp_path / "secret"
    secret.write_text("DO-NOT-READ", encoding="utf-8")

    target = base / "info.md"
    os.link(str(secret), str(target))

    class _FakeAgent:
        workspace_dir = str(base)
        scratch_dir = str(base)
        messages: ClassVar[list] = []
        read_workspace_paths: ClassVar[set] = set()

    result = await _read_workspace(_FakeAgent(), {"path": "info.md"})
    assert "ERROR" in result and "hardlink" in result.lower(), result
    assert "DO-NOT-READ" not in result, (
        f"hardlink target leaked into agent-visible read: {result!r}"
    )
    print("[hardlink_read_disclosure_refused] OK")


def test_links_arent_followed_out_of_the_workspace() -> None:
    base = Path(tempfile.mkdtemp(prefix="tg-ws-"))
    outside = Path(tempfile.mkdtemp(prefix="tg-outside-"))
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    (base / "real.txt").write_text("mine", encoding="utf-8")
    link = base / "linked"
    link.symlink_to(outside, target_is_directory=True)
    try:
        names = [p.name for p in work.walk_files(base)]
        assert names == ["real.txt"], names
        files, _, _ = _list_files(base)
        assert [f["path"] for f in files] == ["real.txt"], files
        import io
        import zipfile

        out = io.BytesIO()
        work.zip_workspace(base, None, out)  # what the export streams
        zipped = zipfile.ZipFile(io.BytesIO(out.getvalue())).namelist()
        assert all("secret" not in n for n in zipped), zipped
        # And of a folder in it (release/) swapped for a link: not followed.
        try:
            work.zip_workspace(base, None, io.BytesIO(), only="linked")
            raise AssertionError("zipped a linked folder")
        except FileNotFoundError:
            pass
    finally:
        link.unlink()
    print("[links_arent_followed_out_of_the_workspace] OK")


def test_concurrent_writes_into_new_folders_stay_inside(tmp_path: Path) -> None:
    """Concurrent writes into folders another write is creating stay
    inside, and none is refused as leading outside (on Windows `resolve()`
    once refused half of them)."""
    import threading

    refused: list[str] = []
    for rnd in range(40):
        start = threading.Barrier(12)

        def write(i: int, rnd: int = rnd, start: threading.Barrier = start) -> None:
            start.wait()
            try:
                p = work._safe_path(str(tmp_path), f"r{rnd}/src/f{i}.py", "workspace")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x", encoding="utf-8")
            except ValueError as e:
                refused.append(str(e))

        threads = [threading.Thread(target=write, args=(i,)) for i in range(12)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    assert not refused, f"{len(refused)} refused, e.g. {refused[0]}"
    # Real escapes are still refused.
    for bad in ("../outside.py", "r0/../../outside.py"):
        try:
            work._safe_path(str(tmp_path), bad, "workspace")
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    print("[concurrent_writes_into_new_folders_stay_inside] OK")


async def _async_tests(root: Path) -> None:
    await test_write_workspace_refuses_to_follow_planted_symlink(
        root / "write-workspace-refuses"
    )
    await test_write_text_safe_refuses_symlink_at_leaf(root / "write-text-safe")
    await test_hardlink_write_through_refused(root / "hardlink-write-through")
    await test_hardlink_read_disclosure_refused(root / "hardlink-read-disclosure")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-file-safety-"))
    for name in (
        "safe-path-accepts",
        "safe-path-accepts-base",
        "safe-path-rejects",
        "safe-path-rejects-absolute",
        "safe-path-rejects-nul",
        "safe-path-rejects-newline",
        "write-workspace-refuses",
        "write-text-safe",
        "parent-component-symlink",
        "hardlink-write-through",
        "hardlink-read-disclosure",
        "race",
    ):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_safe_path_accepts_valid_child(root / "safe-path-accepts")
    test_safe_path_accepts_base_itself(root / "safe-path-accepts-base")
    test_safe_path_rejects_sibling_with_shared_prefix(root / "safe-path-rejects")
    test_safe_path_rejects_absolute_escape(root / "safe-path-rejects-absolute")
    test_safe_path_rejects_nul_byte(root / "safe-path-rejects-nul")
    test_safe_path_rejects_newline(root / "safe-path-rejects-newline")
    test_hired_names_never_become_paths()
    test_parent_component_symlink_refused_by_realpath_check(
        root / "parent-component-symlink"
    )
    test_links_arent_followed_out_of_the_workspace()
    test_concurrent_writes_into_new_folders_stay_inside(root / "race")
    print("All file-safety tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
