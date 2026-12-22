"""Exports: the zip of a session's workspace holds the workspace's files and
nothing a link points at, whatever their names are.

Standalone: `python -m tests.test_exports`. No model is used.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import zipfile
from pathlib import Path

from taskgenie.runner import export_project
from taskgenie.session import Session
from taskgenie.tools import work
from tests.helpers import isolated


def _make_link(link: Path, target: Path) -> bool:
    link.symlink_to(target, target_is_directory=True)
    return True


def test_export_doesnt_follow_links(tmp_path: Path) -> None:
    with isolated(tmp_path):
        session = Session.create("export links")
        outside = Path(tempfile.mkdtemp(prefix="tg-outside-"))
        (outside / "secret.txt").write_text("secret", encoding="utf-8")
        (session.project_dir / "app.py").write_text("print(1)", encoding="utf-8")
        link = session.project_dir / "linked"
        if not _make_link(link, outside):
            print("[export_doesnt_follow_links] skipped (can't make a link)")
            return
        try:
            names = zipfile.ZipFile(export_project(session)).namelist()
            assert any(n.endswith("app.py") for n in names) and not any(
                "secret" in n for n in names
            ), names
        finally:
            link.unlink()
    print("[export_doesnt_follow_links] OK")


def test_export_skips_hardlinks(tmp_path: Path) -> None:
    base = tmp_path / "ws"
    base.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (base / "app.py").write_text("print(1)", encoding="utf-8")
    try:
        os.link(outside, base / "notes.txt")
    except OSError:
        print("[export_skips_hardlinks] skipped (no hardlinks here)")
        return
    import io
    import zipfile

    out = io.BytesIO()
    work.zip_workspace(base, 10_000_000, out)
    names = zipfile.ZipFile(io.BytesIO(out.getvalue())).namelist()
    # (What was left out is listed in the zip.)
    assert names == ["ws/app.py", "ws/TASKGENIE_SKIPPED.txt"], names
    print("[export_skips_hardlinks] OK")


def test_export_reads_through_the_checks(tmp_path: Path) -> None:
    """Export checked a file, then reopened it by name: one swapped for a
    link in between went into the zip (a host secret, say). Each file is now
    opened like an agent's read -- a link, hardlink or pipe stays out."""
    base = tmp_path / "proj"
    base.mkdir()
    (base / "ok.txt").write_text("fine", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("ssh key", encoding="utf-8")
    made_link = False
    try:
        (base / "notes.txt").symlink_to(outside)
        made_link = True
    except OSError:
        pass  # (Windows without the right to make links)
    if hasattr(os, "mkfifo"):
        os.mkfifo(base / "pipe.txt")
    saved = work.is_link
    work.is_link = lambda _path: False  # as if the walk saw it before the swap
    try:
        out = io.BytesIO()
        work.zip_workspace(base, 10_000_000, out)  # no hang on the pipe
    finally:
        work.is_link = saved
    names = zipfile.ZipFile(io.BytesIO(out.getvalue())).namelist()
    # (What was left out is listed in the zip.)
    assert names == ["proj/ok.txt", "proj/TASKGENIE_SKIPPED.txt"], names
    print(
        f"[export_reads_through_the_checks] OK{'' if made_link else ' (no link made here)'}"
    )


def test_exports_and_listings() -> None:
    from taskgenie.web.server import _list_files

    base = Path(tempfile.mkdtemp()) / "proj"
    (base / "src").mkdir(parents=True)
    (base / "src" / "app.py").write_text("print(1)")
    (base / "node_modules" / "left-pad").mkdir(parents=True)
    (base / "node_modules" / "left-pad" / "index.js").write_text("x")
    (base / "future.bin").write_text("from 2200")
    os.utime(base / "future.bin", (7258118400, 7258118400))
    os.link(base / "src" / "app.py", base / "hard.py")
    out = io.BytesIO()
    work.zip_workspace(base, 10**8, out)
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        note = zf.read(f"proj/{work.SKIPPED_NOTE}").decode()
    assert "proj/future.bin" in names, "a file dated 2200 broke the export"
    assert not any("node_modules" in n for n in names[:-1]) and "node_modules/" in note
    # (Both names of a hardlinked file have two links: both left out, said.)
    assert "hard.py" in note and "src/app.py" in note, note
    files, _truncated, skipped = _list_files(base)
    paths = {f["path"]: f for f in files}
    assert "src/app.py" in paths and not any(
        p.startswith("node_modules") for p in paths
    )
    assert skipped == ["node_modules/"] and paths["hard.py"]["hardlink"], (
        skipped,
        paths,
    )
    print("[exports_and_listings] OK")


def test_names_that_arent_utf8(tmp_path: Path) -> None:
    """A file name that isn't UTF-8 (an unzipped latin-1 archive) froze the
    web UI (encodeURIComponent threw in a render) and failed the export as
    "413 Request Entity Too Large"."""
    import io
    import os
    import zipfile

    from taskgenie.tools.work import ExportTooLarge, zip_workspace
    from taskgenie.web.server import _list_files

    base = tmp_path / "proj"
    base.mkdir(parents=True)
    os.close(
        os.open(os.fsencode(base) + b"/caf\xe9.txt", os.O_CREAT | os.O_WRONLY, 0o644)
    )
    (base / "ok.txt").write_text("x")
    files, _cap, _skipped = _list_files(base)
    names = {f["path"]: f.get("bad_name", False) for f in files}
    assert names == {"caf\ufffd.txt": True, "ok.txt": False}, names
    out = io.BytesIO()
    zip_workspace(base, 10_000_000, out)
    assert (
        f"{base.name}/caf\ufffd.txt"
        in zipfile.ZipFile(io.BytesIO(out.getvalue())).namelist()
    )
    (base / "big.bin").write_bytes(b"x" * 5000)
    try:
        zip_workspace(base, 1000, io.BytesIO())
        raise AssertionError("no size limit")
    except ExportTooLarge:
        pass
    print("[names_that_arent_utf8] OK")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-exports-"))
    for name in ("export", "hardlink", "export-reads-through", "names"):
        (root / name).mkdir()
    test_export_doesnt_follow_links(root / "export")
    test_export_skips_hardlinks(root / "hardlink")
    test_export_reads_through_the_checks(root / "export-reads-through")
    test_exports_and_listings()
    test_names_that_arent_utf8(root / "names")
    print("All export tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
