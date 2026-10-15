"""The README makes checkable claims about this repo. Check them.

Three of its statements had drifted far enough to mislead a new user before
they reached any feature: the test count was wrong by 6x, every quickstart
command named a Windows-only interpreter path, and two `NotImplementedError`
stubs were described as shipped architecture.

None of that is the kind of error the physics tests catch, because none of it
is a number the solver produces. It is the same failure shape though — a
confident, plausible, wrong statement that nothing was measuring.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def test_the_readme_quotes_the_real_test_count():
    """A hand-written count goes stale silently and reads as precision.

    Collected rather than hard-coded on both sides: the assertion is that the
    README agrees with what pytest reports today, not that either equals a
    number someone typed.
    """
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q", "--collect-only",
         "--override-ini", "addopts="],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    ).stdout
    match = re.search(r"(\d+) tests collected", out)
    assert match, f"could not read a collection count from pytest:\n{out[-500:]}"
    total = int(match.group(1))

    claimed = re.search(r"(\d[\d,]*) collected tests \((\d[\d,]*) default, (\d+) marked", _readme())
    assert claimed, "README no longer states a test count in the expected form"
    claimed_total = int(claimed.group(1).replace(",", ""))
    claimed_fast = int(claimed.group(2).replace(",", ""))
    claimed_slow = int(claimed.group(3))

    # allow drift of a few tests so a normal fire does not fail the suite it
    # just added to, but not the 6x gap this test was written for
    assert abs(claimed_total - total) <= 15, (
        f"README claims {claimed_total} tests, pytest collects {total}"
    )
    assert claimed_fast + claimed_slow == claimed_total, (
        "the README's fast + slow split does not add up to its own total"
    )


def test_no_quickstart_command_names_a_windows_only_interpreter():
    """`.venv/Scripts/python.exe` fails on macOS and Linux.

    It appeared in 8 places across the README, `api/app.py` and four example
    scripts — every documented entry point to the project.
    """
    offenders = []
    for path in [README, ROOT / "softcad" / "api" / "app.py", *sorted((ROOT / "examples").glob("*.py"))]:
        if not path.exists():
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "Scripts/python.exe" not in line:
                continue
            # the README is allowed to name the path while explaining why it
            # is not used; a runnable command line is not
            if path == README and "Windows-only" in line:
                continue
            offenders.append(f"{path.relative_to(ROOT)}:{i}")
    assert not offenders, f"Windows-only interpreter path in: {offenders}"


@pytest.mark.parametrize(
    "module,symbol",
    [("softcad.sketch.constraints", "ConstraintSolver"),
     ("softcad.mesh.dual_contour", "dual_contour")],
)
def test_stubs_the_readme_names_are_marked_not_built(module: str, symbol: str):
    """If it raises NotImplementedError, the README must say so.

    Both are re-exported from their packages, so they exist and raise rather
    than being absent — which is exactly the shape that reads as shipped.
    """
    import importlib

    obj = getattr(importlib.import_module(module), symbol)
    with pytest.raises(NotImplementedError):
        obj()

    text = _readme()
    assert "**Not built:**" in text or "**Not built**" in text, (
        "README does not mark anything as not built"
    )
    # the stub's own file must be named next to that admission
    tail = module.rsplit(".", 1)[-1]
    assert f"{tail}.py" in text, f"README never names {tail}.py as a stub"


def test_the_stub_raises_by_the_name_the_readme_actually_writes():
    """The README hands the reader `sc.mesh.dual_contour(...)`, not the module path.

    `mesh/__init__.py` re-exported the *module* `dual_contour`, which shadowed
    the function of the same name — so the call the README spells out raised
    `TypeError: 'module' object is not callable` instead of the documented
    `NotImplementedError`. The test above missed it because it reaches the
    stub through `softcad.mesh.dual_contour`, where the module *is* the right
    object; the package attribute is a different lookup and the one the
    README promises.
    """
    import importlib

    import softcad as sc

    assert callable(sc.mesh.dual_contour), (
        "sc.mesh.dual_contour is not callable — the package is re-exporting "
        f"the module ({type(sc.mesh.dual_contour).__name__}), so the README's "
        "own example raises TypeError rather than NotImplementedError"
    )
    with pytest.raises(NotImplementedError):
        sc.mesh.dual_contour()

    # and the module stays importable, so the fix cannot be to delete it
    assert importlib.import_module("softcad.mesh.dual_contour").__name__ == (
        "softcad.mesh.dual_contour"
    )


def test_the_repo_root_carries_no_tetgen_debris():
    """165KB of `_skipped.node`/`_skipped.face` sat at the root for 45 commits.

    Solver debug output written next to the CWD; harmless, and the third-
    largest file in the repo. Now ignored so it cannot come back.
    """
    stray = sorted(p.name for p in ROOT.glob("_skipped.*"))
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "_skipped" in ignored, "_skipped.* is not gitignored, so it will return"
    tracked = subprocess.run(
        ["git", "ls-files", "_skipped.node", "_skipped.face"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip()
    assert not tracked, f"tetgen debris is still tracked: {tracked}"
    # a local, ignored copy is fine — being tracked is the defect
    assert stray == [] or "_skipped" in ignored
