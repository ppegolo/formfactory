"""Build the documentation and push it to the branch that GitHub Pages serves.

    python tools/publish_docs.py [REMOTE]

``REMOTE`` is a git remote of the checkout or a repository address (by default ``origin``). The
build is the strict one of ``docs/src/code/development.md`` and needs the ``docs`` extra; a warning
stops it before anything is pushed. The pages replace the content of the ``gh-pages`` branch in one
commit that names the commit they were built from, so the checkout has to be clean. GitHub Pages
serves the branch once "Deploy from a branch" is set to it in the settings of the repository.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRANCH = "gh-pages"


def git(*args: str, cwd: Path = ROOT) -> str:
    """Run a git command.

    Args:
        *args: The arguments of ``git``.
        cwd: The directory it runs in.

    Returns:
        What it printed, without the surrounding white space.
    """
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def publish(remote: str) -> bool:
    """Build the pages and push them to the ``gh-pages`` branch of a repository.

    Args:
        remote: A git remote of the checkout or a repository address.

    Returns:
        Whether a commit was pushed; ``False`` when the branch already holds these pages.

    Raises:
        SystemExit: The checkout has changes that are not committed.
    """
    if git("status", "--porcelain"):
        raise SystemExit("commit the changes of the checkout first: the pages name their commit")
    known = subprocess.run(
        ["git", "remote", "get-url", remote], cwd=ROOT, capture_output=True, text=True
    )
    url = known.stdout.strip() if known.returncode == 0 else remote
    with tempfile.TemporaryDirectory() as tmp:
        html, site = Path(tmp) / "html", Path(tmp) / "site"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-W",
                "-n",
                "--keep-going",
                "-q",
                "-d",
                str(Path(tmp) / "doctrees"),
                str(ROOT / "docs" / "src"),
                str(html),
            ],
            cwd=ROOT,
            check=True,
        )
        if (
            subprocess.run(
                ["git", "ls-remote", "--exit-code", "--heads", url, BRANCH], capture_output=True
            ).returncode
            == 0
        ):
            git("clone", "-q", "--depth", "1", "--branch", BRANCH, url, str(site))
        else:
            git("init", "-q", "-b", BRANCH, str(site))
        for old in site.iterdir():
            if old.name != ".git":
                shutil.rmtree(old) if old.is_dir() else old.unlink()
        shutil.copytree(html, site, dirs_exist_ok=True)
        (site / ".nojekyll").touch()  # GitHub Pages then serves the folders that start with "_"
        git("add", "-A", cwd=site)
        if not git("status", "--porcelain", cwd=site):
            return False
        git(
            "commit",
            "-q",
            "-m",
            f"Documentation of {git('rev-parse', '--short', 'HEAD')}",
            cwd=site,
        )
        git("push", "-q", url, f"HEAD:{BRANCH}", cwd=site)
    return True


def main() -> None:
    """Run from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "remote",
        nargs="?",
        default="origin",
        help="git remote or repository address (default: origin)",
    )
    remote = parser.parse_args().remote
    print(
        f"pushed the pages to {BRANCH} of {remote}"
        if publish(remote)
        else f"{BRANCH} of {remote} already holds these pages"
    )


if __name__ == "__main__":
    main()
