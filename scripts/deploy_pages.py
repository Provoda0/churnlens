"""Build and publish the static ChurnLens demo to the gh-pages branch.

Usage:
    python scripts/deploy_pages.py
    python scripts/deploy_pages.py --skip-build --remote https://github.com/Provoda0/churnlens.git

Requirements: git with push access to the repository and Python dependencies for
the static build. The main working tree is not modified; a temporary orphan-like
repository is created from the built site/ folder and force-pushed to gh-pages.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_static import DEFAULT_OUTPUT, build_static_site  # noqa: E402

DEFAULT_REMOTE = "https://github.com/Provoda0/churnlens.git"


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip()


def _identity() -> tuple[str, str]:
    name = _git(PROJECT_ROOT, "config", "user.name") or "Provoda0"
    email = _git(PROJECT_ROOT, "config", "user.email") or "Provoda0@users.noreply.github.com"
    return name, email


def deploy_pages(
    *,
    site_dir: Path = DEFAULT_OUTPUT,
    remote: str = DEFAULT_REMOTE,
    skip_build: bool = False,
    branch: str = "gh-pages",
) -> None:
    site_dir = site_dir.resolve()
    if not skip_build:
        summary = build_static_site(site_dir)
        print(f"Built {summary['files']} files ({summary['bytes'] / 1024:.0f} KB) in {site_dir}")
    elif not (site_dir / "index.html").is_file():
        raise RuntimeError(f"No built site at {site_dir}. Run scripts/build_static.py first.")

    name, email = _identity()
    temp_root = Path(tempfile.mkdtemp(prefix="churnlens-pages-"))
    try:
        shutil.copytree(site_dir, temp_root / "site", dirs_exist_ok=True)
        work = temp_root / "site"
        _git(work, "init", "-b", branch)
        _git(work, "config", "user.name", name)
        _git(work, "config", "user.email", email)
        _git(work, "add", "-A")
        _git(work, "commit", "-m", "Deploy ChurnLens static demo to GitHub Pages")
        _git(work, "remote", "add", "origin", remote)
        print(f"Pushing {branch} to {remote} ...")
        push = subprocess.run(
            ["git", "push", "--force", "origin", f"{branch}:{branch}"],
            cwd=str(work),
            text=True,
            capture_output=True,
        )
        if push.returncode != 0:
            message = (push.stderr or push.stdout).strip()
            raise RuntimeError(
                "git push failed. Make sure git credentials can push to the repository.\n" + message
            )
        print(f"Published {branch}. Site URL: https://provoda0.github.io/churnlens/")
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-build", action="store_true", help="Reuse the existing site/ directory")
    parser.add_argument("--remote", default=DEFAULT_REMOTE, help="Git remote URL")
    parser.add_argument("--branch", default="gh-pages", help="Target branch (default: gh-pages)")
    args = parser.parse_args()
    deploy_pages(skip_build=args.skip_build, remote=args.remote, branch=args.branch)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - CLI convenience
        print(f"Pages deployment failed: {exc}", file=sys.stderr)
        raise
