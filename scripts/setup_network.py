"""Install development dependencies. This is the network entry point."""

import argparse
import io
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import venv

from tasks import FRONTEND, LOCAL_NPM, MIGRATION, ROOT, VENV, VENV_PYTHON, npm_command, run

NPM_RELEASE = "11.6.2"


def ensure_npm() -> list[str]:
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Install Node.js 22.12+ and put it on PATH before running setup.")
    try:
        return npm_command()
    except RuntimeError:
        # A bare Node runtime can use the same official npm CLI locally.
        url = f"https://registry.npmjs.org/npm/-/npm-{NPM_RELEASE}.tgz"
        with urllib.request.urlopen(url, timeout=30) as response:
            archive = response.read()
        destination = LOCAL_NPM.parents[1]
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
            for member in package.getmembers():
                if member.name.startswith("package/"):
                    member.name = member.name.removeprefix("package/")
                    package.extract(member, destination, filter="data")
        return npm_command()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock-frontend", action="store_true", help="Regenerate the npm lockfile.")
    mode.add_argument(
        "--backend-only", action="store_true", help="Install Python dependencies only."
    )
    mode.add_argument(
        "--models", action="store_true", help="Install the CPU embedding runtime and weights."
    )
    parser.add_argument(
        "--model", action="append", default=[], help="Download only this model alias."
    )
    args = parser.parse_args()
    if args.model and not args.models:
        parser.error("--model requires --models")
    if args.lock_frontend:
        run(
            [
                *ensure_npm(),
                "install",
                "--package-lock-only",
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
            ],
            cwd=FRONTEND,
        )
        return
    if (args.backend_only or args.models) and sys.prefix != sys.base_prefix:
        python = sys.executable
    else:
        if not VENV_PYTHON.is_file():
            venv.EnvBuilder(with_pip=True).create(VENV)
        python = str(VENV_PYTHON)
    run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-r",
            "backend/requirements.txt",
        ]
    )
    if args.models:
        run(
            [
                python,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
                "torch==2.10.0",
            ]
        )
        run(
            [
                python,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-r",
                "backend/requirements-models.txt",
            ]
        )
        selected = [item for key in args.model for item in ("--model", key)]
        run([python, "-X", "utf8", "-m", "backend.nlp.embeddings", "download", *selected])
        return
    if args.backend_only:
        return
    run([*ensure_npm(), "ci", "--no-audit", "--no-fund"], cwd=FRONTEND)
    run([python, *MIGRATION])


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (RuntimeError, OSError) as error:
        sys.exit(f"Setup failed in {ROOT}: {error}")
