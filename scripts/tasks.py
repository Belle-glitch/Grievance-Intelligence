"""Run the Make targets directly on hosts without GNU Make."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
LOCAL_NPM = ROOT / ".tools/npm/bin/npm-cli.js"
FUTURE_TARGETS = {f"test-phase{phase}": phase for phase in range(6, 11)}
MIGRATION = ["-m", "alembic", "-c", "backend/alembic.ini", "upgrade", "head"]
API_SERVER = ["-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000"]
HYGIENE_EVAL = ["-X", "utf8", "-m", "backend.eval.text_hygiene"]
NLP_EVAL = ["-X", "utf8", "-m", "backend.eval.classification"]
LINKING_EVAL = ["-X", "utf8", "-m", "backend.eval.linking"]
ANALYTICS_EVAL = ["-X", "utf8", "-m", "backend.eval.analytics"]


def npm_command() -> list[str]:
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm:
        return [npm, "--no-update-notifier"]
    node = shutil.which("node")
    if node and LOCAL_NPM.is_file():
        return [node, str(LOCAL_NPM), "--no-update-notifier"]
    raise RuntimeError("Install Node.js with npm, or run the network setup with Node.js on PATH.")


def run(command: list[str], *, cwd: Path = ROOT) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def demo(python: str, npm: list[str]) -> int:
    run([python, *MIGRATION])
    with subprocess.Popen([python, *API_SERVER], cwd=ROOT) as api:
        try:
            deadline = monotonic() + 25
            local = build_opener(ProxyHandler({}))
            while api.poll() is None and monotonic() < deadline:
                try:
                    with local.open("http://127.0.0.1:8000/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    sleep(0.2)
            else:
                raise RuntimeError("The dashboard API did not start on port 8000.")
            run([*npm, "run", "dev"], cwd=FRONTEND)
        finally:
            if api.poll() is None:
                api.terminate()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        choices=[
            "setup",
            "test",
            "test-phase0",
            "test-phase1",
            "test-phase2",
            "test-phase3",
            "test-phase4",
            "test-phase5",
            "data-small",
            "data",
            "eval-hygiene",
            "eval-nlp",
            "eval-analytics",
            "models",
            "api",
            "web",
            "demo",
            "lint",
            *FUTURE_TARGETS,
        ],
    )
    target = parser.parse_args().target
    if target in FUTURE_TARGETS:
        print(f"Skipped {target}: scheduled for Phase {FUTURE_TARGETS[target]}.")
        return 0
    if target == "setup":
        run([sys.executable, str(ROOT / "scripts/setup_network.py")])
        return 0
    if target == "models":
        run([sys.executable, str(ROOT / "scripts/setup_network.py"), "--models"])
        return 0
    if target == "web":
        run([*npm_command(), "run", "dev"], cwd=FRONTEND)
        return 0
    if not VENV_PYTHON.is_file():
        raise RuntimeError("Run setup first to create the Python virtual environment.")
    python = str(VENV_PYTHON)
    if target == "data-small":
        run([python, "-X", "utf8", "-m", "backend.datagen", "--size", "small", "--sample", "15"])
    elif target == "data":
        run([python, "-X", "utf8", "-m", "backend.datagen", "--size", "full"])
    elif target in {"test-phase1", "test-phase2", "test-phase3", "test-phase4", "test-phase5"}:
        prefix = {
            "test-phase1": "datagen",
            "test-phase2": "nlp",
            "test-phase3": "classification",
            "test-phase4": "linking",
            "test-phase5": "analytics",
        }[target]
        phase_tests = sorted(ROOT.glob(f"backend/tests/test_{prefix}_*.py"))
        run([python, "-m", "pytest", *(str(test.relative_to(ROOT)) for test in phase_tests)])
        if target == "test-phase2":
            run([python, *HYGIENE_EVAL])
        if target == "test-phase3":
            run([python, *NLP_EVAL, "--check"])
        if target == "test-phase4":
            run([python, *LINKING_EVAL, "--check"])
        if target == "test-phase5":
            run([python, *ANALYTICS_EVAL, "--check"])
    elif target == "eval-hygiene":
        run([python, *HYGIENE_EVAL])
    elif target == "eval-nlp":
        run([python, *LINKING_EVAL, "--ensure-taxonomy"])
    elif target == "eval-analytics":
        run([python, *ANALYTICS_EVAL])
    elif target in {"test", "test-phase0"}:
        selection = (
            ["backend/tests/test_health.py", "backend/tests/test_schema.py"]
            if target == "test-phase0"
            else []
        )
        run([python, "-m", "pytest", *selection])
        run([*npm_command(), "run", "build"], cwd=FRONTEND)
    elif target == "api":
        run([python, *MIGRATION])
        run([python, *API_SERVER])
    elif target == "demo":
        return demo(python, npm_command())
    elif target == "lint":
        run([python, "-m", "ruff", "check", "."])
        run([*npm_command(), "run", "typecheck"], cwd=FRONTEND)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
