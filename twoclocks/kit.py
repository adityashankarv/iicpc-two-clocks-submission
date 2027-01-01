"""Read practice inputs supplied separately in the IICPC participant kit."""
from pathlib import Path


def missing_message(path) -> str:
    return (
        f"Missing input file: {path}\n"
        "Copy the public files from the IICPC 'Drafts on Two Clocks' participant kit into data/. "
        "See 'Official kit files' in README.md: public-workloads.json and adapter-canary.json come from the kit; "
        "public-inputs.json is generated with python -m twoclocks.workloads; "
        "public-oracle.json is the Qwen canary supplied separately by the organisers."
    )


def require_file(path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(missing_message(path))
    return path


def read_kit_text(path) -> str:
    return require_file(path).read_text()
