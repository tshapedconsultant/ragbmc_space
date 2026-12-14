"""Line-coverage gates for canvas validation, grounding, and access control.

85% is the measured application surface in ``GENERAL``. Retrieval and the
external audit sinks stay out of that average, and each has its own floor so
a drop is a CI failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

GENERAL_MIN = 85.0
GENERAL = {
    "api.py",
    "audit_store.py",
    "bmc_parser.py",
    "bmc_validator.py",
    "context_builder.py",
    "evidence_pack.py",
    "security.py",
}
CRITICAL = {
    "bmc_validator.py": 90.0,
    "context_builder.py": 90.0,
    "evidence_pack.py": 90.0,
    "audit_store.py": 90.0,
    "security.py": 90.0,
    "rag_service.py": 80.0,
    "audit_anchor.py": 90.0,
}


def _base(name: str) -> str:
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def main() -> int:
    report = json.loads(Path("coverage.json").read_text(encoding="utf-8"))
    files = {_base(name): info for name, info in report["files"].items()}
    failed = False
    statements = 0
    missing = 0
    for name in sorted(GENERAL):
        info = files.get(name)
        if info is None:
            print(f"missing coverage entry for {name}")
            failed = True
            continue
        summary = info["summary"]
        statements += int(summary["num_statements"])
        missing += int(summary["missing_lines"])
        print(f"{name}: {float(summary['percent_covered']):.2f}%")
    if statements:
        general = 100.0 * (statements - missing) / statements
        print(f"application line coverage: {general:.2f}% (minimum {GENERAL_MIN:.0f}%)")
        if general + 1e-9 < GENERAL_MIN:
            failed = True
    for name, minimum in CRITICAL.items():
        info = files.get(name)
        if info is None:
            print(f"missing coverage entry for {name}")
            failed = True
            continue
        percent = float(info["summary"]["percent_covered"])
        status = "ok" if percent + 1e-9 >= minimum else "below minimum"
        print(f"critical {name}: {percent:.2f}% (minimum {minimum:.0f}%) {status}")
        if status != "ok":
            failed = True
    print("printed, not in the 85% gate:")
    for name in sorted(files):
        if name in GENERAL:
            continue
        print(f"  {name}: {float(files[name]['summary']['percent_covered']):.2f}%")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
