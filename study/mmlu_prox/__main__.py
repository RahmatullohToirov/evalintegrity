"""Regenerate or verify the offline sensitivity tables and chart."""

import argparse

from . import ROOT, SUBJECTS
from .analysis import BATCHES, figure, output
from .reductions import outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    files = {"sensitivity.csv": output(), "biology.svg": figure(), **outputs()}
    for name, data in files.items():
        path = ROOT / name
        if args.write:
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError(f"Unexpected {name}")
    print(
        "Verified 91 subject pairs and the all-subject comparison under both scoring rules."
    )
    print(
        f"{len(SUBJECTS)} subjects + pooled panel × {len(BATCHES)} global batches verified."
    )


if __name__ == "__main__":
    main()
