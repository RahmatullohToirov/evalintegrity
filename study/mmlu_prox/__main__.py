"""Regenerate or verify the offline sensitivity table and chart."""

import argparse

from . import ROOT, SUBJECTS
from .analysis import BATCHES, figure, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, data in (("sensitivity.csv", output()), ("biology.svg", figure())):
        path = ROOT / name
        if args.write:
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError(f"Unexpected {name}")
    print(
        f"{len(SUBJECTS)} subjects + pooled panel × {len(BATCHES)} global batches verified."
    )


if __name__ == "__main__":
    main()
