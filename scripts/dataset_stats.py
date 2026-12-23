"""Print how many recorded pose examples each label has.

Usage: python scripts/dataset_stats.py [data_dir]
"""

import sys
from pathlib import Path

from handtracker.config import Config
from handtracker.recorder import dataset_stats


def main() -> None:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Config().data_dir
    stats = dataset_stats(data_dir)
    for kind, unit in (("static", "frames"), ("sequence", "recordings")):
        print(f"{kind} ({unit}):")
        if not stats[kind]:
            print("  (none)")
        for label, n in stats[kind].items():
            print(f"  {label:<14}{n:>6}")


if __name__ == "__main__":
    main()
