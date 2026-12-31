"""Run the rank-8 continuation with the shared local inference code."""

from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from solve import main

    main(with_adapter=True)
