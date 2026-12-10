"""Compatibility launcher for NewsLens.

The supported application entry point is the repository-root ``app.py``.
This wrapper prevents older instructions from launching the retired,
unpinned prototype.
"""

from app import main


if __name__ == "__main__":
    main()
