"""Backward-compatible entry point. Prefer app.py for new deployments."""

from app import main

if __name__ == "__main__":
    main()
