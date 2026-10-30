"""Personal PDF chatbot package."""

from __future__ import annotations

from pathlib import Path

__version__ = "0.1.0"


def main() -> None:
    """Run the Chainlit application."""
    from chainlit.cli import run_chainlit

    app_path = Path(__file__).resolve().parents[2] / "app.py"
    run_chainlit(str(app_path))
