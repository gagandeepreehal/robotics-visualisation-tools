# Development

Use Python 3.10 or newer. Create a virtual environment and install the checkout.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -e '.[test]' build
    python -m pytest -q
    python -m build
    python -m robotics_visualisation --output /tmp/demo.png

Keep existing imports compatible. Include a regression test for behavior changes.
OpenGL-specific work requires a display and system OpenGL libraries.
The CI workflow exercises the core CPU functionality on Linux.

The schemas directory includes its own license and regeneration instructions.
Retain these notices when updating the vendored definitions.
