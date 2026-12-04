"""Optional, best-effort NumPy disk cache for rendered grids."""
import os
from pathlib import Path
import tempfile

import numpy as np


def cache_directory():
    override = os.environ.get("ROBOTICS_VISUALISATION_CACHE_DIR")
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(override) if override else base / "robotics_visualisation"


def load_array(key):
    try:
        return np.load(cache_directory() / f"{key}.npy", allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None


def save_array(key, array):
    temporary = None
    try:
        directory = cache_directory()
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".npy", delete=False) as stream:
            temporary = stream.name
            np.save(stream, array, allow_pickle=False)
        os.replace(temporary, directory / f"{key}.npy")
    except OSError:
        pass  # Rendering also works when a user cache is unavailable.
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
