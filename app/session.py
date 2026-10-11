"""The one map the interface holds, as files on disk."""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from src.data.loader import Cube
from src.paths import artifacts_dir

logger = logging.getLogger(__name__)

#: The directory holding the current session, below ``artifacts``.
SESSIONS_DIRNAME = "sessions"

#: The name of the session directory that is in use. There is only ever one.
CURRENT_NAME = "current"

#: The name of the file recording what was read and with what.
META_NAME = "session.json"

#: The array files a session directory holds, and the ``Cube`` attribute each one is.
ARRAY_NAMES = ("cube", "spectra", "axis", "pixel_map")


def sessions_dir() -> Path:
    """The directory holding sessions.

    Returns:
        Path: <artifacts>/sessions, created if it does not already exist.
    """
    directory = artifacts_dir() / SESSIONS_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def current_path() -> Path:
    """The session directory in use.

    Returns:
        Path: The current session directory, whether or not it holds anything yet.
    """
    return sessions_dir() / CURRENT_NAME


def metadata() -> dict | None:
    """What the current session holds, as it was written.

    Returns:
        dict or None: The recorded facts about the loaded map, or None when no map is
        loaded. A directory without its record is treated as no session.
    """
    path = current_path() / META_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_cube() -> Cube | None:
    """The current session's arrays, memory-mapped.

    Returns:
        Cube or None: The cube the loader produced, with every array read lazily from
        its file, or None when no map is loaded.
    """
    directory = current_path()
    if not (directory / META_NAME).is_file():
        return None

    arrays = {}
    for name in ARRAY_NAMES:
        path = directory / f"{name}.npy"
        if not path.is_file():
            logger.warning("Session %s is missing %s.npy, so it is not usable.", directory, name)
            return None
        arrays[name] = np.load(path, mmap_mode="r")
    return Cube(**arrays)


def write(directory: Path, cube: Cube, facts: dict) -> dict:
    """Writes a cube and its record into a directory, to be moved into place later.

    Each array is saved as its own .npy file, then the record as session.json with a
    session id and the load time added.

    Args:
        directory (Path): The directory to write into, created if absent.
        cube (Cube): The arrays to save.
        facts (dict): What the session record should say about the map.

    Returns:
        dict: The record as written, with the load time added.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for name in ARRAY_NAMES:
        np.save(directory / f"{name}.npy", getattr(cube, name))

    record = {
        **facts,
        # Identifies this read and nothing else, so anything caching work against the
        # loaded map can tell one map from the next. A load time cannot do that job: its
        # resolution is seconds, and loading two maps inside one second is a thing a
        # person does.
        "session_id": uuid4().hex,
        "loaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (directory / META_NAME).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def replace_with(directory: Path) -> dict:
    """Makes a finished read the current session, releasing whatever was loaded.

    The current directory is renamed aside, the new one renamed into place, then the
    aside copy removed.

    Args:
        directory (Path): A directory written by write.

    Returns:
        dict: The record the new session was written with.

    Raises:
        FileNotFoundError: The directory holds no session record, so it is not a
            finished read.
    """
    record = json.loads((directory / META_NAME).read_text(encoding="utf-8"))
    current = current_path()
    released = sessions_dir() / f"{CURRENT_NAME}.released"

    if released.exists():
        shutil.rmtree(released)

    if current.exists():
        current.rename(released)
    directory.rename(current)

    if released.exists():
        shutil.rmtree(released)

    logger.info("Session replaced with %s.", record.get("directory", directory))
    return record


def clear() -> None:
    """Releases the current map, leaving no session behind."""
    current = current_path()
    if current.exists():
        shutil.rmtree(current)
        logger.info("Session released.")
