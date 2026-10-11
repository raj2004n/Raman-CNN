"""The JSON routes the screens call."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import FileResponse

from src.data.grid import RamanGrid
from src.paths import DATA_DIR_ENV, data_root

from app import figures, frames, jobs, predictions, saved_maps, session, unmix, worker

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

#: What one of a job's figures is allowed to be named. The name reaches the filesystem,
#: so its shape is fixed here rather than left to whatever the job wrote: no separators, no
#: leading dot, and a PNG, which is every figure this server draws and no other file in a
#: job's directory.
FIGURE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.png$")


def _publish(job: jobs.Job) -> None:
    """Makes a finished load job's read the current session, and remembers it.

    Called from the job's watcher thread once the child has finished: it replaces the
    session with the job's arrays and records the map's label, directory, rows and cols in
    the saved list.
    """
    record = session.replace_with(job.directory / worker.ARRAYS_DIRNAME)
    saved_maps.remember(
        record.get("label", ""),
        record.get("directory", ""),
        record.get("rows"),
        record.get("cols"),
    )


def _grid_report(path: str, rows: int, cols: int) -> dict:
    """Checks a directory against a grid size without reading any file.

    Args:
        path (str): The map directory, as typed. A leading tilde is expanded.
        rows, cols (int): The grid the files are expected to fill.

    Returns:
        dict: Whether the directory holds the grid, the count expected and the count
        found, and the grid's own message when it does not; the message names the pixel
        numbers that are missing or repeated and any file skipped for having no number.
    """
    expected = rows * cols
    try:
        files = RamanGrid(path, rows, cols).get_sorted_files()
    except (FileNotFoundError, ValueError) as error:
        return {"ok": False, "expected": expected, "count": None, "message": str(error)}
    return {"ok": True, "expected": expected, "count": len(files), "message": None}


def _wavenumber_bounds(start, end) -> dict:
    """The two ends of a spectral range, either of which may be left out.

    A blank end becomes None, which each route reads as the end of the map's own range.

    Args:
        start, end: The bounds as they arrived, which may be None, blank or a string.

    Returns:
        dict: start and end as floats, each None when it was left out.

    Raises:
        HTTPException: A bound is not a number, or the range starts at or past its end.
    """
    bounds = {}
    for name, value in (("start", start), ("end", end)):
        if value in (None, ""):
            bounds[name] = None
            continue
        try:
            bounds[name] = float(value)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail=f"{name} is not a wavenumber: {value!r}.")

    if bounds["start"] is not None and bounds["end"] is not None and bounds["start"] >= bounds["end"]:
        raise HTTPException(
            status_code=400,
            detail=f"The range must start below where it ends: {bounds['start']} to {bounds['end']}.",
        )
    return bounds


@router.get("/grid")
def grid(
    path: str = Query(...),
    rows: int = Query(..., ge=1),
    cols: int = Query(..., ge=1),
) -> dict:
    """Reports whether a directory holds the grid that was asked for."""
    return _grid_report(path, rows, cols)


@router.post("/map")
def load_map(request: dict = Body(...)) -> dict:
    """Reads a map and makes it the session the screens work on.

    The grid is checked before the job starts, so a directory that cannot be laid out is
    refused here with the grid's own message and no process is started for it.
    """
    try:
        path = str(request["path"]).strip()
        rows = int(request["rows"])
        cols = int(request["cols"])
    except (KeyError, TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f"The request is incomplete: {error}.")

    if not path:
        raise HTTPException(status_code=400, detail="No map directory was given.")

    report = _grid_report(path, rows, cols)
    if not report["ok"]:
        raise HTTPException(status_code=400, detail=report["message"])

    try:
        job = jobs.start("load", {"path": path, "rows": rows, "cols": cols}, publish=_publish)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))

    return {"job": jobs.as_dict(job), "grid": report}


@router.get("/frame")
def heatmap_frame(
    center: int = Query(0, ge=0),
    width_cm: float = Query(10.0, gt=0),
    pixel: int = Query(1, ge=1),
) -> dict:
    """Draws one band of the loaded map, and the spectrum of one pixel.

    Answered from the session in memory, never from the map files.
    """
    cube = session.load_cube()
    if cube is None:
        raise HTTPException(status_code=409, detail="No map is loaded. Load one first.")

    record = session.metadata()
    key = record.get("session_id")

    try:
        return frames.frame(cube, key, center, width_cm, pixel)
    except ValueError as error:
        # The window does not fit the range. Recoverable: the screen keeps the view it
        # had and shows this message, rather than drawing a band that is not there.
        raise HTTPException(status_code=400, detail=str(error))


@router.post("/derive")
def derive(request: dict = Body(...)) -> dict:
    """Reads the loaded map again, with a pipeline and a range applied.

    The result replaces the session.
    """
    record = session.metadata()
    if record is None:
        raise HTTPException(status_code=409, detail="No map is loaded. Load one first.")

    try:
        pipeline_id = int(request.get("pipeline_id", 0))
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f"The request is unusable: {error}.")

    if not 0 <= pipeline_id <= 3:
        raise HTTPException(status_code=400, detail=f"Unknown pipeline id: {pipeline_id}.")

    bounds = _wavenumber_bounds(request.get("start"), request.get("end"))

    try:
        job = jobs.start(
            "derive",
            {
                "path": record["directory"],
                "rows": record["rows"],
                "cols": record["cols"],
                "pipeline_id": pipeline_id,
                "start": bounds["start"],
                "end": bounds["end"],
            },
            publish=_publish,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))

    return {"job": jobs.as_dict(job)}


@router.get("/unmix/settings")
def unmix_settings() -> dict:
    """What a decomposition will run with, for the screen to show before it is run.

    The settings are read from NmfConfig when asked for, and the pipeline is the same
    list of steps the job builds.
    """
    return unmix.settings()


@router.post("/unmix")
def unmix_map(request: dict = Body(...)) -> dict:
    """Unmixes the loaded map, in a child process.

    The child is what makes the job cancellable: scikit-learn's NMF cannot be interrupted
    from inside, so the process boundary is the only place a cancel can land. The range
    narrows what this one decomposition is taken over and leaves the loaded map alone, and
    nothing is published when the job finishes.
    """
    record = session.metadata()
    if record is None:
        raise HTTPException(status_code=409, detail="No map is loaded. Load one first.")

    count = None
    if not request.get("estimate", True):
        try:
            count = int(request.get("count"))
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail=f"A fixed phase count has to be a whole number: {request.get('count')!r}.",
            )
        if count < unmix.COUNT_MIN:
            raise HTTPException(
                status_code=400,
                detail=f"A decomposition needs at least {unmix.COUNT_MIN} component, not {count}.",
            )

    bounds = _wavenumber_bounds(request.get("start"), request.get("end"))

    try:
        job = jobs.start("unmix", {
            "path": record["directory"],
            "rows": record["rows"],
            "cols": record["cols"],
            "count": count,
            "start": bounds["start"],
            "end": bounds["end"],
        })
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))

    return {"job": jobs.as_dict(job)}


@router.get("/runs")
def list_runs() -> dict:
    """The trained runs on disk, newest first, and the directory they were looked for in.

    A run's facts come from its manifest file, so no model is loaded.
    """
    return predictions.catalogue()


@router.post("/predict")
def predict_map(request: dict = Body(...)) -> dict:
    """Predicts a mineral for every pixel of the loaded map, in a child process.

    The run is the one thing the route takes, and a run whose range does not cover what the
    model was trained on is refused by predict as the job's own result rather than an error.
    The run is resolved to a path here, because the child builds its own idea of where the
    repository keeps things.
    """
    record = session.metadata()
    if record is None:
        raise HTTPException(status_code=409, detail="No map is loaded. Load one first.")

    name = str(request.get("run") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="No run was given to predict with.")

    try:
        run_path = predictions.resolve_run(name)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))

    try:
        job = jobs.start("predict", {
            "run_path": str(Path(run_path).resolve()),
            "path": record["directory"],
            "rows": record["rows"],
            "cols": record["cols"],
        })
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error))

    return {"job": jobs.as_dict(job), "run": run_path.name}


@router.post("/predict/render")
def predict_render(request: dict = Body(...)) -> dict:
    """Redraws the predicted map at another confidence threshold.

    No model runs here: the threshold only decides which pixels are drawn as unknown. The
    figure keeps the name the job gave it.
    """
    job = _finished_prediction()
    threshold = _threshold(request.get("threshold"))

    try:
        drawn = predictions.render(job.directory, threshold)
    except FileNotFoundError:
        raise HTTPException(
            status_code=409,
            detail="That prediction refused its run, so there are no pixels to draw.",
        )
    return drawn


@router.post("/save")
def save(request: dict = Body(...)) -> dict:
    """Writes what a screen is showing to a file.

    Two screens export: the heatmap is written from the state on screen, and the prediction
    map is drawn again from the job's own predictions at the slider's threshold, with the
    title and legend the command line saves. The unmixing figures are written by the job
    that produces them instead.
    """
    kind = request.get("kind")
    if kind == "heatmap":
        return _save_heatmap(request)
    if kind == "predict":
        return _save_prediction(request)
    raise HTTPException(status_code=400, detail=f"There is nothing to save for {kind!r}.")


def _output_name(value) -> str:
    """The file name to write under outputs, from what the screen was given.

    The value is reduced to its last path component, so a path that climbs out of the
    directory arrives here as the name it was climbing towards.

    Raises:
        HTTPException: What arrived is not the name of a file this server draws.
    """
    name = Path(str(value or "")).name
    if not FIGURE_NAME.match(name):
        raise HTTPException(
            status_code=400, detail=f"That is not a figure name to write under outputs: {value!r}."
        )
    return name


def _save_heatmap(request: dict) -> dict:
    """Writes the band on screen, with the window, the pixel and the range it is drawn in."""
    cube = session.load_cube()
    if cube is None:
        raise HTTPException(status_code=409, detail="No map is loaded. Load one first.")

    record = session.metadata()
    key = record.get("session_id")

    try:
        bounds = {name: float(request[name]) for name in ("i_min", "i_max") if request.get(name) is not None}
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f"The intensity range is not a pair of numbers: {error}.")

    name = _output_name(request.get("name") or "heatmap.png")
    try:
        path = figures.heatmap_png(
            cube,
            key,
            int(request.get("center", 0)),
            float(request.get("width_cm", 10.0)),
            int(request.get("pixel", 1)),
            bounds.get("i_min"),
            bounds.get("i_max"),
            name,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    return {"path": str(path)}


def _save_prediction(request: dict) -> dict:
    """Writes the prediction map on screen, at the threshold the slider is on."""
    job = _finished_prediction()
    threshold = _threshold(request.get("threshold"))
    name = _output_name(request.get("name") or predictions.EXPORT_NAME)

    try:
        path = predictions.export(job.directory, threshold, name)
    except FileNotFoundError:
        raise HTTPException(
            status_code=409, detail="That prediction refused its run, so there is nothing to draw."
        )
    return {"path": str(path)}


def _threshold(value) -> float:
    """The confidence threshold, as the slider sends it.

    Raises:
        HTTPException: It is not a number, or not a confidence in (0, 1].
    """
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail=f"The threshold is not a number: {value!r}.")
    if not 0.0 < threshold <= 1.0:
        raise HTTPException(
            status_code=400,
            detail=f"The threshold is a confidence, so it lies above 0 and up to 1, not {threshold}.",
        )
    return threshold


def _finished_prediction() -> jobs.Job:
    """The prediction the screen is looking at, if there is one.

    The runner holds one job at a time, so the current job is the one whose map is on screen.

    Raises:
        HTTPException: No prediction has run, or the one that did is still going.
    """
    job = jobs.current()
    if job is None or job.kind != "predict" or job.state != "done":
        raise HTTPException(status_code=409, detail="No prediction has been run yet.")
    return job


@router.get("/session")
def read_session() -> dict:
    """Reports the map currently loaded, if there is one."""
    record = session.metadata()
    if record is None:
        return {"loaded": False}
    return {"loaded": True, **record}


@router.get("/maps")
def list_saved_maps() -> dict:
    """The maps the interface has opened before, and the root their paths are relative to.

    The root travels with the list, since a saved map's full path is the root and the
    entry's own path. The list is answered whether or not the root is there.
    """
    return {"root": str(data_root()), "entries": saved_maps.entries()}


def _saved_path(request: dict) -> str:
    """The path of the saved map a request names.

    The path is a key into the list rather than something resolved, and it is returned as it
    arrived.

    Raises:
        HTTPException: The request names no map.
    """
    stored = str(request.get("path") or "").strip()
    if not stored:
        raise HTTPException(status_code=400, detail="No saved map was named.")
    return stored


def _saved_change(change, *args) -> dict:
    """Runs a change to the saved list and answers with the list as it now stands.

    Every change answers the whole list, so the screen redraws from one response.

    Raises:
        HTTPException: The path names no saved map, or the directory it names is gone (404);
            or the change was refused, which is a path climbed out of the root or a name that
            is not a folder name (400).
    """
    try:
        entries = change(*args)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {"root": str(data_root()), "entries": entries}


@router.post("/maps/label")
def rename_saved_label(request: dict = Body(...)) -> dict:
    """Renames what a saved map is called, leaving the directory where it is."""
    return _saved_change(
        saved_maps.rename_label, _saved_path(request), str(request.get("label") or "")
    )


@router.post("/maps/path")
def rename_saved_path(request: dict = Body(...)) -> dict:
    """Renames the directory a saved map names, moving it inside the map root."""
    return _saved_change(
        saved_maps.rename_path, _saved_path(request), str(request.get("name") or "")
    )


@router.post("/maps/delete")
def delete_saved_map(request: dict = Body(...)) -> dict:
    """Removes a saved map: the entry, and the directory it names.

    The confirmation is the screen's, not a field in the request.
    """
    return _saved_change(saved_maps.delete, _saved_path(request))


def _map_root() -> Path:
    """The directory the maps are opened from, which the picker may not leave.

    The root is refused rather than created when it is missing.

    Raises:
        HTTPException: The root is not there.
    """
    root = data_root()
    if not root.is_dir():
        raise HTTPException(
            status_code=404,
            detail=(
                f"The map directory {root} is not there. Create it, or name another "
                f"with {DATA_DIR_ENV}."
            ),
        )
    return root


@router.get("/directories")
def directories(path: str = Query("")) -> dict:
    """Lists the directories inside one directory, for the Data screen's picker.

    The walk is done here because a browser cannot name a path on the server, and it is
    confined to the map root, where a blank path is the root itself. Only directories are
    listed, and dot directories are left out.
    """
    root = _map_root()
    directory = (root / path.strip()).resolve() if path.strip() else root

    if directory != root and root not in directory.parents:
        raise HTTPException(
            status_code=403, detail=f"{directory} is outside the map directory {root}."
        )
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail=f"{directory} is not a directory.")

    try:
        entries = sorted(
            entry.name for entry in directory.iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
        )
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"{directory} cannot be read.")

    return {
        "path": str(directory),
        # Nothing above the root, so the picker's way back up stops there.
        "parent": str(directory.parent) if directory != root else None,
        "directories": entries,
    }


@router.get("/job/{job_id}")
def read_job(job_id: str) -> dict:
    """Reports where a job has got to."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That job is no longer the current one.")
    return jobs.as_dict(job)


@router.get("/job/{job_id}/figure/{name}")
def job_figure(job_id: str, name: str) -> FileResponse:
    """Sends one of a job's own figures to the browser.

    The figure is read from the job's own directory, and the name is matched against
    FIGURE_NAME before it reaches the filesystem.
    """
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That job is no longer the current one.")

    path = job.directory / name
    if not FIGURE_NAME.match(name) or not path.is_file():
        raise HTTPException(status_code=404, detail=f"No figure is called {name!r}.")
    return FileResponse(path, media_type="image/png")


@router.get("/job/{job_id}/predictions")
def job_predictions(job_id: str) -> dict:
    """Sends a prediction job's per-pixel table to the browser.

    The table is the job's own file, the same one a re-render reads, and it is asked for once
    when the job finishes rather than on every move of the threshold slider.
    """
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That job is no longer the current one.")
    if job.kind != "predict":
        raise HTTPException(status_code=404, detail=f"A {job.kind} job has no predictions.")

    try:
        return predictions.load_predictions(job.directory)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, detail="That prediction refused its run, so it has no pixels."
        )


@router.post("/job/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    """Stops a running job by ending its process."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That job is no longer the current one.")
    if not jobs.cancel(job_id):
        raise HTTPException(status_code=409, detail="That job is no longer running.")
    return jobs.as_dict(job)
