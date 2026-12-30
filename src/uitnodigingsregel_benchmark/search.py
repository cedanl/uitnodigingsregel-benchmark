"""Parameter search for one model, in a separate process that stops after a time limit.

The search runs as `python -m uitnodigingsregel_benchmark.search`, not through
multiprocessing: that would load the main module again, which in Streamlit is the app.
This module imports no model registry, so the process starts quickly and prints no
import messages a second time.
"""

import contextlib
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from uitnodigingsregel_benchmark.settings import SettingsError

RANDOM_STATE = 42


def fit_with_search(
    estimator: Any,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict,
) -> tuple[Any, dict]:
    """Fit the estimator with the best settings from RandomizedSearchCV.

    Args:
        estimator: The model to fit.
        param_grid: Parameters to search; empty fits the model once.
        X_train: Training data.
        y_train: Dropout of the training data.
        config: Settings from load_config().

    Returns:
        The fitted best estimator and its parameters.
    """
    if not param_grid:
        return estimator.fit(X_train, y_train), {}
    scoring = "roc_auc" if hasattr(estimator, "predict_proba") else "neg_mean_squared_error"
    cv = StratifiedKFold(n_splits=config["cv_folds"], shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator,
        param_grid,
        n_iter=config["n_iter"],
        cv=cv,
        scoring=scoring,
        random_state=RANDOM_STATE,
        n_jobs=config["n_jobs"],
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def _stop(process: subprocess.Popen) -> None:
    """Stop the process and the worker processes it started for the search."""
    with contextlib.suppress(psutil.NoSuchProcess):
        parent = psutil.Process(process.pid)
        # The parent first, so it starts no new workers while they are stopped
        procs = [parent, *parent.children(recursive=True)]
        for proc in procs:
            with contextlib.suppress(psutil.NoSuchProcess):
                proc.kill()
        psutil.wait_procs(procs, timeout=10)
    process.wait()


def fit_within_time(
    name: str,
    estimator: Any,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict,
) -> tuple[Any, dict] | None:
    """Run fit_with_search in a separate Python process, stopped after max_minutes_per_model.

    Args:
        name: Model name, for the message when the process stops unexpectedly.
        estimator: The model to fit.
        param_grid: Parameters to search; empty fits the model once.
        X_train: Training data.
        y_train: Dropout of the training data.
        config: Settings from load_config().

    Returns:
        (best_estimator, best_params), or None when the time limit ran out.

    Raises:
        SettingsError: If the process stopped without a result, for instance for lack of
            memory.
    """
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "uitkomst.pickle"
        process = subprocess.Popen(
            [sys.executable, "-m", __name__, str(output)], stdin=subprocess.PIPE
        )
        try:
            process.communicate(
                pickle.dumps((estimator, param_grid, X_train, y_train, config)),
                timeout=config["max_minutes_per_model"] * 60,
            )
        except subprocess.TimeoutExpired:
            return None
        finally:
            # After a normal end the process id may already belong to another process
            if process.poll() is None:
                _stop(process)
        if process.returncode != 0 or not output.exists():
            raise SettingsError(
                f"Het trainen van {name} stopte onverwacht, mogelijk door te weinig geheugen. "
                "Zet n_jobs in config.yaml lager, bijvoorbeeld op 2, en start opnieuw."
            )
        status, value = pickle.loads(output.read_bytes())
    if status == "error":
        raise value
    return value


def main() -> None:
    """Search in this process: arguments on standard input, result to the given file."""
    args = pickle.load(sys.stdin.buffer)
    try:
        outcome = ("ok", fit_with_search(*args))
    except Exception as error:  # noqa: BLE001 - passed on to the main process
        outcome = ("error", error)
    try:
        data = pickle.dumps(outcome)
    except Exception as error:  # noqa: BLE001 - some errors cannot be pickled
        data = pickle.dumps(("error", RuntimeError(repr(error))))
    Path(sys.argv[1]).write_bytes(data)


if __name__ == "__main__":
    main()
