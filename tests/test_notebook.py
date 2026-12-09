import ast
from copy import deepcopy
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from utils import Rater


def test_notebook_cross_validation_keeps_test_rows_out_of_training():
    notebook = json.loads(
        (Path(__file__).parents[1] / "mesa-example.ipynb").read_text()
    )
    source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if "def stratifiedKFoldTest" in "".join(cell.get("source", []))
    )
    functions = [
        node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
    ]
    instances = []

    class RecordingMesa:
        def __init__(self, args, base_estimator, n_estimators):
            self.args = args
            self.base_estimator_ = base_estimator
            self.n_estimators = n_estimators
            self.meta_rows = None
            self.fit_rows = None
            self.prediction_rows = []
            instances.append(self)

        def meta_fit(self, X, y, X_valid, y_valid):
            self.meta_rows = set(X[:, 0])
            self.validation_rows = set(X_valid[:, 0])

        def fit(self, X, y, X_valid, y_valid, verbose=False):
            self.fit_rows = set(X[:, 0])

        def predict_proba(self, X):
            self.prediction_rows.append(set(X[:, 0]))
            return np.tile([0.8, 0.2], (len(X), 1))

    namespace = {
        "np": np, "time": time, "deepcopy": deepcopy,
        "StratifiedKFold": StratifiedKFold, "Mesa": RecordingMesa,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), "notebook_cv", "exec"), namespace)
    template = RecordingMesa(SimpleNamespace(), None, 3)
    X, y = np.arange(100).reshape(-1, 1), np.tile([0, 0, 0, 0, 1], 20)
    scores, durations = namespace["stratifiedKFoldTest"](
        template, "MESA", X[:80], y[:80], X[80:], y[80:],
        Rater("aucprc"), random_state=7,
    )

    assert len(scores) == len(durations) == 4
    assert template.meta_rows is None and template.fit_rows is None
    assert len(instances) == 5
    all_test_rows = set()
    for model in instances[1:]:
        training, validation, testing = model.prediction_rows
        assert model.meta_rows == model.fit_rows == training
        assert model.validation_rows == validation == set(range(80, 100))
        assert len(training) == 60 and len(testing) == 20
        assert not training & testing
        assert not validation & (training | testing)
        assert not all_test_rows & testing
        all_test_rows |= testing
    assert all_test_rows == set(range(80))


def test_notebook_reports_scores_with_a_method_name_column(capsys):
    notebook = json.loads(
        (Path(__file__).parents[1] / "mesa-example.ipynb").read_text()
    )
    source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if "def stratifiedKFoldTest" in "".join(cell.get("source", []))
    )
    reporting_loop = next(
        node for node in ast.parse(source).body if isinstance(node, ast.For)
    )
    namespace = {
        "np": np, "pd": pd, "clf_list": [object()], "clf_names": ["MESA (k=3)"],
        "cv_params": {"n_splits": 4, "repeat": 1}, "df_results_list": [],
        "stratifiedKFoldTest": lambda *args, **kwargs: (
            [[0.6, 0.5, 0.4], [0.7, 0.6, 0.5]], [0.1, 0.2]
        ),
    }
    exec(
        compile(ast.Module(body=[reporting_loop], type_ignores=[]), "notebook_report", "exec"),
        namespace,
    )
    output = capsys.readouterr().out
    assert "MESA (k=3)" in output
    assert "test 0.450" in output
    assert namespace["df_results_list"][0]["method"].tolist() == ["MESA (k=3)"] * 2
