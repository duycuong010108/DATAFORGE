from __future__ import annotations

from typing import Any, Callable

import numpy as np

from model.LinearRegression import Linear_Regression
from model.PolynomialRegression import Polynomial_Regression
from model.RideRegression import Ridge_Regression
from model.LogicsticRegression import Logistic_Regression
from model.KNNRegressiong import K_Nearest_Neighbors
from model.LassoRegression import Lasso_Regression
from model.GaussianNaiveBayes import Gaussian_Naive_Bayes
from model.DecisionTree import Decision_Tree
from model.RandomForest import Random_Forest
from model.SupportVectorMachine import Support_Vector_Machine


# ---------------------------------------------------------------------------
# Global configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
GD_ITERATIONS = 10_000
GD_TOL = 1e-10
VERBOSE_TRAINING = False

# Linear / regularized regression
LINEAR_ALPHA = 0.01
POLYNOMIAL_ALPHA = 0.005
POLYNOMIAL_DEGREE = 2
RIDGE_LAMBDA = 1.0
LASSO_LAMBDA = 0.1
LASSO_ALPHA = 0.01

# Logistic Regression / SVM
LOGISTIC_ALPHA = 0.10
LOGISTIC_LAMBDA = 1.0
SVM_C = 1.0
SVM_ALPHA = 0.01

# KNN
KNN_K = 5
KNN_METRIC = "euclidean"
KNN_WEIGHTS = "distance"

# Tree-based models
TREE_MAX_DEPTH = 10
TREE_MIN_SAMPLES_SPLIT = 2
TREE_MIN_SAMPLES_LEAF = 1
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 12
RF_MAX_FEATURES = "sqrt"

# Gaussian Naive Bayes
GNB_VAR_SMOOTHING = 1e-9


# ---------------------------------------------------------------------------
# Input validation and metrics
# ---------------------------------------------------------------------------
def _as_2d_features(values: Any, name: str) -> np.ndarray:
    """Convert features to a finite, non-empty float matrix (m, n)."""
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải chỉ chứa dữ liệu số hợp lệ.") from exc

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} phải là mảng 2D, nhận shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} không được rỗng, nhận shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} chứa NaN hoặc Inf. Hãy kiểm tra Data_Processing.")
    return arr


def _as_1d(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    elif arr.ndim != 1:
        raise ValueError(f"{name} phải có shape (m,) hoặc (m,1), nhận {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} không được rỗng.")
    return arr


def _as_regression_target(values: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là dữ liệu số cho bài toán Regression.") from exc
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        pass
    else:
        raise ValueError(f"{name} phải có shape (m,) hoặc (m,1), nhận {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} không được rỗng.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} chứa NaN hoặc Inf.")
    return arr


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    true = _as_regression_target(y_true, "y_true").ravel()
    pred = _as_regression_target(y_pred, "y_pred").ravel()
    if true.shape != pred.shape:
        raise ValueError("Shape y_true và y_pred không khớp.")

    error = pred - true
    mae = float(np.mean(np.abs(error)))
    mse = float(np.mean(error ** 2))
    rmse = float(np.sqrt(mse))
    mean_error = float(np.mean(error))
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = 1.0 if ss_res == 0.0 else (0.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot)
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mean_error": mean_error,
        "r2": float(r2),
    }


def classification_metrics(
    y_true: Any,
    y_pred: Any,
    labels: np.ndarray,
) -> dict[str, Any]:
    true = _as_1d(y_true, "y_true")
    pred = _as_1d(y_pred, "y_pred")
    if true.shape != pred.shape:
        raise ValueError("Shape y_true và y_pred không khớp.")

    precision_values: list[float] = []
    recall_values: list[float] = []
    f1_values: list[float] = []
    confusion = np.zeros((len(labels), len(labels)), dtype=int)

    for row, true_label in enumerate(labels):
        for col, pred_label in enumerate(labels):
            confusion[row, col] = int(np.sum((true == true_label) & (pred == pred_label)))

        tp = int(np.sum((true == true_label) & (pred == true_label)))
        fp = int(np.sum((true != true_label) & (pred == true_label)))
        fn = int(np.sum((true == true_label) & (pred != true_label)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    return {
        "accuracy": float(np.mean(true == pred)),
        "macro_precision": float(np.mean(precision_values)),
        "macro_recall": float(np.mean(recall_values)),
        "macro_f1": float(np.mean(f1_values)),
        "confusion_matrix": confusion,
    }


def encode_classification_targets(y_train: Any, y_val: Any):
    """Encode labels using Train classes only; reject unseen Validation labels."""
    train_raw = _as_1d(y_train, "Y_train")
    val_raw = _as_1d(y_val, "Y_val")
    try:
        classes, train_encoded = np.unique(train_raw, return_inverse=True)
    except TypeError as exc:
        raise ValueError("Các nhãn trong Y phải cùng kiểu và có thể so sánh.") from exc

    if len(classes) < 2:
        raise ValueError("Classification cần ít nhất 2 lớp trong Train.")

    mapping = {value: i for i, value in enumerate(classes.tolist())}
    try:
        val_encoded = np.asarray([mapping[value] for value in val_raw.tolist()], dtype=int)
    except (KeyError, TypeError) as exc:
        unknown = exc.args[0] if exc.args else "unknown"
        raise ValueError(
            f"Nhãn {unknown!r} có trong Validation nhưng không có trong Train."
        ) from exc

    return train_encoded.reshape(-1, 1), val_encoded.reshape(-1, 1), classes


def _safe_cost(model: Any, x: np.ndarray | None = None, y: np.ndarray | None = None) -> float | None:
    """Return model cost when supported; some classifiers (e.g. KNN) have no cost."""
    compute_cost = getattr(model, "computeCost", None)
    if not callable(compute_cost):
        return None
    try:
        value = compute_cost() if x is None and y is None else compute_cost(x, y)
        value = float(value)
        return value if np.isfinite(value) else None
    except (AttributeError, TypeError, ValueError, RuntimeError, FloatingPointError):
        return None


def _evaluate(
    name: str,
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    task: str,
    labels: np.ndarray | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Collect predictions, errors, metrics and costs for later pipeline stages."""
    train_pred = np.asarray(model.predict())
    val_pred = np.asarray(model.predict(X_val))

    if task == "regression":
        train_true = _as_regression_target(y_train, "Y_train")
        val_true = _as_regression_target(y_val, "Y_val")
        train_pred = _as_regression_target(train_pred, "train_predictions")
        val_pred = _as_regression_target(val_pred, "validation_predictions")
        train_error = train_pred - train_true
        val_error = val_pred - val_true
        train_metrics = regression_metrics(train_true, train_pred)
        val_metrics = regression_metrics(val_true, val_pred)
        error_artifacts = {
            "train_residuals": train_error.copy(),
            "validation_residuals": val_error.copy(),
            "train_absolute_errors": np.abs(train_error),
            "validation_absolute_errors": np.abs(val_error),
            "train_squared_errors": train_error ** 2,
            "validation_squared_errors": val_error ** 2,
        }
    else:
        if labels is None:
            raise ValueError("labels là bắt buộc đối với Classification.")
        train_true = _as_1d(y_train, "Y_train")
        val_true = _as_1d(y_val, "Y_val")
        train_pred = _as_1d(train_pred, "train_predictions")
        val_pred = _as_1d(val_pred, "validation_predictions")
        train_error = train_pred != train_true
        val_error = val_pred != val_true
        train_metrics = classification_metrics(train_true, train_pred, labels)
        val_metrics = classification_metrics(val_true, val_pred, labels)
        error_artifacts = {
            "train_misclassified": train_error.copy(),
            "validation_misclassified": val_error.copy(),
        }

    # Preserve the original flat validation metrics (e.g. result["rmse"]) for
    # compatibility, while also storing train/validation artifacts explicitly.
    result: dict[str, Any] = {
        "model": name,
        "status": "success",
        **val_metrics,
        "train_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "train_predictions": train_pred.copy(),
        "validation_predictions": val_pred.copy(),
        "train_cost": _safe_cost(model),
        "validation_cost": _safe_cost(model, X_val, y_val),
        **error_artifacts,
    }

    if task == "classification" and callable(getattr(model, "predict_proba", None)):
        try:
            result["validation_probabilities"] = np.asarray(model.predict_proba(X_val)).copy()
            result["train_probabilities"] = np.asarray(model.predict_proba()).copy()
        except (TypeError, ValueError, RuntimeError, FloatingPointError):
            # Decision function/predicted labels remain available even if a
            # particular classifier cannot provide calibrated probabilities.
            pass
    elif task == "classification" and callable(getattr(model, "decision_function", None)):
        result["validation_decision_scores"] = np.asarray(model.decision_function(X_val)).copy()
        result["train_decision_scores"] = np.asarray(model.decision_function()).copy()

    return model, result


def _run_one(
    name: str,
    fn: Callable[[], tuple[Any, dict[str, Any]]],
    models: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    try:
        model, result = fn()
        models[name] = model
        results.append(result)

        display_metrics = result.get("validation_metrics", {})
        summary = " | ".join(
            f"{key.upper()}={value:.6f}"
            for key, value in display_metrics.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        )
        print(f"[VALIDATION] {name:<28} {summary}")
    except Exception as exc:
        results.append({
            "model": name,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        })
        print(f"[FAILED] {name}: {type(exc).__name__}: {exc}")


def _append_skipped(name: str, reason: str, results: list[dict[str, Any]]) -> None:
    results.append({"model": name, "status": "skipped", "error": reason})
    print(f"[SKIP] {name}: {reason}")


# ---------------------------------------------------------------------------
# Regression models
# ---------------------------------------------------------------------------
def train_regression_models(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train all Regression models and retain Train/Validation artifacts.

    X_train/X_val must already be scaled by Data_Processing. The `normalize`
    flag is therefore False for models that implement their own scaler.
    """
    X_train = _as_2d_features(X_train, "X_train")
    X_val = _as_2d_features(X_val, "X_val")
    y_train = _as_regression_target(y_train, "Y_train")
    y_val = _as_regression_target(y_val, "Y_val")
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError("X_train và X_val phải có cùng số lượng features.")
    if X_train.shape[0] != y_train.shape[0] or X_val.shape[0] != y_val.shape[0]:
        raise ValueError("Số samples của X và Y không khớp.")

    models: dict[str, Any] = {}
    results: list[dict[str, Any]] = []

    def linear():
        model = Linear_Regression(X_train, y_train, seed=RANDOM_STATE)
        model.GradientDescent(
            alpha=LINEAR_ALPHA,
            iterations=GD_ITERATIONS,
            tol=GD_TOL,
            verbose=VERBOSE_TRAINING,
        )
        return _evaluate("Linear Regression", model, X_train, y_train, X_val, y_val, "regression")

    def polynomial():
        model = Polynomial_Regression(
            X_train, y_train,
            degree=POLYNOMIAL_DEGREE,
            include_interaction=True,
            # Input X is already standardized by Data_Processing. The model
            # then standardizes its generated polynomial columns for GD.
            normalize=True,
            seed=RANDOM_STATE,
        )
        model.GradientDescent(
            alpha=POLYNOMIAL_ALPHA,
            iterations=GD_ITERATIONS,
            tol=GD_TOL,
            verbose=VERBOSE_TRAINING,
        )
        return _evaluate("Polynomial Regression", model, X_train, y_train, X_val, y_val, "regression")

    def ridge():
        model = Ridge_Regression(
            X_train, y_train,
            lambda_=RIDGE_LAMBDA,
            normalize=False,
            seed=RANDOM_STATE,
        )
        model.NormalEquation()
        return _evaluate("Ridge Regression", model, X_train, y_train, X_val, y_val, "regression")

    def lasso():
        model = Lasso_Regression(
            X_train, y_train,
            lambda_=LASSO_LAMBDA,
            normalize=False,
            seed=RANDOM_STATE,
        )
        model.GradientDescent(
            alpha=LASSO_ALPHA,
            iterations=GD_ITERATIONS,
            tol=GD_TOL,
            verbose=VERBOSE_TRAINING,
        )
        return _evaluate("Lasso Regression", model, X_train, y_train, X_val, y_val, "regression")

    def knn():
        model = K_Nearest_Neighbors(
            x=X_train,
            y=y_train,
            k=min(KNN_K, len(X_train)),
            task="regression",
            metric=KNN_METRIC,
            weights=KNN_WEIGHTS,
            normalize=False,
        )
        return _evaluate("KNN Regression", model, X_train, y_train, X_val, y_val, "regression")

    def decision_tree():
        model = Decision_Tree(
            X_train, y_train,
            task="regression",
            criterion="squared_error",
            max_depth=TREE_MAX_DEPTH,
            min_samples_split=TREE_MIN_SAMPLES_SPLIT,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
            max_features=None,
            seed=RANDOM_STATE,
            auto_fit=True,
        )
        return _evaluate("Decision Tree Regression", model, X_train, y_train, X_val, y_val, "regression")

    def random_forest():
        model = Random_Forest(
            X_train, y_train,
            n_estimators=RF_N_ESTIMATORS,
            task="regression",
            criterion="squared_error",
            max_depth=RF_MAX_DEPTH,
            min_samples_split=TREE_MIN_SAMPLES_SPLIT,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
            max_features=RF_MAX_FEATURES,
            bootstrap=True,
            seed=RANDOM_STATE,
            auto_fit=True,
        )
        return _evaluate("Random Forest Regression", model, X_train, y_train, X_val, y_val, "regression")

    trainers = [
        ("Linear Regression", linear),
        ("Polynomial Regression", polynomial),
        ("Ridge Regression", ridge),
        ("Lasso Regression", lasso),
        ("KNN Regression", knn),
        ("Decision Tree Regression", decision_tree),
        ("Random Forest Regression", random_forest),
    ]
    for name, trainer in trainers:
        _run_one(name, trainer, models, results)

    return models, results


# ---------------------------------------------------------------------------
# Classification models
# ---------------------------------------------------------------------------
def train_classification_models(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    """Train Classification models; raw class labels are encoded from Train."""
    X_train = _as_2d_features(X_train, "X_train")
    X_val = _as_2d_features(X_val, "X_val")
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError("X_train và X_val phải có cùng số lượng features.")

    y_train_enc, y_val_enc, classes = encode_classification_targets(y_train, y_val)
    if X_train.shape[0] != y_train_enc.shape[0] or X_val.shape[0] != y_val_enc.shape[0]:
        raise ValueError("Số samples của X và Y không khớp.")

    labels = np.arange(len(classes), dtype=int)
    models: dict[str, Any] = {}
    results: list[dict[str, Any]] = []

    if len(classes) == 2:
        def logistic():
            model = Logistic_Regression(
                X_train, y_train_enc,
                lambda_=LOGISTIC_LAMBDA,
                normalize=False,
                seed=RANDOM_STATE,
            )
            model.GradientDescent(
                alpha=LOGISTIC_ALPHA,
                iterations=GD_ITERATIONS,
                tol=GD_TOL,
                verbose=VERBOSE_TRAINING,
            )
            return _evaluate(
                "Logistic Regression", model,
                X_train, y_train_enc, X_val, y_val_enc,
                "classification", labels,
            )
        _run_one("Logistic Regression", logistic, models, results)
    else:
        _append_skipped(
            "Logistic Regression",
            "Model hiện tại chỉ hỗ trợ Binary Classification.",
            results,
        )

    def knn():
        model = K_Nearest_Neighbors(
            x=X_train,
            y=y_train_enc,
            k=min(KNN_K, len(X_train)),
            task="classification",
            metric=KNN_METRIC,
            weights=KNN_WEIGHTS,
            normalize=False,
        )
        return _evaluate(
            "KNN Classification", model,
            X_train, y_train_enc, X_val, y_val_enc,
            "classification", labels,
        )
    _run_one("KNN Classification", knn, models, results)

    def gaussian_nb():
        model = Gaussian_Naive_Bayes(
            X_train, y_train_enc,
            var_smoothing=GNB_VAR_SMOOTHING,
        )
        # Gaussian Naive Bayes is fitted in __init__; no GradientDescent is needed.
        return _evaluate(
            "Gaussian Naive Bayes", model,
            X_train, y_train_enc, X_val, y_val_enc,
            "classification", labels,
        )
    _run_one("Gaussian Naive Bayes", gaussian_nb, models, results)

    def decision_tree():
        model = Decision_Tree(
            X_train, y_train_enc,
            task="classification",
            criterion="gini",
            max_depth=TREE_MAX_DEPTH,
            min_samples_split=TREE_MIN_SAMPLES_SPLIT,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
            max_features=None,
            seed=RANDOM_STATE,
            auto_fit=True,
        )
        return _evaluate(
            "Decision Tree Classification", model,
            X_train, y_train_enc, X_val, y_val_enc,
            "classification", labels,
        )
    _run_one("Decision Tree Classification", decision_tree, models, results)

    def random_forest():
        model = Random_Forest(
            X_train, y_train_enc,
            n_estimators=RF_N_ESTIMATORS,
            task="classification",
            criterion="gini",
            max_depth=RF_MAX_DEPTH,
            min_samples_split=TREE_MIN_SAMPLES_SPLIT,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
            max_features=RF_MAX_FEATURES,
            bootstrap=True,
            seed=RANDOM_STATE,
            auto_fit=True,
        )
        return _evaluate(
            "Random Forest Classification", model,
            X_train, y_train_enc, X_val, y_val_enc,
            "classification", labels,
        )
    _run_one("Random Forest Classification", random_forest, models, results)

    if len(classes) == 2:
        def svm():
            model = Support_Vector_Machine(
                X_train, y_train_enc,
                C=SVM_C,
                normalize=False,
                seed=RANDOM_STATE,
            )
            model.GradientDescent(
                alpha=SVM_ALPHA,
                iterations=GD_ITERATIONS,
                tol=GD_TOL,
                verbose=VERBOSE_TRAINING,
            )
            return _evaluate(
                "Linear SVM", model,
                X_train, y_train_enc, X_val, y_val_enc,
                "classification", labels,
            )
        _run_one("Linear SVM", svm, models, results)
    else:
        _append_skipped(
            "Linear SVM",
            "Linear SVM hiện tại chỉ hỗ trợ đúng 2 lớp.",
            results,
        )

    return models, results, classes


def train_models(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    task: str = "regression",
):
    """Unified entry point.

    Regression -> (models, results)
    Classification -> (models, results, classes)

    `models` maps model names to fitted model objects.
    `results` stores Train/Validation predictions, errors, metrics, costs,
    and (when supported) class probabilities. Classification predictions use
    encoded labels 0..K-1; the returned `classes` array maps them to original labels.
    """
    if task == "regression":
        return train_regression_models(X_train, y_train, X_val, y_val)
    if task == "classification":
        return train_classification_models(X_train, y_train, X_val, y_val)
    raise ValueError("task phải là 'regression' hoặc 'classification'.")
