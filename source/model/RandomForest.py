from __future__ import annotations

import numpy as np

try:
    from .DecisionTree import Decision_Tree
except ImportError:  # pragma: no cover - dùng khi import trực tiếp.
    from DecisionTree import Decision_Tree  # type: ignore


class Random_Forest:
    """Random Forest cho Classification hoặc Regression.

    Mỗi cây được huấn luyện trên một bootstrap sample (nếu bootstrap=True).
    Tại mỗi nút, Decision Tree chỉ xét một tập con Feature do max_features
    quyết định. Kết quả cuối cùng là voting (classification) hoặc trung bình
    (regression) từ các cây thành phần.

    Cây được huấn luyện bằng fit(); mặc định auto_fit=True để mô hình sẵn sàng
    dự đoán ngay sau khi khởi tạo.
    """

    _VALID_TASKS = ("classification", "regression")

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        n_estimators: int = 100,
        task: str = "classification",
        criterion: str | None = None,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        seed: int | None = 42,
        auto_fit: bool = True,
    ) -> None:
        if task not in self._VALID_TASKS:
            raise ValueError(f"task phải thuộc {self._VALID_TASKS}, nhận được {task!r}.")
        if (
            not isinstance(n_estimators, int)
            or isinstance(n_estimators, bool)
            or n_estimators < 1
        ):
            raise ValueError("n_estimators phải là số nguyên >= 1.")
        if not isinstance(bootstrap, bool):
            raise ValueError("bootstrap phải là bool.")
        if not isinstance(auto_fit, bool):
            raise ValueError("auto_fit phải là bool.")

        self.X_raw = Decision_Tree._validate_x(x, expected_features=None)
        self.X = self.X_raw.copy()
        self.Y = (
            Decision_Tree._validate_y_classification(y, expected_samples=self.X.shape[0])
            if task == "classification"
            else Decision_Tree._validate_y_regression(y, expected_samples=self.X.shape[0])
        )
        self.m, self.n = self.X.shape

        self.n_estimators = n_estimators
        self.task = task
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.classes_: np.ndarray | None = None
        if self.task == "classification":
            try:
                self.classes_ = np.unique(self.Y.ravel())
            except TypeError as exc:
                raise ValueError("Các nhãn trong y phải cùng kiểu và có thể so sánh.") from exc

        self.estimators_: list[Decision_Tree] = []
        self.estimators_samples_: list[np.ndarray] = []
        self.feature_importances_: np.ndarray | None = None
        self.is_fitted = False

        if auto_fit:
            self.fit()

    def fit(self) -> Random_Forest:
        """Huấn luyện các cây trên bootstrap samples."""
        estimators: list[Decision_Tree] = []
        estimators_samples: list[np.ndarray] = []
        importances = np.zeros(self.n, dtype=float)

        for _ in range(self.n_estimators):
            if self.bootstrap:
                sample_indices = self.rng.integers(0, self.m, size=self.m)
            else:
                sample_indices = self.rng.permutation(self.m)

            tree_seed = int(self.rng.integers(0, np.iinfo(np.int32).max))
            tree = Decision_Tree(
                self.X[sample_indices],
                self.Y[sample_indices],
                task=self.task,
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=tree_seed,
                auto_fit=True,
            )
            assert tree.feature_importances_ is not None
            estimators.append(tree)
            estimators_samples.append(sample_indices.copy())
            importances += tree.feature_importances_

        self.estimators_ = estimators
        self.estimators_samples_ = estimators_samples
        importances /= self.n_estimators
        total = float(np.sum(importances))
        self.feature_importances_ = importances / total if total > 0.0 else importances
        self.is_fitted = True
        return self

    def _validate_prediction_x(self, x: np.ndarray | None) -> np.ndarray:
        if not self.is_fitted or not self.estimators_:
            raise RuntimeError("Random Forest chưa được fit. Hãy gọi fit() trước.")
        return self.X if x is None else Decision_Tree._validate_x(x, expected_features=self.n)

    def predict_proba(self, x: np.ndarray | None = None) -> np.ndarray:
        """Trung bình xác suất từ các cây; chỉ áp dụng cho Classification."""
        if self.task != "classification":
            raise ValueError("predict_proba chỉ áp dụng khi task='classification'.")
        assert self.classes_ is not None
        x_valid = self._validate_prediction_x(x)
        probabilities = np.zeros((x_valid.shape[0], self.classes_.size), dtype=float)

        for tree in self.estimators_:
            assert tree.classes_ is not None
            tree_proba = tree.predict_proba(x_valid)
            for local_index, label in enumerate(tree.classes_):
                global_index = int(np.flatnonzero(self.classes_ == label)[0])
                probabilities[:, global_index] += tree_proba[:, local_index]

        probabilities /= len(self.estimators_)
        return probabilities

    def predict(self, x: np.ndarray | None = None) -> np.ndarray:
        """Dự đoán nhãn hoặc giá trị liên tục; mặc định dùng tập train."""
        x_valid = self._validate_prediction_x(x)
        if self.task == "regression":
            predictions = np.vstack([tree.predict(x_valid)[:, 0] for tree in self.estimators_])
            return np.mean(predictions, axis=0).reshape(-1, 1)

        assert self.classes_ is not None
        class_indices = np.argmax(self.predict_proba(x_valid), axis=1)
        return self.classes_[class_indices].reshape(-1, 1)

    def computeCost(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> float:
        """Regression: MSE/2. Classification: cross-entropy trung bình."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        if x is None:
            x_eval, y_eval = self.X, self.Y
        else:
            x_eval = self._validate_prediction_x(x)
            y_eval = (
                Decision_Tree._validate_y_regression(y, x_eval.shape[0])
                if self.task == "regression"
                else Decision_Tree._validate_y_classification(y, x_eval.shape[0])
            )

        if self.task == "regression":
            error = self.predict(x_eval) - y_eval
            return float(np.mean(error ** 2) / 2.0)

        assert self.classes_ is not None
        try:
            class_indices = np.searchsorted(self.classes_, y_eval.ravel())
            if np.any(class_indices >= self.classes_.size) or not np.all(
                self.classes_[class_indices] == y_eval.ravel()
            ):
                raise ValueError("y chứa nhãn chưa xuất hiện trong dữ liệu huấn luyện.")
        except TypeError as exc:
            raise ValueError("Nhãn trong y không tương thích với classes_.") from exc
        proba = self.predict_proba(x_eval)
        selected = proba[np.arange(class_indices.size), class_indices]
        return float(-np.mean(np.log(np.clip(selected, 1e-15, 1.0))))

    def accuracy(self, x: np.ndarray | None = None, y: np.ndarray | None = None) -> float:
        """Tính Accuracy; chỉ áp dụng cho Classification."""
        if self.task != "classification":
            raise ValueError("accuracy chỉ áp dụng khi task='classification'.")
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        if x is None:
            x_eval, y_eval = self.X, self.Y
        else:
            x_eval = self._validate_prediction_x(x)
            y_eval = Decision_Tree._validate_y_classification(y, x_eval.shape[0])
        return float(np.mean(self.predict(x_eval).ravel() == y_eval.ravel()))

    def r2_score(self, x: np.ndarray | None = None, y: np.ndarray | None = None) -> float:
        """Tính R²; chỉ áp dụng cho Regression."""
        if self.task != "regression":
            raise ValueError("r2_score chỉ áp dụng khi task='regression'.")
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        if x is None:
            x_eval, y_eval = self.X, self.Y
        else:
            x_eval = self._validate_prediction_x(x)
            y_eval = Decision_Tree._validate_y_regression(y, x_eval.shape[0])
        y_pred = self.predict(x_eval)
        ss_res = float(np.sum((y_eval - y_pred) ** 2))
        ss_tot = float(np.sum((y_eval - np.mean(y_eval)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return float(1.0 - ss_res / ss_tot)

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        """Classification trả Accuracy; Regression trả R²."""
        return self.accuracy(x, y) if self.task == "classification" else self.r2_score(x, y)
