from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class _TreeNode:
    """Nút nội bộ của cây; leaf có feature_index=None."""

    feature_index: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: Any = None
    class_probabilities: np.ndarray | None = None
    n_samples: int = 0
    impurity: float = 0.0
    gain: float = 0.0

    @property
    def is_leaf(self) -> bool:
        return self.feature_index is None


class Decision_Tree:
    """Decision Tree cho Classification hoặc Regression.

    Với Classification, tiêu chí mặc định là Gini Impurity.
    Với Regression, tiêu chí mặc định là Mean Squared Error (variance).

    Quy trình xây cây tham lam: tại mỗi nút, tìm feature và threshold tạo ra
    mức giảm impurity lớn nhất, sau đó đệ quy cho hai nhánh trái/phải.

    Tham số max_features hỗ trợ None, int, float trong (0, 1], 'sqrt' hoặc 'log2'.
    Cây được fit ngay trong __init__ nếu auto_fit=True.
    """

    _VALID_TASKS = ("classification", "regression")
    _VALID_CRITERIA = ("gini", "entropy", "squared_error")

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        task: str = "classification",
        criterion: str | None = None,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        seed: int | None = None,
        auto_fit: bool = True,
    ) -> None:
        if task not in self._VALID_TASKS:
            raise ValueError(f"task phải thuộc {self._VALID_TASKS}, nhận được {task!r}.")
        if criterion is None:
            criterion = "gini" if task == "classification" else "squared_error"
        allowed_criteria = ("gini", "entropy") if task == "classification" else ("squared_error",)
        if criterion not in allowed_criteria:
            raise ValueError(f"criterion với task='{task}' phải thuộc {allowed_criteria}.")
        if max_depth is not None and (
            not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 0
        ):
            raise ValueError("max_depth phải là None hoặc số nguyên không âm.")
        if (
            not isinstance(min_samples_split, int)
            or isinstance(min_samples_split, bool)
            or min_samples_split < 2
        ):
            raise ValueError("min_samples_split phải là số nguyên >= 2.")
        if (
            not isinstance(min_samples_leaf, int)
            or isinstance(min_samples_leaf, bool)
            or min_samples_leaf < 1
        ):
            raise ValueError("min_samples_leaf phải là số nguyên >= 1.")
        if (
            not isinstance(min_impurity_decrease, (int, float, np.integer, np.floating))
            or isinstance(min_impurity_decrease, (bool, np.bool_))
            or not np.isfinite(min_impurity_decrease)
            or min_impurity_decrease < 0
        ):
            raise ValueError("min_impurity_decrease phải là số hữu hạn không âm.")
        if not isinstance(auto_fit, bool):
            raise ValueError("auto_fit phải là bool.")

        self.task = task
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = float(min_impurity_decrease)

        self.X_raw = self._validate_x(x, expected_features=None)
        self.X = self.X_raw.copy()
        self.Y = (
            self._validate_y_classification(y, expected_samples=self.X.shape[0])
            if self.task == "classification"
            else self._validate_y_regression(y, expected_samples=self.X.shape[0])
        )
        self.m, self.n = self.X.shape

        self.classes_: np.ndarray | None = None
        self._y_encoded: np.ndarray | None = None
        if self.task == "classification":
            try:
                self.classes_, encoded = np.unique(self.Y.ravel(), return_inverse=True)
            except TypeError as exc:
                raise ValueError("Các nhãn trong y phải cùng kiểu và có thể so sánh.") from exc
            self._y_encoded = encoded.astype(int)

        self.rng = np.random.default_rng(seed)
        self.root_: _TreeNode | None = None
        self.feature_importances_: np.ndarray | None = None
        self.n_nodes_: int = 0
        self.max_depth_: int = 0
        self.is_fitted = False
        self._importance_accumulator = np.zeros(self.n, dtype=float)
        self._validate_max_features()

        if auto_fit:
            self.fit()

    @staticmethod
    def _to_float_array(data: object, name: str) -> np.ndarray:
        try:
            arr = np.asarray(data, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} phải chỉ chứa dữ liệu kiểu số hợp lệ.") from exc
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} chứa NaN hoặc inf/-inf.")
        return arr

    @classmethod
    def _validate_x(cls, x: object, expected_features: int | None) -> np.ndarray:
        arr = cls._to_float_array(x, "x")
        if arr.ndim == 1:
            if expected_features is None or expected_features == 1:
                arr = arr.reshape(-1, 1)
            else:
                raise ValueError(
                    f"x phải có shape (m, {expected_features}); mẫu đơn cần shape (1, n)."
                )
        elif arr.ndim != 2:
            raise ValueError(f"x phải là mảng 1D hoặc 2D, nhận được shape {arr.shape}.")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"x không được rỗng, nhận được shape {arr.shape}.")
        if expected_features is not None and arr.shape[1] != expected_features:
            raise ValueError(
                f"Mô hình cần {expected_features} features, nhận được {arr.shape[1]}."
            )
        return arr

    @classmethod
    def _validate_y_regression(cls, y: object, expected_samples: int) -> np.ndarray:
        arr = cls._to_float_array(y, "y")
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim == 2:
            if arr.shape[1] != 1:
                raise ValueError("y cho Regression phải có shape (m,) hoặc (m, 1).")
        else:
            raise ValueError(f"y phải là mảng 1D hoặc 2D, nhận được shape {arr.shape}.")
        if arr.shape[0] != expected_samples:
            raise ValueError(f"Số mẫu của x ({expected_samples}) và y ({arr.shape[0]}) không khớp.")
        return arr

    @staticmethod
    def _validate_y_classification(y: object, expected_samples: int) -> np.ndarray:
        arr = np.asarray(y)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim == 2:
            if arr.shape[1] != 1:
                raise ValueError("y cho Classification phải có shape (m,) hoặc (m, 1).")
        else:
            raise ValueError(f"y phải là mảng 1D hoặc 2D, nhận được shape {arr.shape}.")
        if arr.shape[0] != expected_samples:
            raise ValueError(f"Số mẫu của x ({expected_samples}) và y ({arr.shape[0]}) không khớp.")
        if any(value is None for value in arr.ravel()):
            raise ValueError("y chứa giá trị None không hợp lệ.")
        if arr.dtype.kind in ("f", "c") and not np.all(np.isfinite(arr)):
            raise ValueError("y chứa NaN hoặc inf/-inf.")
        if arr.dtype.kind == "O":
            for value in arr.ravel():
                if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                    raise ValueError("y chứa NaN hoặc inf/-inf.")
        return arr

    def _validate_max_features(self) -> None:
        value = self.max_features
        if value is None:
            return
        if isinstance(value, str):
            if value in ("sqrt", "log2"):
                return
            raise ValueError("max_features chỉ nhận None, int, float, 'sqrt' hoặc 'log2'.")
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("max_features không nhận bool.")
        if isinstance(value, (int, np.integer)):
            if not 1 <= int(value) <= self.n:
                raise ValueError(f"max_features dạng int phải nằm trong [1, {self.n}].")
            return
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value) or not 0.0 < float(value) <= 1.0:
                raise ValueError("max_features dạng float phải thuộc (0, 1].")
            return
        raise ValueError("Kiểu max_features không hợp lệ.")

    def _number_of_features_to_try(self) -> int:
        value = self.max_features
        if value is None:
            return self.n
        if value == "sqrt":
            return max(1, int(np.sqrt(self.n)))
        if value == "log2":
            return max(1, int(np.log2(self.n)))
        if isinstance(value, (int, np.integer)):
            return int(value)
        return max(1, int(np.ceil(float(value) * self.n)))

    def _impurity(self, y_values: np.ndarray) -> float:
        if self.task == "regression":
            values = np.asarray(y_values, dtype=float)
            return float(np.mean((values - np.mean(values)) ** 2))
        assert self._y_encoded is not None
        # y_values ở đây là mã lớp integer.
        counts = np.bincount(y_values.astype(int), minlength=len(self.classes_))
        probabilities = counts / counts.sum()
        if self.criterion == "gini":
            return float(1.0 - np.sum(probabilities ** 2))
        positive = probabilities[probabilities > 0.0]
        return float(-np.sum(positive * np.log2(positive)))

    def _leaf_node(self, sample_indices: np.ndarray, impurity: float) -> _TreeNode:
        if self.task == "regression":
            value: Any = float(np.mean(self.Y[sample_indices, 0]))
            probabilities = None
        else:
            assert self._y_encoded is not None and self.classes_ is not None
            counts = np.bincount(
                self._y_encoded[sample_indices], minlength=self.classes_.size
            ).astype(float)
            probabilities = counts / counts.sum()
            value = self.classes_[int(np.argmax(counts))]
        return _TreeNode(
            value=value,
            class_probabilities=probabilities,
            n_samples=int(sample_indices.size),
            impurity=impurity,
        )

    def _best_split(
        self,
        sample_indices: np.ndarray,
        parent_impurity: float,
    ) -> tuple[int, float, float, np.ndarray, np.ndarray] | None:
        if self.task == "classification":
            assert self._y_encoded is not None
            y_values = self._y_encoded[sample_indices]
        else:
            y_values = self.Y[sample_indices, 0]

        n_node = sample_indices.size
        n_try = self._number_of_features_to_try()
        feature_indices = self.rng.choice(self.n, size=n_try, replace=False)
        best_gain = -np.inf
        best_result = None

        for feature_index in feature_indices:
            feature_values = self.X[sample_indices, feature_index]
            unique_values = np.unique(feature_values)
            if unique_values.size < 2:
                continue
            # Chia từng đầu mút trước khi cộng để giảm nguy cơ overflow.
            thresholds = unique_values[:-1] * 0.5 + unique_values[1:] * 0.5

            for threshold in thresholds:
                left_mask = feature_values <= threshold
                n_left = int(np.sum(left_mask))
                n_right = n_node - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                left_indices = sample_indices[left_mask]
                right_indices = sample_indices[~left_mask]
                left_y = y_values[left_mask]
                right_y = y_values[~left_mask]
                child_impurity = (
                    n_left * self._impurity(left_y) + n_right * self._impurity(right_y)
                ) / n_node
                gain = parent_impurity - child_impurity
                if gain > best_gain:
                    best_gain = float(gain)
                    best_result = (
                        int(feature_index),
                        float(threshold),
                        float(gain),
                        left_indices,
                        right_indices,
                    )

        if best_result is None or best_gain <= self.min_impurity_decrease:
            return None
        return best_result

    def _build_tree(self, sample_indices: np.ndarray, depth: int) -> _TreeNode:
        if self.task == "classification":
            assert self._y_encoded is not None
            y_values = self._y_encoded[sample_indices]
        else:
            y_values = self.Y[sample_indices, 0]
        impurity = self._impurity(y_values)

        stop = (
            impurity <= 0.0
            or sample_indices.size < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
            or depth >= 900  # Tránh vượt giới hạn đệ quy của Python trên dữ liệu rất lớn.
        )
        if stop:
            self.n_nodes_ += 1
            self.max_depth_ = max(self.max_depth_, depth)
            return self._leaf_node(sample_indices, impurity)

        split = self._best_split(sample_indices, impurity)
        if split is None:
            self.n_nodes_ += 1
            self.max_depth_ = max(self.max_depth_, depth)
            return self._leaf_node(sample_indices, impurity)

        feature_index, threshold, gain, left_indices, right_indices = split
        self._importance_accumulator[feature_index] += gain * sample_indices.size
        node = _TreeNode(
            feature_index=feature_index,
            threshold=threshold,
            n_samples=int(sample_indices.size),
            impurity=impurity,
            gain=gain,
        )
        self.n_nodes_ += 1
        self.max_depth_ = max(self.max_depth_, depth)
        node.left = self._build_tree(left_indices, depth + 1)
        node.right = self._build_tree(right_indices, depth + 1)
        return node

    def fit(self) -> Decision_Tree:
        """Xây dựng lại cây từ dữ liệu đã lưu trong đối tượng."""
        self.n_nodes_ = 0
        self.max_depth_ = 0
        self._importance_accumulator = np.zeros(self.n, dtype=float)
        self.root_ = self._build_tree(np.arange(self.m), depth=0)
        total = float(np.sum(self._importance_accumulator))
        if total > 0.0:
            self.feature_importances_ = self._importance_accumulator / total
        else:
            self.feature_importances_ = np.zeros(self.n, dtype=float)
        self.is_fitted = True
        return self

    def _leaf_for_sample(self, sample: np.ndarray) -> _TreeNode:
        if not self.is_fitted or self.root_ is None:
            raise RuntimeError("Cây chưa được fit. Hãy gọi fit() trước.")
        node = self.root_
        while not node.is_leaf:
            assert node.feature_index is not None and node.threshold is not None
            if sample[node.feature_index] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return node

    def predict(self, x: np.ndarray | None = None) -> np.ndarray:
        """Dự đoán nhãn hoặc giá trị liên tục; mặc định dùng tập train."""
        x_valid = self.X if x is None else self._validate_x(x, expected_features=self.n)
        leaves = [self._leaf_for_sample(row) for row in x_valid]
        values = [leaf.value for leaf in leaves]
        if self.task == "regression":
            return np.asarray(values, dtype=float).reshape(-1, 1)
        return np.asarray(values, dtype=self.classes_.dtype).reshape(-1, 1)  # type: ignore[union-attr]

    def predict_proba(self, x: np.ndarray | None = None) -> np.ndarray:
        """Trả về xác suất từng lớp; chỉ áp dụng cho Classification."""
        if self.task != "classification":
            raise ValueError("predict_proba chỉ áp dụng khi task='classification'.")
        assert self.classes_ is not None
        x_valid = self.X if x is None else self._validate_x(x, expected_features=self.n)
        result = np.empty((x_valid.shape[0], self.classes_.size), dtype=float)
        for row_index, row in enumerate(x_valid):
            leaf = self._leaf_for_sample(row)
            assert leaf.class_probabilities is not None
            result[row_index] = leaf.class_probabilities
        return result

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
            x_eval = self._validate_x(x, expected_features=self.n)
            y_eval = (
                self._validate_y_regression(y, x_eval.shape[0])
                if self.task == "regression"
                else self._validate_y_classification(y, x_eval.shape[0])
            )

        if self.task == "regression":
            error = self.predict(x_eval) - y_eval
            return float(np.mean(error ** 2) / 2.0)

        assert self.classes_ is not None
        probabilities = self.predict_proba(x_eval)
        try:
            class_indices = np.searchsorted(self.classes_, y_eval.ravel())
            if np.any(class_indices >= self.classes_.size) or not np.all(
                self.classes_[class_indices] == y_eval.ravel()
            ):
                raise ValueError("y chứa nhãn chưa xuất hiện trong dữ liệu huấn luyện.")
        except TypeError as exc:
            raise ValueError("Nhãn trong y không tương thích với classes_.") from exc
        selected = probabilities[np.arange(class_indices.size), class_indices]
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
            x_eval = self._validate_x(x, self.n)
            y_eval = self._validate_y_classification(y, x_eval.shape[0])
        return float(np.mean(self.predict(x_eval).ravel() == y_eval.ravel()))

    def r2_score(self, x: np.ndarray | None = None, y: np.ndarray | None = None) -> float:
        """Tính hệ số xác định R²; chỉ áp dụng cho Regression."""
        if self.task != "regression":
            raise ValueError("r2_score chỉ áp dụng khi task='regression'.")
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        if x is None:
            x_eval, y_eval = self.X, self.Y
        else:
            x_eval = self._validate_x(x, self.n)
            y_eval = self._validate_y_regression(y, x_eval.shape[0])
        y_pred = self.predict(x_eval)
        ss_res = float(np.sum((y_eval - y_pred) ** 2))
        ss_tot = float(np.sum((y_eval - np.mean(y_eval)) ** 2))
        return 1.0 if ss_tot == 0.0 and ss_res == 0.0 else (0.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot)

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        """Classification trả Accuracy; Regression trả R²."""
        return self.accuracy(x, y) if self.task == "classification" else self.r2_score(x, y)
