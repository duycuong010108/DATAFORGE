from __future__ import annotations

import numpy as np


class Gaussian_Naive_Bayes:
    """Gaussian Naive Bayes cho bài toán phân loại.

    Giả định các Feature độc lập có điều kiện theo lớp và mỗi Feature trong
    từng lớp tuân theo phân phối Gaussian.

    Các tham số học được:
        - classes_: các nhãn lớp
        - class_prior_: P(y = c)
        - class_means_: mean của từng feature theo từng lớp
        - class_variances_: variance của từng feature theo từng lớp

    X phải là dữ liệu số; Y có thể là nhãn số hoặc chuỗi.
    Mô hình được fit ngay trong __init__ và có thể fit lại bằng fit().
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        var_smoothing: float = 1e-9,
    ) -> None:
        if (
            not isinstance(var_smoothing, (int, float, np.integer, np.floating))
            or isinstance(var_smoothing, (bool, np.bool_))
            or not np.isfinite(var_smoothing)
            or var_smoothing < 0
        ):
            raise ValueError(
                f"var_smoothing phải là số hữu hạn không âm, nhận được {var_smoothing!r}."
            )

        self.X_raw = self._validate_x(x, expected_features=None)
        self.X = self.X_raw.copy()
        self.Y = self._validate_y(y, expected_samples=self.X.shape[0])
        self.m, self.n = self.X.shape
        self.var_smoothing = float(var_smoothing)

        self.classes_: np.ndarray | None = None
        self.class_count_: np.ndarray | None = None
        self.class_prior_: np.ndarray | None = None
        self.class_means_: np.ndarray | None = None
        self.class_variances_: np.ndarray | None = None
        self.epsilon_: float = 0.0
        self.is_fitted = False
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

    @staticmethod
    def _validate_y(y: object, expected_samples: int) -> np.ndarray:
        arr = np.asarray(y)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim == 2:
            if arr.shape[1] != 1:
                raise ValueError("y phải có shape (m,) hoặc (m, 1).")
        else:
            raise ValueError(f"y phải là mảng 1D hoặc 2D, nhận được shape {arr.shape}.")
        if arr.shape[0] != expected_samples:
            raise ValueError(
                f"Số mẫu của x ({expected_samples}) và y ({arr.shape[0]}) không khớp."
            )
        if any(value is None for value in arr.ravel()):
            raise ValueError("y chứa giá trị None không hợp lệ.")
        if arr.dtype.kind in ("f", "c") and not np.all(np.isfinite(arr)):
            raise ValueError("y chứa NaN hoặc inf/-inf.")
        if arr.dtype.kind == "O":
            for value in arr.ravel():
                if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                    raise ValueError("y chứa NaN hoặc inf/-inf.")
        return arr

    def fit(self) -> Gaussian_Naive_Bayes:
        """Ước lượng prior, mean và variance từ dữ liệu đã lưu."""
        try:
            classes, y_encoded = np.unique(self.Y.ravel(), return_inverse=True)
        except TypeError as exc:
            raise ValueError("Các nhãn trong y phải cùng kiểu và có thể so sánh.") from exc
        if classes.size < 2:
            raise ValueError("Gaussian Naive Bayes cần ít nhất 2 lớp khác nhau.")

        class_count = np.bincount(y_encoded, minlength=classes.size).astype(float)
        class_prior = class_count / self.m
        global_variance = np.var(self.X, axis=0)
        max_global_variance = float(np.max(global_variance))
        epsilon = self.var_smoothing * max_global_variance
        # epsilon nhỏ nhất giúp tránh chia cho 0 ngay cả khi mọi Feature là hằng số.
        epsilon = max(epsilon, np.finfo(float).eps)

        means = np.empty((classes.size, self.n), dtype=float)
        variances = np.empty((classes.size, self.n), dtype=float)
        for class_index in range(classes.size):
            class_x = self.X[y_encoded == class_index]
            means[class_index] = np.mean(class_x, axis=0)
            variances[class_index] = np.var(class_x, axis=0) + epsilon

        self.classes_ = classes
        self.class_count_ = class_count
        self.class_prior_ = class_prior
        self.class_means_ = means
        self.class_variances_ = variances
        self.epsilon_ = epsilon
        self.is_fitted = True
        return self

    def predict_log_proba(self, x: np.ndarray | None = None) -> np.ndarray:
        """Tính log P(y=c | x), mặc định dùng tập train."""
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit.")
        assert self.classes_ is not None
        assert self.class_prior_ is not None
        assert self.class_means_ is not None
        assert self.class_variances_ is not None

        x_valid = self.X if x is None else self._validate_x(x, expected_features=self.n)
        log_joint = np.empty((x_valid.shape[0], self.classes_.size), dtype=float)
        for class_index in range(self.classes_.size):
            mean = self.class_means_[class_index]
            var = self.class_variances_[class_index]
            log_likelihood = -0.5 * np.sum(
                np.log(2.0 * np.pi * var)
                + ((x_valid - mean) ** 2) / var,
                axis=1,
            )
            log_joint[:, class_index] = np.log(self.class_prior_[class_index]) + log_likelihood

        max_log = np.max(log_joint, axis=1, keepdims=True)
        log_norm = max_log + np.log(np.sum(np.exp(log_joint - max_log), axis=1, keepdims=True))
        return log_joint - log_norm

    def predict_proba(self, x: np.ndarray | None = None) -> np.ndarray:
        """Tính xác suất dự đoán cho từng lớp."""
        return np.exp(self.predict_log_proba(x))

    def predict(self, x: np.ndarray | None = None) -> np.ndarray:
        """Dự đoán nhãn lớp, mặc định trên tập train."""
        assert self.classes_ is not None
        class_index = np.argmax(self.predict_log_proba(x), axis=1)
        return self.classes_[class_index].reshape(-1, 1)

    def computeCost(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> float:
        """Tính Negative Log-Likelihood trung bình trên train hoặc tập đánh giá."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        assert self.classes_ is not None
        if x is None:
            x_valid, y_valid = self.X, self.Y
        else:
            x_valid = self._validate_x(x, expected_features=self.n)
            y_valid = self._validate_y(y, expected_samples=x_valid.shape[0])
        try:
            y_index = np.searchsorted(self.classes_, y_valid.ravel())
            if np.any(y_index >= self.classes_.size) or not np.all(
                self.classes_[y_index] == y_valid.ravel()
            ):
                raise ValueError("y chứa nhãn chưa xuất hiện trong dữ liệu huấn luyện.")
        except TypeError as exc:
            raise ValueError("Nhãn trong y không tương thích với classes_.") from exc
        log_proba = self.predict_log_proba(x_valid)
        return float(-np.mean(log_proba[np.arange(y_index.size), y_index]))

    def accuracy(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> float:
        """Tính tỷ lệ dự đoán đúng trên train hoặc tập đánh giá."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        if x is None:
            x_valid, y_valid = self.X, self.Y
        else:
            x_valid = self._validate_x(x, expected_features=self.n)
            y_valid = self._validate_y(y, expected_samples=x_valid.shape[0])
        y_pred = self.predict(x_valid).ravel()
        return float(np.mean(y_pred == y_valid.ravel()))

    def score(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> float:
        """Alias của accuracy()."""
        return self.accuracy(x, y)
