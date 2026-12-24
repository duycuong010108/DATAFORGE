from __future__ import annotations

import numpy as np


class Support_Vector_Machine:
    """Linear Support Vector Machine (SVM) cho phân loại nhị phân.

    Mô hình tối ưu hàm mục tiêu:
        J(w, b) = 0.5 * ||w||^2 + C * mean(max(0, 1 - y_i * f(x_i)))
        f(X) = X_b @ theta, y_i thuộc {-1, +1}.

    Gradient Descent dùng subgradient của hinge loss. Bias theta[0] không bị
    regularization. SVM này là Linear SVM, không triển khai kernel RBF/poly.

    Y giữ nhãn gốc; _y_encoded ánh xạ lớp thứ nhất thành -1 và lớp thứ hai thành +1.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        C: float = 1.0,
        normalize: bool = True,
        seed: int | None = None,
    ) -> None:
        if (
            not isinstance(C, (int, float, np.integer, np.floating))
            or isinstance(C, (bool, np.bool_))
            or not np.isfinite(C)
            or C <= 0
        ):
            raise ValueError(f"C phải là số hữu hạn lớn hơn 0, nhận được {C!r}.")
        if not isinstance(normalize, bool):
            raise ValueError("normalize phải là bool.")

        self.X_raw = self._validate_x(x, expected_features=None)
        self.Y = self._validate_y(y, expected_samples=self.X_raw.shape[0])
        self.m, self.n = self.X_raw.shape
        try:
            self.classes_ = np.unique(self.Y.ravel())
        except TypeError as exc:
            raise ValueError("Các nhãn trong y phải cùng kiểu và có thể so sánh.") from exc
        if self.classes_.size != 2:
            raise ValueError("Support_Vector_Machine hiện chỉ hỗ trợ đúng 2 lớp.")
        self._y_encoded = np.where(self.Y.ravel() == self.classes_[0], -1.0, 1.0).reshape(-1, 1)

        self.C = float(C)
        self.normalize = normalize
        if self.normalize:
            self._mean, self._std = self._fit_scaler(self.X_raw)
            self.X = self._apply_scaler(self.X_raw, self._mean, self._std)
        else:
            self._mean, self._std = None, None
            self.X = self.X_raw.copy()

        self.X_b = self._add_bias(self.X)
        self.rng = np.random.default_rng(seed)
        self.theta = self.rng.normal(loc=0.0, scale=0.01, size=(self.n + 1, 1))
        self.J_hist: np.ndarray | None = None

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

    @staticmethod
    def _fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.mean(x, axis=0, keepdims=True)
        std = np.std(x, axis=0, keepdims=True)
        std = np.where(std == 0.0, 1.0, std)
        return mean, std

    @staticmethod
    def _apply_scaler(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        scaled = (x - mean) / std
        if not np.all(np.isfinite(scaled)):
            raise ValueError("Chuẩn hóa đặc trưng tạo ra NaN hoặc inf.")
        return scaled

    @staticmethod
    def _add_bias(x: np.ndarray) -> np.ndarray:
        return np.hstack((np.ones((x.shape[0], 1), dtype=float), x))

    def _prepare_x_b(self, x: np.ndarray) -> np.ndarray:
        x_valid = self._validate_x(x, expected_features=self.n)
        if self.normalize:
            assert self._mean is not None and self._std is not None
            x_valid = self._apply_scaler(x_valid, self._mean, self._std)
        return self._add_bias(x_valid)

    def _encode_labels(self, y: object, expected_samples: int) -> np.ndarray:
        y_valid = self._validate_y(y, expected_samples)
        encoded = np.empty(y_valid.shape[0], dtype=float)
        for index, label in enumerate(y_valid.ravel()):
            if label == self.classes_[0]:
                encoded[index] = -1.0
            elif label == self.classes_[1]:
                encoded[index] = 1.0
            else:
                raise ValueError(f"Nhãn {label!r} không xuất hiện trong classes_.")
        return encoded.reshape(-1, 1)

    def decision_function(self, x: np.ndarray | None = None) -> np.ndarray:
        """Trả về signed distance score f(x) = X_b @ theta (chưa chuẩn hóa)."""
        x_b = self.X_b if x is None else self._prepare_x_b(x)
        return x_b @ self.theta

    def predict(self, x: np.ndarray | None = None) -> np.ndarray:
        """Dự đoán nhãn gốc; score >= 0 tương ứng với classes_[1]."""
        scores = self.decision_function(x).ravel()
        return np.where(scores >= 0.0, self.classes_[1], self.classes_[0]).reshape(-1, 1)

    def computeCost(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        C: float | None = None,
        include_reg: bool = True,
    ) -> float:
        """Tính hinge loss trung bình, tùy chọn cộng penalty 0.5 * ||w||²."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        if not isinstance(include_reg, bool):
            raise ValueError("include_reg phải là bool.")
        c_value = self.C if C is None else self._validate_C(C)
        if x is None:
            scores = self.X_b @ self.theta
            y_encoded = self._y_encoded
        else:
            x_b = self._prepare_x_b(x)
            y_encoded = self._encode_labels(y, x_b.shape[0])
            scores = x_b @ self.theta
        hinge = np.maximum(0.0, 1.0 - y_encoded * scores)
        loss = float(np.mean(hinge))
        if include_reg:
            loss = 0.5 * float(np.sum(self.theta[1:] ** 2)) + c_value * loss
        return loss

    @staticmethod
    def _validate_C(C: float) -> float:
        if (
            not isinstance(C, (int, float, np.integer, np.floating))
            or isinstance(C, (bool, np.bool_))
            or not np.isfinite(C)
            or C <= 0
        ):
            raise ValueError(f"C phải là số hữu hạn lớn hơn 0, nhận được {C!r}.")
        return float(C)

    def GradientDescent(
        self,
        alpha: float = 0.01,
        iterations: int = 5000,
        tol: float | None = 1e-8,
        C: float | None = None,
        verbose: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Huấn luyện Linear SVM bằng Batch Subgradient Descent."""
        c_value = self.C if C is None else self._validate_C(C)
        if (
            not isinstance(alpha, (int, float, np.integer, np.floating))
            or isinstance(alpha, (bool, np.bool_))
            or not np.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError(f"alpha phải là số hữu hạn lớn hơn 0, nhận được {alpha!r}.")
        if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations <= 0:
            raise ValueError("iterations phải là số nguyên lớn hơn 0.")
        if tol is not None and (
            not isinstance(tol, (int, float, np.integer, np.floating))
            or isinstance(tol, (bool, np.bool_))
            or not np.isfinite(tol)
            or tol < 0
        ):
            raise ValueError("tol phải là None hoặc số hữu hạn không âm.")

        theta = self.theta.copy()
        J_hist = np.zeros((iterations, 2), dtype=float)
        X_b, y_encoded = self.X_b, self._y_encoded
        m = self.m
        pre_cost = self.computeCost(C=c_value)
        if not np.isfinite(pre_cost):
            raise FloatingPointError("Cost ban đầu không hữu hạn; hãy kiểm tra dữ liệu và C.")

        for i in range(iterations):
            with np.errstate(over="ignore", invalid="ignore"):
                scores = X_b @ theta
                margins = y_encoded * scores
                active = margins.ravel() < 1.0
                reg_theta = theta.copy()
                reg_theta[0, 0] = 0.0  # Không regularize bias.
                if np.any(active):
                    hinge_gradient = -(c_value / m) * (
                        X_b[active].T @ y_encoded[active]
                    )
                else:
                    hinge_gradient = np.zeros_like(theta)
                gradient = reg_theta + hinge_gradient
                new_theta = theta - float(alpha) * gradient
                new_scores = X_b @ new_theta
                new_hinge = np.maximum(0.0, 1.0 - y_encoded * new_scores)
                cost = 0.5 * float(np.sum(new_theta[1:] ** 2)) + c_value * float(np.mean(new_hinge))

            if not np.isfinite(cost) or not np.all(np.isfinite(new_theta)):
                raise FloatingPointError(
                    f"SVM bị phân kỳ tại iteration {i}; hãy giảm alpha hoặc điều chỉnh C."
                )
            theta = new_theta
            J_hist[i] = (i, cost)
            if tol is not None and abs(pre_cost - cost) <= tol:
                if verbose:
                    print(f"Đạt hội tụ tại iteration = {i}; J = {cost:.6f}")
                J_hist[i:, 0] = np.arange(i, iterations)
                J_hist[i:, 1] = cost
                break
            pre_cost = cost

        self.theta = theta
        self.J_hist = J_hist
        self.C = c_value
        return self.theta, J_hist

    def accuracy(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> float:
        """Tính Accuracy trên tập train hoặc tập đánh giá."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        y_true = self.Y if x is None else self._validate_y(y, self._validate_x(x, self.n).shape[0])
        y_pred = self.predict(x)
        return float(np.mean(y_pred.ravel() == y_true.ravel()))

    def get_original_params(self) -> np.ndarray:
        """Quy đổi theta về thang đo Feature ban đầu."""
        if not self.normalize:
            return self.theta.copy()
        assert self._mean is not None and self._std is not None
        coef = self.theta[1:, 0] / self._std.ravel()
        intercept = self.theta[0, 0] - float(np.sum(coef * self._mean.ravel()))
        return np.concatenate(([intercept], coef)).reshape(-1, 1)
