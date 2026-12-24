from __future__ import annotations

import numpy as np

try:  # Hỗ trợ cả import theo package và import trực tiếp từ cùng thư mục.
    from . import LinearRegression
except ImportError:  # pragma: no cover - dùng khi chạy file độc lập.
    import LinearRegression  # type: ignore


class Lasso_Regression(LinearRegression.Linear_Regression):
    """Mô hình Lasso Regression (Linear Regression với điều chuẩn L1).

    Hàm mất mát:
        J(theta) = (1 / (2m)) * sum((X_b @ theta - Y)^2)
                   + (lambda_ / m) * sum(abs(theta[1:]))

    Bias theta_0 không bị điều chuẩn. Gradient Descent sử dụng Proximal
    Gradient (soft-thresholding) để xử lý thành phần L1 không khả vi tại 0.

    Trong đó:
        - X_raw: shape (m, n), Feature Matrix gốc
        - X:     shape (m, n), Feature Matrix sau chuẩn hóa nếu normalize=True
        - X_b:   shape (m, n + 1), Feature Matrix đã thêm bias
        - Y:     shape (m, 1)
        - theta: shape (n + 1, 1)
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lambda_: float = 1.0,
        normalize: bool = True,
        seed: int | None = None,
    ) -> None:
        reg_lambda = self._validate_lambda(lambda_)
        if not isinstance(normalize, bool):
            raise ValueError(f"normalize phải là kiểu bool, nhận được {normalize!r}.")

        x_raw = self._validate_x(x, expected_features=None)
        y_valid = self._validate_y(y, expected_samples=x_raw.shape[0])

        self.X_raw = x_raw
        self.lambda_ = reg_lambda
        self.normalize = normalize

        if self.normalize:
            self._mean, self._std = self._fit_scaler(self.X_raw)
            x_processed = self._apply_scaler(self.X_raw, self._mean, self._std)
        else:
            self._mean, self._std = None, None
            x_processed = self.X_raw.copy()

        super().__init__(x_processed, y_valid, seed=seed)

    @staticmethod
    def _validate_lambda(lambda_: float) -> float:
        if (
            not isinstance(lambda_, (int, float, np.integer, np.floating))
            or isinstance(lambda_, (bool, np.bool_))
            or not np.isfinite(lambda_)
            or lambda_ < 0
        ):
            raise ValueError(f"lambda_ phải là số hữu hạn không âm, nhận được {lambda_!r}.")
        return float(lambda_)

    @staticmethod
    def _fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.mean(x, axis=0, keepdims=True)
        std = np.std(x, axis=0, keepdims=True)
        std = np.where(std == 0.0, 1.0, std)
        return mean, std

    @staticmethod
    def _apply_scaler(
        x: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> np.ndarray:
        scaled = (x - mean) / std
        if not np.all(np.isfinite(scaled)):
            raise ValueError("Chuẩn hóa đặc trưng tạo ra NaN hoặc inf.")
        return scaled

    def _transform(self, x_valid: np.ndarray) -> np.ndarray:
        if self.normalize:
            assert self._mean is not None and self._std is not None
            return self._apply_scaler(x_valid, self._mean, self._std)
        return x_valid

    def predict(self, x: np.ndarray | None = None) -> np.ndarray:
        """Dự đoán trên train hoặc trên X mới ở thang đo dữ liệu gốc."""
        if x is None:
            return super().predict()
        x_valid = self._validate_x(x, expected_features=self.X_raw.shape[1])
        return super().predict(self._transform(x_valid))

    def computeCost(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        lambda_: float | None = None,
        include_reg: bool = True,
    ) -> float:
        """Tính MSE/2, tùy chọn cộng thành phần phạt L1."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        if not isinstance(include_reg, bool):
            raise ValueError(f"include_reg phải là bool, nhận được {include_reg!r}.")

        reg_lambda = self.lambda_ if lambda_ is None else self._validate_lambda(lambda_)
        if x is None:
            base_cost = super().computeCost()
            m = self.m
        else:
            x_valid = self._validate_x(x, expected_features=self.X_raw.shape[1])
            y_valid = self._validate_y(y, expected_samples=x_valid.shape[0])
            base_cost = super().computeCost(self._transform(x_valid), y_valid)
            m = y_valid.shape[0]

        if not include_reg or reg_lambda == 0.0:
            return base_cost
        reg_cost = (reg_lambda / m) * float(np.sum(np.abs(self.theta[1:])))
        return float(base_cost + reg_cost)

    def GradientDescent(
        self,
        alpha: float = 0.02,
        iterations: int = 5000,
        tol: float | None = 1e-12,
        lambda_: float | None = None,
        verbose: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Huấn luyện bằng Proximal Batch Gradient Descent.

        Soft-thresholding được áp dụng lên theta[1:] sau bước gradient; theta[0]
        là bias nên không bị phạt L1.
        """
        reg_lambda = self.lambda_ if lambda_ is None else self._validate_lambda(lambda_)
        if (
            not isinstance(alpha, (int, float, np.integer, np.floating))
            or isinstance(alpha, (bool, np.bool_))
            or not np.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError(f"alpha phải là số hữu hạn lớn hơn 0, nhận được {alpha!r}.")
        if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations <= 0:
            raise ValueError(f"iterations phải là số nguyên lớn hơn 0, nhận được {iterations!r}.")
        if tol is not None and (
            not isinstance(tol, (int, float, np.integer, np.floating))
            or isinstance(tol, (bool, np.bool_))
            or not np.isfinite(tol)
            or tol < 0
        ):
            raise ValueError(f"tol phải là None hoặc số hữu hạn không âm, nhận được {tol!r}.")

        theta = self.theta.copy()
        X_b, Y = self.X_b, self.Y
        X_b_T = X_b.T
        m = Y.shape[0]
        J_hist = np.zeros((iterations, 2), dtype=float)

        def cost_value(current_theta: np.ndarray) -> float:
            residual = X_b @ current_theta - Y
            mse_half = float(np.sum(residual ** 2) / (2.0 * m))
            penalty = (reg_lambda / m) * float(np.sum(np.abs(current_theta[1:])))
            return mse_half + penalty

        pre_cost = cost_value(theta)
        if not np.isfinite(pre_cost):
            raise FloatingPointError("Cost ban đầu không hữu hạn; kiểm tra dữ liệu và theta.")

        threshold = float(alpha) * reg_lambda / m
        for i in range(iterations):
            with np.errstate(over="ignore", invalid="ignore"):
                error = X_b @ theta - Y
                gradient = (X_b_T @ error) / m
                candidate = theta - float(alpha) * gradient
                # Proximal operator của L1 (không tác động lên bias theta_0).
                candidate[1:] = np.sign(candidate[1:]) * np.maximum(
                    np.abs(candidate[1:]) - threshold, 0.0
                )
                cost = cost_value(candidate)

            if not np.isfinite(cost) or not np.all(np.isfinite(candidate)):
                raise FloatingPointError(
                    f"Lasso bị phân kỳ tại iteration {i}; hãy giảm alpha hoặc chuẩn hóa dữ liệu."
                )

            theta = candidate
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
        self.lambda_ = reg_lambda
        return self.theta, J_hist

    def get_original_params(self) -> np.ndarray:
        """Quy đổi theta về thang đo Feature ban đầu."""
        if not self.normalize:
            return self.theta.copy()
        assert self._mean is not None and self._std is not None
        coef = self.theta[1:, 0] / self._std.ravel()
        intercept = self.theta[0, 0] - float(np.sum(coef * self._mean.ravel()))
        return np.concatenate(([intercept], coef)).reshape(-1, 1)
