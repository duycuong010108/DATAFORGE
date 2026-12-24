from __future__ import annotations

import numpy as np

from . import LinearRegression

class Ridge_Regression(LinearRegression.Linear_Regression):
    """Mô hình Hồi quy Ridge (Linear Regression với điều chuẩn L2).

    Giả thuyết (hypothesis):
        h_theta(X) = theta_0 + theta_1 * x_1 + ... + theta_n * x_n = X_b @ theta

    Hàm mất mát (MSE / 2 kèm thành phần phạt L2, không phạt bias theta_0):
        J(theta) = (1 / (2 * m)) * sum((h_theta(X) - Y)^2)
                 + (lambda_ / (2 * m)) * sum(theta[1:]^2)

    Gradient:
        dJ / dtheta = (1 / m) * (X_b.T @ (X_b @ theta - Y) + lambda_ * theta_reg)
        với theta_reg = [0, theta_1, ..., theta_n].T

    Nghiệm giải tích (Closed-form / Normal Equation):
        theta = (X_b.T @ X_b + lambda_ * L)^(-1) @ X_b.T @ Y
        với L = diag(0, 1, ..., 1) kích thước (n + 1, n + 1)

    Trong đó:
        - X_raw: shape (m, n), dữ liệu gốc chưa chuẩn hóa
        - X:     shape (m, n), dữ liệu đã chuẩn hóa (nếu normalize=True)
        - X_b:   shape (m, n + 1), đã ghép cột bias = 1 ở đầu
        - theta: shape (n + 1, 1), với theta[0] là bias (theta_0)
        - Y:     shape (m, 1)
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
            raise ValueError(
                f"normalize phải là kiểu bool, nhận được {normalize!r}."
            )

        x_raw = self._validate_x(x, expected_features=None)
        y_valid = self._validate_y(y, expected_samples=x_raw.shape[0])

        self.X_raw = x_raw
        self.lambda_ = reg_lambda
        self.normalize = normalize

        # Chuẩn hóa Z-score giúp L2 phạt công bằng giữa các đặc trưng khác thang đo
        if self.normalize:
            self._mean, self._std = self._fit_scaler(x_raw)
            x_processed = self._apply_scaler(x_raw, self._mean, self._std)
        else:
            self._mean, self._std = None, None
            x_processed = x_raw

        super().__init__(x_processed, y_valid, seed=seed)

    @staticmethod
    def _validate_lambda(lambda_: float) -> float:
        if (
            not isinstance(lambda_, (int, float))
            or isinstance(lambda_, bool)
            or not np.isfinite(lambda_)
            or lambda_ < 0
        ):
            raise ValueError(
                f"lambda_ phải là số hữu hạn không âm, nhận được {lambda_!r}."
            )
        return float(lambda_)

    @staticmethod
    def _fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.mean(x, axis=0, keepdims=True)
        std = np.std(x, axis=0, keepdims=True)
        # Tránh chia cho 0 đối với cột hằng số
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
            raise ValueError(
                "Chuẩn hóa đặc trưng tạo ra giá trị NaN hoặc inf. "
                "Hãy kiểm tra lại độ lớn dữ liệu đầu vào."
            )
        return scaled

    def _transform(self, x_valid: np.ndarray) -> np.ndarray:
        if self.normalize:
            assert self._mean is not None and self._std is not None
            return self._apply_scaler(x_valid, self._mean, self._std)
        return x_valid

    def predict(self, x: np.ndarray | None = None) -> np.ndarray:
        """Tính giá trị dự đoán h_theta(X) trên tập train hoặc dữ liệu gốc x mới."""
        if x is None:
            return super().predict()

        x_valid = self._validate_x(x, expected_features=self.n)
        x_processed = self._transform(x_valid)
        return super().predict(x_processed)

    def computeCost(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        lambda_: float | None = None,
        include_reg: bool = True,
    ) -> float:
        """Tính hàm mất mát J(theta) trên tập train hoặc tập đánh giá.

        Tham số:
            - x, y:        bỏ trống cả hai để tính trên tập train, hoặc truyền đủ cả hai.
            - lambda_:     mặc định None sẽ dùng self.lambda_.
            - include_reg: đặt False khi muốn lấy MSE/2 thuần (vd: so sánh trên tập validation).
        """
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        if not isinstance(include_reg, bool):
            raise ValueError(
                f"include_reg phải là kiểu bool, nhận được {include_reg!r}."
            )

        reg_lambda = self.lambda_ if lambda_ is None else self._validate_lambda(lambda_)

        if x is None and y is None:
            base_cost = super().computeCost()
            m = self.m
        else:
            x_valid = self._validate_x(x, expected_features=self.n)
            y_true = self._validate_y(y, expected_samples=x_valid.shape[0])
            x_processed = self._transform(x_valid)
            base_cost = super().computeCost(x_processed, y_true)
            m = y_true.shape[0]

        if not include_reg or reg_lambda == 0.0:
            return base_cost

        with np.errstate(over="ignore", invalid="ignore"):
            reg_cost = (reg_lambda / (2.0 * m)) * float(np.sum(self.theta[1:] ** 2))
        return base_cost + reg_cost

    def GradientDescent(
        self,
        alpha: float = 0.02,
        iterations: int = 5000,
        tol: float | None = 1e-12,
        lambda_: float | None = None,
        verbose: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Huấn luyện theta bằng Batch Gradient Descent có điều chuẩn L2.

        Nếu truyền lambda_, self.lambda_ sẽ được cập nhật theo giá trị mới.
        Trả về:
            - self.theta: shape (n + 1, 1) sau khi huấn luyện
            - J_hist:     shape (iterations, 2), cột 0 là iteration, cột 1 là J(theta)
        """
        reg_lambda = self.lambda_ if lambda_ is None else self._validate_lambda(lambda_)

        if reg_lambda == 0.0:
            self.lambda_ = 0.0
            return super().GradientDescent(
                alpha=alpha,
                iterations=iterations,
                tol=tol,
                verbose=verbose,
            )

        if (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not np.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError(f"alpha phải là số hữu hạn lớn hơn 0, nhận được {alpha!r}.")

        if (
            not isinstance(iterations, int)
            or isinstance(iterations, bool)
            or iterations <= 0
        ):
            raise ValueError(
                f"iterations phải là số nguyên lớn hơn 0, nhận được {iterations!r}."
            )

        if tol is not None and (
            not isinstance(tol, (int, float))
            or isinstance(tol, bool)
            or not np.isfinite(tol)
            or tol < 0
        ):
            raise ValueError(
                f"tol phải là None hoặc số hữu hạn không âm, nhận được {tol!r}."
            )

        theta = self.theta.copy()
        J_hist = np.zeros((iterations, 2), dtype=float)
        m = self.Y.shape[0]
        X_b = self.X_b
        X_b_T = X_b.T
        Y = self.Y

        with np.errstate(over="ignore", invalid="ignore"):
            error = X_b @ theta - Y
            pre_cost = float(
                (np.sum(error ** 2) + reg_lambda * np.sum(theta[1:] ** 2)) / (2.0 * m)
            )

        if not np.isfinite(pre_cost):
            raise FloatingPointError(
                f"Cost ban đầu không hữu hạn (J={pre_cost}). "
                "Kiểm tra lại scale dữ liệu hoặc giá trị khởi tạo theta."
            )

        for i in range(iterations):
            with np.errstate(over="ignore", invalid="ignore"):
                reg_theta = theta.copy()
                reg_theta[0, 0] = 0.0  # không phạt bias theta_0
                gradient = (X_b_T @ error + reg_lambda * reg_theta) / m
                new_theta = theta - alpha * gradient
                new_error = X_b @ new_theta - Y
                cost = float(
                    (np.sum(new_error ** 2) + reg_lambda * np.sum(new_theta[1:] ** 2))
                    / (2.0 * m)
                )

            if not np.isfinite(cost):
                raise FloatingPointError(
                    f"Hàm mất mát bị phân kỳ (J={cost}) tại iteration {i}. "
                    "Hãy giảm learning rate (alpha), tăng/giảm lambda_ hoặc bật normalize=True."
                )

            theta = new_theta
            error = new_error
            J_hist[i, 0] = i
            J_hist[i, 1] = cost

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

    def NormalEquation(self, lambda_: float | None = None) -> np.ndarray:
        """Tìm nghiệm giải tích chính xác của Ridge Regression.

        Với lambda_ > 0, ma trận (X_b.T @ X_b + lambda_ * L) luôn khả nghịch ngay cả
        khi dữ liệu bị đa cộng tuyến hoặc số đặc trưng lớn hơn số mẫu.
        """
        reg_lambda = self.lambda_ if lambda_ is None else self._validate_lambda(lambda_)

        reg_matrix = np.eye(self.n + 1, dtype=float)
        reg_matrix[0, 0] = 0.0  # không phạt bias theta_0

        with np.errstate(over="ignore", invalid="ignore"):
            A = self.X_b.T @ self.X_b + reg_lambda * reg_matrix
            b = self.X_b.T @ self.Y

        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
            raise FloatingPointError(
                "Không thể tạo hệ phương trình chuẩn hữu hạn. "
                "Hãy bật normalize=True hoặc kiểm tra dữ liệu đầu vào."
            )

        try:
            theta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            # Dự phòng khi lambda_ == 0 và X_b.T @ X_b suy biến
            theta = np.linalg.pinv(A) @ b

        if not np.all(np.isfinite(theta)):
            raise FloatingPointError(
                "Nghiệm giải tích tạo ra giá trị NaN hoặc inf."
            )

        self.theta = theta
        self.lambda_ = reg_lambda
        self.J_hist = None
        return self.theta

    def get_original_params(self) -> np.ndarray:
        """Quy đổi bộ tham số theta về thang đo dữ liệu gốc (shape (n + 1, 1))."""
        if not self.normalize:
            return self.theta.copy()

        assert self._mean is not None and self._std is not None
        with np.errstate(over="ignore", invalid="ignore"):
            w_orig = self.theta[1:] / self._std.T
            bias_orig = self.theta[0:1] - self._mean @ w_orig
            params = np.vstack((bias_orig, w_orig))

        if not np.all(np.isfinite(params)):
            raise FloatingPointError(
                "Không thể quy đổi tham số về thang đo gốc do tràn số."
            )
        return params
