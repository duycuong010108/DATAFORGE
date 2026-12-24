from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement

import numpy as np

from . import LinearRegression

class Polynomial_Regression(LinearRegression.Linear_Regression):
    """Mô hình Hồi quy đa thức (Polynomial Regression), kế thừa Linear_Regression.

    Biến đổi đặc trưng gốc X (shape (m, n_features_in)) thành không gian đa thức:
        Phi(X) = [x_1, ..., x_n, x_1^2, x_1*x_2, ..., x_n^d]  (chưa gồm cột bias)
    Sau đó giải bài toán hồi quy tuyến tính:
        h_theta(X) = Phi(X)_b @ theta

    Hàm mất mát (MSE/2 kèm tùy chọn L2 Regularization / Ridge):
        J(theta) = (1 / (2 * m)) * sum((h_theta(X) - Y)^2)
                 + (lambda_ / (2 * m)) * sum(theta[1:]^2)
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        degree: int = 2,
        include_interaction: bool = True,
        normalize: bool = True,
        seed: int | None = None,
    ) -> None:
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
            raise ValueError(
                f"degree phải là số nguyên lớn hơn hoặc bằng 1, nhận được {degree!r}."
            )
        if not isinstance(include_interaction, bool):
            raise ValueError(
                f"include_interaction phải là kiểu bool, nhận được {include_interaction!r}."
            )
        if not isinstance(normalize, bool):
            raise ValueError(
                f"normalize phải là kiểu bool, nhận được {normalize!r}."
            )

        x_raw = self._validate_x(x, expected_features=None)
        y_valid = self._validate_y(y, expected_samples=x_raw.shape[0])

        self.X_raw = x_raw # feature ban đầu chưa ở mộng
        self.n_features_in = x_raw.shape[1] # số lượng feature ban đầu
        self.degree = degree
        self.include_interaction = include_interaction # có tạo feature tương tác hay không
        self.normalize = normalize # có chuẩn hóa hay không

        # Tạo tổ hợp bậc đa thức (từ bậc 1 đến degree; bias do Linear_Regression thêm)
        self._combinations = self._build_combinations(
            self.n_features_in, self.degree, self.include_interaction
        )
        self.feature_names = [self._format_term(comb) for comb in self._combinations]

        # Bước 1: Chuẩn hóa dữ liệu gốc (nếu bật) để hạn chế tràn số khi nâng lũy thừa
        if self.normalize:
            self._raw_mean, self._raw_std = self._fit_scaler(x_raw)
            x_base = self._apply_scaler(x_raw, self._raw_mean, self._raw_std)
        else:
            self._raw_mean, self._raw_std = None, None
            x_base = x_raw

        # Bước 2: Mở rộng sang không gian đặc trưng đa thức
        x_poly = self._poly_transform(x_base)

        # Bước 3: Chuẩn hóa các cột đa thức để Gradient Descent hội tụ tốt hơn
        if self.normalize:
            self._poly_mean, self._poly_std = self._fit_scaler(x_poly)
            x_processed = self._apply_scaler(x_poly, self._poly_mean, self._poly_std)
        else:
            self._poly_mean, self._poly_std = None, None
            x_processed = x_poly

        # Khởi tạo lớp cha với ma trận đặc trưng đa thức đã xử lý:
        #   - self.X: ma trận Phi(X) đã xử lý, shape (m, n_poly)
        #   - self.n: số đặc trưng đa thức sau mở rộng (n_poly)
        super().__init__(x_processed, y_valid, seed=seed)

    @staticmethod
    def _build_combinations(
        n_features: int,
        degree: int,
        include_interaction: bool,
    ) -> list[tuple[int, ...]]:
        combos: list[tuple[int, ...]] = []
        for d in range(1, degree + 1):
            if include_interaction:
                combos.extend(combinations_with_replacement(range(n_features), d))
            else:
                combos.extend((j,) * d for j in range(n_features))
        return combos

    @staticmethod
    def _format_term(comb: tuple[int, ...]) -> str:
        counts = Counter(comb)
        parts = [
            f"x{idx + 1}^{exp}" if exp > 1 else f"x{idx + 1}"
            for idx, exp in counts.items()
        ]
        return "*".join(parts)

    @staticmethod
    def _fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.mean(x, axis=0, keepdims=True)
        std = np.std(x, axis=0, keepdims=True)
        # Tránh chia cho 0 nếu có cột là hằng số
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

    @staticmethod
    def _validate_lambda(lambda_: float) -> None:
        if (
            not isinstance(lambda_, (int, float))
            or isinstance(lambda_, bool)
            or not np.isfinite(lambda_)
            or lambda_ < 0
        ):
            raise ValueError(
                f"lambda_ phải là số hữu hạn không âm, nhận được {lambda_!r}."
            )

    def _poly_transform(self, x: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            cols = [
                np.prod(x[:, comb], axis=1, keepdims=True)
                for comb in self._combinations
            ]
            x_poly = np.hstack(cols)

        if not np.all(np.isfinite(x_poly)):
            raise ValueError(
                "Đặc trưng đa thức bị tràn số (NaN hoặc inf). "
                "Hãy bật normalize=True hoặc giảm bậc đa thức (degree)."
            )
        return x_poly

    def _transform(self, x_valid: np.ndarray) -> np.ndarray:
        if self.normalize:
            assert self._raw_mean is not None and self._raw_std is not None
            assert self._poly_mean is not None and self._poly_std is not None
            x_base = self._apply_scaler(x_valid, self._raw_mean, self._raw_std)
            x_poly = self._poly_transform(x_base)
            return self._apply_scaler(x_poly, self._poly_mean, self._poly_std)
        return self._poly_transform(x_valid)

    def predict(self, x: np.ndarray | None = None) -> np.ndarray:
        """Dự đoán đầu ra cho dữ liệu gốc x (tự động mở rộng đa thức và chuẩn hóa)."""
        if x is None:
            return super().predict()

        x_valid = self._validate_x(x, expected_features=self.n_features_in)
        x_processed = self._transform(x_valid)
        return super().predict(x_processed)

    def computeCost(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        lambda_: float = 0.0,
    ) -> float:
        """Tính hàm mất mát MSE/2 trên tập train hoặc tập đánh giá (hỗ trợ L2)."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        self._validate_lambda(lambda_)

        if x is None and y is None:
            base_cost = super().computeCost()
            m = self.m
        else:
            x_valid = self._validate_x(x, expected_features=self.n_features_in)
            y_true = self._validate_y(y, expected_samples=x_valid.shape[0])
            x_processed = self._transform(x_valid)
            base_cost = super().computeCost(x_processed, y_true)
            m = y_true.shape[0]

        if lambda_ == 0.0:
            return base_cost

        with np.errstate(over="ignore", invalid="ignore"):
            reg_cost = (lambda_ / (2.0 * m)) * float(np.sum(self.theta[1:] ** 2))
        return base_cost + reg_cost

    def GradientDescent(
        self,
        alpha: float = 0.02,
        iterations: int = 5000,
        tol: float | None = 1e-12,
        lambda_: float = 0.0,
        verbose: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Huấn luyện theta bằng Batch Gradient Descent (có thể bật L2 qua lambda_)."""
        self._validate_lambda(lambda_)
        if lambda_ == 0.0:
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
                (np.sum(error ** 2) + lambda_ * np.sum(theta[1:] ** 2)) / (2.0 * m)
            )

        if not np.isfinite(pre_cost):
            raise FloatingPointError(
                f"Cost ban đầu không hữu hạn (J={pre_cost}). "
                "Kiểm tra lại scale dữ liệu hoặc giá trị khởi tạo theta."
            )

        for i in range(iterations):
            with np.errstate(over="ignore", invalid="ignore"):
                reg_theta = theta.copy()
                reg_theta[0, 0] = 0.0  # không áp dụng regularization lên bias theta_0
                gradient = (X_b_T @ error + lambda_ * reg_theta) / m
                new_theta = theta - alpha * gradient
                new_error = X_b @ new_theta - Y
                cost = float(
                    (np.sum(new_error ** 2) + lambda_ * np.sum(new_theta[1:] ** 2))
                    / (2.0 * m)
                )

            if not np.isfinite(cost):
                raise FloatingPointError(
                    f"Hàm mất mát bị phân kỳ (J={cost}) tại iteration {i}. "
                    "Hãy giảm learning rate (alpha) hoặc kiểm tra Feature Scaling."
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
        return self.theta, J_hist

