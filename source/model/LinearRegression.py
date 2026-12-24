from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement

import numpy as np


class Linear_Regression:
    """Mô hình Hồi quy tuyến tính (Linear Regression).

    Giả thuyết (hypothesis):
        h_theta(X) = theta_0 + theta_1 * x_1 + ... + theta_n * x_n = X_b @ theta

    Hàm mất mát (Mean Squared Error / 2):
        J(theta) = (1 / (2 * m)) * sum((h_theta(X) - Y)^2)

    Trong đó:
        - X:     shape (m, n) với m mẫu, n feature
        - X_b:   shape (m, n + 1), đã ghép cột bias = 1 ở đầu
        - theta: shape (n + 1, 1), với theta[0] là bias (theta_0)
        - Y:     shape (m, 1)
    """
    """
    attribute:
        self.X : feature
        self.Y : target
        self.m, self.n : kích thước X
        self.X_b : feature sau khi thêm bias
    """

    def __init__(
        self,
        x: np.ndarray, 
        y: np.ndarray, 
        seed: int | None = None,
    ) -> None:
        self.X = self._validate_x(x, expected_features=None)
        self.Y = self._validate_y(y, expected_samples=self.X.shape[0])

        self.m, self.n = self.X.shape
        self.X_b = self._add_bias(self.X)

        # Khởi tạo ngẫu nhiên bộ tham số theta từ phân phối chuẩn N(0, 1)
        self.rng = np.random.default_rng(seed)
        self.theta = self.rng.standard_normal((self.n + 1, 1))
        self.J_hist: np.ndarray | None = None

    @staticmethod
    # kiểm tra dữ liệu có phải kiểu int hay không -> trả về np.array cho data
    def _to_float_array(data: object, name: str) -> np.ndarray:
        try:
            arr = np.asarray(data, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} phải chỉ chứa dữ liệu kiểu số hợp lệ.") from exc

        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"{name} chứa giá trị NaN hoặc vô cực (inf/-inf). "
                "Hãy xử lý dữ liệu trước khi đưa vào mô hình."
            )
        return arr

    @classmethod
    # kiểm tra và chuẩn hóa feature 
    def _validate_x(cls, x: object, expected_features: int | None) -> np.ndarray:
        arr = cls._to_float_array(x, "x")

        if arr.ndim == 1:
            if expected_features is None or expected_features == 1:
                arr = arr.reshape(-1, 1)
            else:
                raise ValueError(
                    f"x phải là mảng 2D có shape (m, {expected_features}). "
                    "Nếu chỉ dự đoán 1 mẫu, hãy reshape thành (1, n)."
                )
        elif arr.ndim != 2:
            raise ValueError(
                f"x phải là mảng 1D hoặc 2D, nhận được shape {arr.shape}."
            )

        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"x không được rỗng (nhận được shape {arr.shape}).")

        if expected_features is not None and arr.shape[1] != expected_features:
            raise ValueError(
                f"Số lượng feature không khớp: mô hình cần {expected_features}, "
                f"nhận được {arr.shape[1]}."
            )
        return arr

    @classmethod
    # kiểm tra và chuẩn hóa target
    def _validate_y(cls, y: object, expected_samples: int) -> np.ndarray:
        arr = cls._to_float_array(y, "y")

        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim == 2:
            if arr.shape[1] != 1:
                raise ValueError(
                    "y phải có 1 cột output (shape (m, 1) hoặc (m,)), "
                    f"nhận được shape {arr.shape}."
                )
        else:
            raise ValueError(
                f"y phải là mảng 1D hoặc 2D, nhận được shape {arr.shape}."
            )

        if arr.shape[0] != expected_samples:
            raise ValueError(
                f"Số mẫu của x ({expected_samples}) và y ({arr.shape[0]}) không khớp."
            )
        return arr

    @staticmethod
    def _add_bias(x: np.ndarray) -> np.ndarray:
        ones = np.ones((x.shape[0], 1), dtype=float)
        return np.hstack((ones, x))

    def predict(self, x: np.ndarray | None = None) -> np.ndarray:
        """Tính giá trị dự đoán h_theta(X) = X_b @ theta.

        - Không truyền x: dự đoán trên self.X.
        - Có truyền x mới (vd: X_val, X_test): kiểm tra số feature và dự đoán.
        """
        if x is None:
            x_b = self.X_b
        else:
            x_valid = self._validate_x(x, expected_features=self.n)
            x_b = self._add_bias(x_valid)

        return x_b @ self.theta

    def computeCost(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> float:
        """Tính giá trị hàm mất mát J(theta) = (1 / (2m)) * sum((h_theta(X) - Y)^2).

        - Không truyền x, y: tính trên tập huấn luyện (self.X, self.Y).
        - Truyền đủ cả x và y: tính trên tập đánh giá (vd: X_val, Y_val).
        """
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")

        if x is None and y is None:
            y_pred = self.X_b @ self.theta
            y_true = self.Y
        else:
            x_valid = self._validate_x(x, expected_features=self.n)
            y_true = self._validate_y(y, expected_samples=x_valid.shape[0])
            y_pred = self._add_bias(x_valid) @ self.theta

        m = y_true.shape[0]
        with np.errstate(over="ignore", invalid="ignore"):
            sqr_error = (y_pred - y_true) ** 2
            cost = float(np.sum(sqr_error) / (2.0 * m))
        return cost

    def GradientDescent(
        self,
        alpha: float = 0.02,
        iterations: int = 5000,
        tol: float | None = 1e-12,
        verbose: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Huấn luyện theta bằng Batch Gradient Descent.

        Trả về:
            - self.theta: shape (n + 1, 1) sau khi huấn luyện
            - J_hist:     shape (iterations, 2), cột 0 là chỉ số vòng lặp, cột 1 là J(theta)
        """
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
            pre_cost = float(np.sum(error ** 2) / (2.0 * m))

        if not np.isfinite(pre_cost):
            raise FloatingPointError(
                f"Cost ban đầu không hữu hạn (J={pre_cost}). "
                "Kiểm tra lại scale dữ liệu hoặc giá trị khởi tạo theta."
            )

        for i in range(iterations):
            with np.errstate(over="ignore", invalid="ignore"):
                gradient = (X_b_T @ error) / m
                new_theta = theta - alpha * gradient
                new_error = X_b @ new_theta - Y
                cost = float(np.sum(new_error ** 2) / (2.0 * m))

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

