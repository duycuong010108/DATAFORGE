from __future__ import annotations

import numpy as np


class Logistic_Regression:
    """Mô hình Hồi quy Logistic (Binary Classification) có tùy chọn điều chuẩn L2.

    Giả thuyết (hypothesis):
        h_theta(X) = sigmoid(X_b @ theta) = 1 / (1 + exp(-X_b @ theta))

    Hàm mất mát (Binary Cross-Entropy + L2 penalty, không phạt bias theta_0):
        J(theta) = -(1 / m) * sum(Y * log(h) + (1 - Y) * log(1 - h))
                 + (lambda_ / (2 * m)) * sum(theta[1:]^2)

    Dạng ổn định số học (tránh log(0) và tràn số exp):
        -[y * log(sigmoid(z)) + (1 - y) * log(1 - sigmoid(z))]
            = logaddexp(0, z) - y * z,  với z = X_b @ theta

    Gradient:
        dJ / dtheta = (1 / m) * (X_b^T @ (sigmoid(X_b @ theta) - Y) + lambda_ * theta_reg)
        trong đó theta_reg = [0, theta_1, ..., theta_n]^T.

    Trong đó:
        - X:       shape (m, n) với m mẫu, n feature (đã chuẩn hóa nếu normalize=True)
        - X_raw:   shape (m, n) dữ liệu gốc ban đầu
        - X_b:     shape (m, n + 1), đã ghép cột bias = 1 ở đầu
        - theta:   shape (n + 1, 1), với theta[0] là bias (theta_0)
        - Y:       shape (m, 1), chỉ nhận giá trị nhãn nhị phân 0 hoặc 1
        - lambda_: hệ số điều chuẩn L2 (>= 0); mặc định 0.0 (Logistic Regression thuần)
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lambda_: float = 0.0,
        normalize: bool = True,
        seed: int | None = None,
    ) -> None:
        self._validate_lambda(lambda_)
        if not isinstance(normalize, bool):
            raise ValueError(
                f"normalize phải là kiểu bool, nhận được {normalize!r}."
            )

        self.X_raw = self._validate_x(x, expected_features=None)
        self.Y = self._validate_y(y, expected_samples=self.X_raw.shape[0])

        self.m, self.n = self.X_raw.shape
        self.lambda_ = float(lambda_)
        self.normalize = normalize

        if self.normalize:
            self._mean, self._std = self._fit_scaler(self.X_raw)
            self.X = self._apply_scaler(self.X_raw, self._mean, self._std)
        else:
            self._mean, self._std = None, None
            self.X = self.X_raw.copy()

        self.X_b = self._add_bias(self.X)

        # Khởi tạo ngẫu nhiên bộ tham số theta từ phân phối chuẩn N(0, 1)
        self.rng = np.random.default_rng(seed)
        self.theta = self.rng.standard_normal((self.n + 1, 1))
        self.J_hist: np.ndarray | None = None

    @staticmethod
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

        if not np.all((arr == 0.0) | (arr == 1.0)):
            raise ValueError(
                "y cho bài toán Logistic Regression nhị phân chỉ được chứa giá trị 0 hoặc 1."
            )
        return arr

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

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not np.isfinite(threshold)
            or not (0.0 <= threshold <= 1.0)
        ):
            raise ValueError(
                f"threshold phải là số hữu hạn trong đoạn [0, 1], nhận được {threshold!r}."
            )
        return float(threshold)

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
    def _add_bias(x: np.ndarray) -> np.ndarray:
        ones = np.ones((x.shape[0], 1), dtype=float)
        return np.hstack((ones, x))

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """Tính hàm sigmoid theo cách ổn định số học (không tràn exp khi |z| lớn)."""
        z_arr = np.asarray(z, dtype=float)
        out = np.empty_like(z_arr, dtype=float)
        pos = z_arr >= 0.0
        with np.errstate(over="ignore", under="ignore"):
            out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
            exp_z = np.exp(z_arr[~pos])
            out[~pos] = exp_z / (1.0 + exp_z)
        return out

    def _prepare_x_b(self, x: np.ndarray) -> np.ndarray:
        x_valid = self._validate_x(x, expected_features=self.n)
        if self.normalize:
            assert self._mean is not None and self._std is not None
            x_valid = self._apply_scaler(x_valid, self._mean, self._std)
        return self._add_bias(x_valid)

    @staticmethod
    def _compute_cost_from_z(
        z: np.ndarray,
        y_true: np.ndarray,
        theta: np.ndarray,
        reg_lambda: float,
        include_reg: bool,
    ) -> float:
        m = y_true.shape[0]
        with np.errstate(over="ignore", invalid="ignore"):
            bce = float(np.mean(np.logaddexp(0.0, z) - y_true * z))
            if not include_reg or reg_lambda == 0.0:
                return bce
            reg_term = float((reg_lambda / (2.0 * m)) * np.sum(theta[1:] ** 2))
            return bce + reg_term

    def predict_proba(self, x: np.ndarray | None = None) -> np.ndarray:
        """Tính xác suất P(y = 1 | x) = sigmoid(X_b @ theta).

        - Không truyền x: tính trên tập huấn luyện (self.X_raw).
        - Có truyền x mới (vd: X_val, X_test): tự động kiểm tra và chuẩn hóa (nếu bật).
        """
        x_b = self.X_b if x is None else self._prepare_x_b(x)
        return self._sigmoid(x_b @ self.theta)

    def predict(
        self,
        x: np.ndarray | None = None,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """Dự đoán nhãn nhị phân 0 hoặc 1 dựa trên ngưỡng xác suất threshold."""
        thresh = self._validate_threshold(threshold)
        probs = self.predict_proba(x)
        return (probs >= thresh).astype(int)

    def computeCost(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        include_reg: bool = True,
        lambda_: float | None = None,
    ) -> float:
        """Tính hàm mất mát Binary Cross-Entropy (kèm L2 nếu bật).

        - Không truyền x, y: tính trên tập huấn luyện.
        - Truyền đủ cả x và y: tính trên tập đánh giá (vd: X_val, Y_val).
        - include_reg=False: chỉ tính Log-loss thuần (nên dùng khi so sánh các lambda_).
        - lambda_: nếu None sẽ dùng self.lambda_.
        """
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")
        if not isinstance(include_reg, bool):
            raise ValueError(
                f"include_reg phải là kiểu bool, nhận được {include_reg!r}."
            )

        if lambda_ is None:
            reg_lambda = self.lambda_
        else:
            self._validate_lambda(lambda_)
            reg_lambda = float(lambda_)

        if x is None and y is None:
            z = self.X_b @ self.theta
            y_true = self.Y
        else:
            x_b = self._prepare_x_b(x)  # type: ignore[arg-type]
            y_true = self._validate_y(y, expected_samples=x_b.shape[0])
            z = x_b @ self.theta

        return self._compute_cost_from_z(z, y_true, self.theta, reg_lambda, include_reg)

    def GradientDescent(
        self,
        alpha: float = 0.1,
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
            raise ValueError(
                f"alpha phải là số hữu hạn lớn hơn 0, nhận được {alpha!r}."
            )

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
        m = self.m
        lam = self.lambda_
        X_b = self.X_b
        X_b_T = X_b.T
        Y = self.Y

        with np.errstate(over="ignore", invalid="ignore"):
            z = X_b @ theta
        pre_cost = self._compute_cost_from_z(z, Y, theta, lam, include_reg=(lam > 0.0))

        if not np.isfinite(pre_cost):
            raise FloatingPointError(
                f"Cost ban đầu không hữu hạn (J={pre_cost}). "
                "Kiểm tra lại scale dữ liệu hoặc giá trị khởi tạo theta."
            )

        for i in range(iterations):
            with np.errstate(over="ignore", invalid="ignore"):
                error = self._sigmoid(z) - Y
                reg_theta = theta.copy()
                reg_theta[0, 0] = 0.0  # không áp dụng L2 lên bias theta_0
                gradient = (X_b_T @ error + lam * reg_theta) / m
                new_theta = theta - alpha * gradient
                new_z = X_b @ new_theta

            cost = self._compute_cost_from_z(
                new_z, Y, new_theta, lam, include_reg=(lam > 0.0)
            )

            if not np.isfinite(cost):
                raise FloatingPointError(
                    f"Hàm mất mát bị phân kỳ (J={cost}) tại iteration {i}. "
                    "Hãy giảm learning rate (alpha) hoặc bật normalize=True."
                )

            theta = new_theta
            z = new_z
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

    def get_original_theta(self) -> np.ndarray:
        """Quy đổi bộ tham số self.theta về không gian đặc trưng gốc (chưa chuẩn hóa).

        Nếu normalize=False, trả về bản sao của self.theta.
        """
        if not self.normalize:
            return self.theta.copy()

        assert self._mean is not None and self._std is not None
        mean = self._mean.ravel()
        std = self._std.ravel()

        theta_orig = np.empty_like(self.theta)
        coef_orig = self.theta[1:, 0] / std
        intercept_orig = self.theta[0, 0] - float(np.sum(coef_orig * mean))

        theta_orig[0, 0] = intercept_orig
        theta_orig[1:, 0] = coef_orig
        return theta_orig

    def accuracy(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        threshold: float = 0.5,
    ) -> float:
        """Tính độ chính xác (Accuracy) trên tập train hoặc tập đánh giá."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")

        y_pred = self.predict(x, threshold=threshold)
        if x is None and y is None:
            y_true = self.Y
        else:
            y_true = self._validate_y(y, expected_samples=y_pred.shape[0])

        return float(np.mean(y_pred == y_true))

    def evaluate(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        threshold: float = 0.5,
    ) -> dict[str, float | int]:
        """Tính Accuracy, Precision, Recall, F1 và ma trận nhầm lẫn (TP, FP, TN, FN)."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")

        y_pred = self.predict(x, threshold=threshold)
        if x is None and y is None:
            y_true = self.Y.astype(int)
        else:
            y_true = self._validate_y(y, expected_samples=y_pred.shape[0]).astype(int)

        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))

        acc = (tp + tn) / y_true.shape[0]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }

