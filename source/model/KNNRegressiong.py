from __future__ import annotations

import numpy as np


class K_Nearest_Neighbors:
    """Mô hình K-Nearest Neighbors (KNN) cho bài toán Phân loại và Hồi quy.

    Nguyên lý (lazy learning — không có bước tối ưu tham số theta):
        Với mẫu truy vấn x, tìm k mẫu gần nhất N_k(x) trong tập huấn luyện theo
        một thước đo khoảng cách (euclidean, manhattan, minkowski hoặc cosine).

        - Phân loại (task="classification"):
            Bầu chọn theo trọng số: y_hat = argmax_c sum_{i in N_k(x)} w_i * I(y_i = c)
        - Hồi quy (task="regression"):
            Trung bình có trọng số: y_hat = sum_{i in N_k(x)} (w_i * y_i) / sum(w_i)

        Trọng số w_i:
            - weights="uniform":  w_i = 1
            - weights="distance": w_i = 1 / d(x, x_i)
              (nếu có mẫu trùng khớp khoảng cách 0, chỉ các mẫu đó được giữ lại)

    Trong đó:
        - X_raw:    shape (m, n), dữ liệu huấn luyện gốc
        - X:        shape (m, n), dữ liệu đã chuẩn hóa Z-score (nếu normalize=True)
        - Y:        shape (m, 1), nhãn (phân loại) hoặc giá trị thực (hồi quy)
        - classes_: mảng 1D các lớp duy nhất đã sắp xếp (chỉ có khi task="classification")
    """

    _VALID_TASKS = ("classification", "regression")
    _VALID_METRICS = ("euclidean", "manhattan", "minkowski", "cosine")
    _VALID_WEIGHTS = ("uniform", "distance")
    _MAX_BUFFER_ELEMENTS = 5_000_000

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        k: int = 5,
        task: str = "classification",
        metric: str = "euclidean",
        p: float = 2.0,
        weights: str = "uniform",
        normalize: bool = True,
    ) -> None:
        if task not in self._VALID_TASKS:
            raise ValueError(
                f"task phải là một trong {self._VALID_TASKS}, nhận được {task!r}."
            )
        if metric not in self._VALID_METRICS:
            raise ValueError(
                f"metric phải là một trong {self._VALID_METRICS}, nhận được {metric!r}."
            )
        if weights not in self._VALID_WEIGHTS:
            raise ValueError(
                f"weights phải là một trong {self._VALID_WEIGHTS}, nhận được {weights!r}."
            )
        if (
            not isinstance(p, (int, float, np.integer, np.floating))
            or isinstance(p, bool)
            or not np.isfinite(p)
            or p < 1.0
        ):
            raise ValueError(f"p phải là số hữu hạn >= 1, nhận được {p!r}.")
        if not isinstance(normalize, bool):
            raise ValueError(
                f"normalize phải là kiểu bool, nhận được {normalize!r}."
            )

        self.task = task
        self.metric = metric
        self.p = float(p)
        self.weights = weights
        self.normalize = normalize

        self.X_raw = self._validate_x(x, expected_features=None)
        self.m, self.n = self.X_raw.shape
        self.k = self._validate_k(k, max_k=self.m)

        if self.task == "classification":
            self.Y = self._validate_y_classification(y, expected_samples=self.m)
            try:
                self.classes_, y_idx = np.unique(self.Y.ravel(), return_inverse=True)
            except TypeError as exc:
                raise ValueError(
                    "Các nhãn trong y phải cùng kiểu dữ liệu để có thể so sánh."
                ) from exc
            self._y_encoded = y_idx.reshape(-1, 1)
        else:
            self.Y = self._validate_y_regression(y, expected_samples=self.m)
            self.classes_ = None
            self._y_encoded = None

        # Chuẩn hóa Z-score giúp các đặc trưng khác đơn vị đóng góp công bằng vào khoảng cách
        if self.normalize:
            self._mean, self._std = self._fit_scaler(self.X_raw)
            self.X = self._apply_scaler(self.X_raw, self._mean, self._std)
        else:
            self._mean, self._std = None, None
            self.X = self.X_raw.copy()

        self._train_norms: np.ndarray | None = (
            np.linalg.norm(self.X, axis=1) if self.metric == "cosine" else None
        )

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
    def _validate_y_regression(cls, y: object, expected_samples: int) -> np.ndarray:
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
    def _validate_y_classification(y: object, expected_samples: int) -> np.ndarray:
        arr = np.asarray(y)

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

        if arr.dtype.kind in ("f", "c"):
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    "y chứa giá trị NaN hoặc vô cực (inf/-inf). "
                    "Hãy xử lý dữ liệu trước khi đưa vào mô hình."
                )
        elif arr.dtype.kind == "O":
            for val in arr.ravel():
                if val is None:
                    raise ValueError("y chứa giá trị None không hợp lệ.")
                if isinstance(val, (float, np.floating)) and not np.isfinite(val):
                    raise ValueError("y chứa giá trị NaN hoặc vô cực (inf/-inf).")
        elif arr.dtype.kind not in ("i", "u", "b", "U", "S"):
            raise ValueError(f"Kiểu dữ liệu của y không được hỗ trợ: {arr.dtype}.")

        return arr

    @staticmethod
    def _validate_k(k: int, max_k: int) -> int:
        if (
            not isinstance(k, (int, np.integer))
            or isinstance(k, bool)
            or k < 1
            or k > max_k
        ):
            raise ValueError(
                f"k phải là số nguyên trong đoạn [1, {max_k}], nhận được {k!r}."
            )
        return int(k)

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

    def _prepare_x(self, x: np.ndarray) -> np.ndarray:
        x_valid = self._validate_x(x, expected_features=self.n)
        if self.normalize:
            assert self._mean is not None and self._std is not None
            return self._apply_scaler(x_valid, self._mean, self._std)
        return x_valid

    def _compute_batch_distances(self, x_chunk: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            if self.metric == "cosine":
                assert self._train_norms is not None
                q_norm = np.linalg.norm(x_chunk, axis=1, keepdims=True)
                t_norm = self._train_norms[None, :]
                dot = x_chunk @ self.X.T
                denom = q_norm * t_norm
                safe_denom = np.where(denom == 0.0, 1.0, denom)
                sim = np.clip(dot / safe_denom, -1.0, 1.0)
                dists = 1.0 - sim

                # Xử lý vector chuẩn 0 (tránh NaN sau khi chuẩn hóa Z-score)
                q_zero = q_norm == 0.0
                t_zero = t_norm == 0.0
                dists = np.where(q_zero ^ t_zero, 1.0, dists)
                dists = np.where(q_zero & t_zero, 0.0, dists)
            else:
                diff = x_chunk[:, None, :] - self.X[None, :, :]
                if self.metric == "euclidean":
                    dists = np.sqrt(np.sum(diff ** 2, axis=2))
                elif self.metric == "manhattan":
                    dists = np.sum(np.abs(diff), axis=2)
                else:  # minkowski — chia theo max_diff để tránh tràn số khi p lớn
                    abs_diff = np.abs(diff)
                    max_diff = np.max(abs_diff, axis=2, keepdims=True)
                    safe_max = np.where(max_diff == 0.0, 1.0, max_diff)
                    scaled = abs_diff / safe_max
                    dists = np.squeeze(max_diff, axis=2) * (
                        np.sum(scaled ** self.p, axis=2) ** (1.0 / self.p)
                    )

        if not np.all(np.isfinite(dists)):
            raise FloatingPointError(
                "Khoảng cách giữa các mẫu bị tràn số (NaN hoặc inf). "
                "Hãy bật normalize=True hoặc kiểm tra độ lớn dữ liệu đầu vào."
            )
        return dists

    @staticmethod
    def _compute_neighbor_weights(dists: np.ndarray, weights: str) -> np.ndarray:
        if weights == "uniform":
            return np.ones_like(dists, dtype=float)

        with np.errstate(divide="ignore", over="ignore"):
            inv = 1.0 / dists

        zero_or_overflow = (dists == 0.0) | ~np.isfinite(inv)
        out = np.zeros_like(dists, dtype=float)
        has_zero = np.any(zero_or_overflow, axis=1)
        if np.any(has_zero):
            out[has_zero] = zero_or_overflow[has_zero].astype(float)
        if np.any(~has_zero):
            out[~has_zero] = inv[~has_zero]

        # Dự phòng nếu khoảng cách hữu hạn quá lớn khiến 1/d underflow về 0
        underflow = np.sum(out, axis=1) == 0.0
        if np.any(underflow):
            out[underflow] = 1.0
        return out

    def kneighbors(
        self,
        x: np.ndarray | None = None,
        k: int | None = None,
        exclude_self: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Tìm k láng giềng gần nhất và khoảng cách tương ứng.

        Tham số:
            - x:            dữ liệu cần truy vấn; None để truy vấn trên tập train.
            - k:            số láng giềng cần lấy (mặc định dùng self.k).
            - exclude_self: đặt True khi x=None để loại bỏ chính mẫu đó (vd: Leave-One-Out).

        Trả về:
            - distances: shape (q, k), đã sắp xếp tăng dần theo từng hàng
            - indices:   shape (q, k), chỉ số các mẫu tương ứng trong tập huấn luyện
        """
        if not isinstance(exclude_self, bool):
            raise ValueError(
                f"exclude_self phải là kiểu bool, nhận được {exclude_self!r}."
            )
        if exclude_self and x is not None:
            raise ValueError(
                "exclude_self=True chỉ dùng khi x=None (truy vấn trên tập huấn luyện)."
            )

        max_k = self.m - 1 if exclude_self else self.m
        if max_k < 1:
            raise ValueError(
                "Không thể bật exclude_self=True khi tập huấn luyện chỉ có 1 mẫu."
            )

        k_use = self.k if k is None else k
        k_use = self._validate_k(k_use, max_k=max_k)

        x_proc = self.X if x is None else self._prepare_x(x)
        q = x_proc.shape[0]

        # Chia batch để tránh cấp phát mảng (q, m, n) quá lớn trong RAM
        batch_size = max(1, min(q, self._MAX_BUFFER_ELEMENTS // max(1, self.m * self.n)))
        all_dists = np.empty((q, k_use), dtype=float)
        all_indices = np.empty((q, k_use), dtype=int)

        for start in range(0, q, batch_size):
            end = min(start + batch_size, q)
            dists = self._compute_batch_distances(x_proc[start:end])

            if exclude_self:
                local_rows = np.arange(end - start)
                global_cols = np.arange(start, end)
                dists[local_rows, global_cols] = np.inf

            part_idx = np.argpartition(dists, kth=k_use - 1, axis=1)[:, :k_use]
            row_idx = np.arange(end - start)[:, None]
            part_dists = dists[row_idx, part_idx]
            order = np.argsort(part_dists, axis=1, kind="stable")

            all_indices[start:end] = part_idx[row_idx, order]
            all_dists[start:end] = part_dists[row_idx, order]

        return all_dists, all_indices

    def predict_proba(self, x: np.ndarray | None = None) -> np.ndarray:
        """Tính xác suất dự đoán cho từng lớp (chỉ dùng khi task='classification').

        Trả về mảng shape (q, n_classes) tương ứng theo thứ tự self.classes_.
        """
        if self.task != "classification":
            raise ValueError("predict_proba chỉ áp dụng khi task='classification'.")

        assert self.classes_ is not None and self._y_encoded is not None
        dists, indices = self.kneighbors(x)
        w = self._compute_neighbor_weights(dists, self.weights)
        neighbor_encoded = self._y_encoded[indices, 0]

        q = indices.shape[0]
        n_classes = self.classes_.shape[0]
        scores = np.zeros((q, n_classes), dtype=float)
        row_idx = np.arange(q)[:, None]
        # Dùng np.add.at để cộng dồn đúng khi cùng một lớp xuất hiện nhiều lần
        np.add.at(scores, (row_idx, neighbor_encoded), w)

        return scores / np.sum(scores, axis=1, keepdims=True)

    def predict(self, x: np.ndarray | None = None) -> np.ndarray:
        """Dự đoán nhãn (phân loại) hoặc giá trị liên tục (hồi quy), shape (q, 1)."""
        if self.task == "classification":
            assert self.classes_ is not None
            probs = self.predict_proba(x)
            best_idx = np.argmax(probs, axis=1)
            return self.classes_[best_idx].reshape(-1, 1)

        dists, indices = self.kneighbors(x)
        w = self._compute_neighbor_weights(dists, self.weights)
        neighbor_y = self.Y[indices, 0]
        preds = np.sum(w * neighbor_y, axis=1) / np.sum(w, axis=1)
        return preds.reshape(-1, 1)

    def accuracy(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> float:
        """Tính độ chính xác Accuracy (chỉ dùng khi task='classification')."""
        if self.task != "classification":
            raise ValueError("accuracy chỉ áp dụng khi task='classification'.")
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")

        y_pred = self.predict(x)
        y_true = (
            self.Y
            if x is None and y is None
            else self._validate_y_classification(y, expected_samples=y_pred.shape[0])
        )
        return float(np.mean(y_pred == y_true))

    def computeCost(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> float:
        """Tính hàm mất mát MSE / 2 (chỉ dùng khi task='regression')."""
        if self.task != "regression":
            raise ValueError("computeCost (MSE/2) chỉ áp dụng khi task='regression'.")
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")

        y_pred = self.predict(x)
        y_true = (
            self.Y
            if x is None and y is None
            else self._validate_y_regression(y, expected_samples=y_pred.shape[0])
        )
        return float(np.sum((y_pred - y_true) ** 2) / (2.0 * y_true.shape[0]))

    def r2_score(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> float:
        """Tính hệ số xác định R^2 (chỉ dùng khi task='regression')."""
        if self.task != "regression":
            raise ValueError("r2_score chỉ áp dụng khi task='regression'.")
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")

        y_pred = self.predict(x)
        y_true = (
            self.Y
            if x is None and y is None
            else self._validate_y_regression(y, expected_samples=y_pred.shape[0])
        )
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - (ss_res / ss_tot)

    def evaluate(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> dict[str, float | np.ndarray]:
        """Đánh giá mô hình trên tập train hoặc tập đánh giá theo loại bài toán."""
        if (x is None) != (y is None):
            raise ValueError("Phải truyền đồng thời cả x và y, hoặc bỏ trống cả hai.")

        y_pred = self.predict(x)

        if self.task == "classification":
            assert self.classes_ is not None
            y_true = (
                self.Y
                if x is None and y is None
                else self._validate_y_classification(y, expected_samples=y_pred.shape[0])
            )
            true_flat = y_true.ravel().tolist()
            pred_flat = y_pred.ravel().tolist()

            base_labels = self.classes_.tolist()
            extra_labels = [c for c in dict.fromkeys(true_flat) if c not in base_labels]
            labels = base_labels + extra_labels
            label_to_idx = {label: idx for idx, label in enumerate(labels)}

            n_labels = len(labels)
            cm = np.zeros((n_labels, n_labels), dtype=int)
            for t, p in zip(true_flat, pred_flat):
                cm[label_to_idx[t], label_to_idx[p]] += 1

            tp = np.diag(cm).astype(float)
            fp = np.sum(cm, axis=0) - tp
            fn = np.sum(cm, axis=1) - tp

            prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
            f1 = np.divide(
                2.0 * prec * rec,
                prec + rec,
                out=np.zeros_like(tp),
                where=(prec + rec) > 0,
            )

            return {
                "accuracy": float(np.trace(cm) / np.sum(cm)),
                "macro_precision": float(np.mean(prec)),
                "macro_recall": float(np.mean(rec)),
                "macro_f1": float(np.mean(f1)),
                "confusion_matrix": cm,
            }

        y_true = (
            self.Y
            if x is None and y is None
            else self._validate_y_regression(y, expected_samples=y_pred.shape[0])
        )
        err = y_pred - y_true
        mse = float(np.mean(err ** 2))
        return {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(np.mean(np.abs(err))),
            "r2": self.r2_score(x, y),
        }
