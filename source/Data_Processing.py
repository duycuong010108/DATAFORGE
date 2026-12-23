from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

#phương pháp xủ lý dữ liệu thiếu
# none : k xử lý, drop : loại bỏ, mean : thay bằng trung bình, median : thay bằng trung vị
MissingStrategy = Literal["none", "drop", "mean", "median"]

#phương pháp chuẩn hóa dữ liệu trong bước normalise
ScaleMethod = Literal["standard", "minmax"]


class Data_Processing:
    """
    Hệ thống xử lý dữ liệu cơ bản cho bài toán Machine Learning.

    Pipeline chuẩn (tránh Data Leakage):
    1. Đọc file (CSV / Excel) -> lưu DataFrame gốc
    2. Kiểm tra kích thước và kiểu dữ liệu
    3. Phát hiện dữ liệu thiếu (NaN/None) và giá trị vô cực (inf/-inf)
    4. Tính thống kê mô tả (Mean, Median, Mode, Variance, Std)
    5. Chia Training / Validation / Test (+ impute nếu chọn mean/median)
    6. Chuẩn hóa dữ liệu (fit trên X_train, transform sang X_val và X_test)
    """

    """
    attribute :

    self.path 
    self.encoding
    self.na_values 

    self.df               
    self.data_info     
    self.missing_report 
    self.stats

    self.feature_names: list[str] = []
    self.target_name: str | None = None
    self.X
    self.Y

    self.impute_values 
    self.scaler_params  

    self.X_train
    self.Y_train
    self.X_val
    self.Y_val
    self.X_test
    self.Y_test

    self.X_train_scaled      
    self.X_val_scaled         
    self.X_test_scaled  
    """

    def __init__(
        self,
        data_path: str | Path,                      # data set path
        target_col: str | int | None = None,        # biến mục tiêu (biến mô hình cần dự đoán)
        encoding: str = "utf-8",                    # phương thức mã hóa ký tự
        na_values: list[str] | None = None,         # list dữ liệu nan
        drop_non_numeric_features: bool = False,    # Quyết định có loại bỏ những Feature không mang kiểu dữ liệu số hay không.
        missing_strategy: MissingStrategy = "none", # phương pháp xủ lý dư liệu thiêu
        scale_method: ScaleMethod = "standard",     # phương pháp chuản hóa dữ liệu (bước feature normalise)
        train_ratio: float = 0.7,                   # tỉ lệ chia data set cho train
        val_ratio: float = 0.15,                    # tỉ lệ chia data set cho validation
        test_ratio: float = 0.15,                   # tỉ lệ chia data set cho testing
        shuffle: bool = True,                       # có xáo data set trước khi chia hay không
        seed: int | None = 42,                      # random seed cho xáo shuffle
        stats_ddof: int = 1,                        # Đây là parameter liên quan đến Degrees of Freedom (bậc tự do), được sử dụng khi tính Variance và Standard Deviation trong hàm compute_stats().
        auto_run: bool = True,                      # có tự động chạy pipe line ngay khi khởi tạo hay không
    ) -> None:
        self.path = Path(data_path)
        self.encoding = encoding
        self.na_values = na_values

        self.df: pd.DataFrame | None = None                 # data frame : chứa data set ban đầu
        self.data_info: dict[str, Any] | None = None        # thông tin về data set
        self.missing_report: dict[str, Any] | None = None   # báo cáo dữ liệu thiêu
        self.stats: dict[str, dict[str, Any]] | None = None # Các thống kê mô tả của những cột dữ liệu số.

        self.feature_names: list[str] = []
        self.target_name: str | None = None
        self.X: np.ndarray | None = None
        self.Y: np.ndarray | None = None

        self.impute_values: np.ndarray | None = None        # các giá trị sử dụng để thay thế cho nan
        self.scaler_params: dict[str, Any] | None = None    # các tham số sử dụng trong feature scaling

        self.X_train: np.ndarray | None = None
        self.Y_train: np.ndarray | None = None
        self.X_val: np.ndarray | None = None
        self.Y_val: np.ndarray | None = None
        self.X_test: np.ndarray | None = None
        self.Y_test: np.ndarray | None = None

        self.X_train_scaled: np.ndarray | None = None       # training feature sau scaling
        self.X_val_scaled: np.ndarray | None = None         # training target sau scaling
        self.X_test_scaled: np.ndarray | None = None        # testing feature sau scaling

        if auto_run:
            self.run_pipeline(
                target_col=target_col,
                drop_non_numeric_features=drop_non_numeric_features,
                missing_strategy=missing_strategy,
                scale_method=scale_method,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                shuffle=shuffle,
                seed=seed,
                stats_ddof=stats_ddof,
            )

    # kiểm tra đã truyền data chưa
    # nếu chưa báo lỗi
    # nếu rồi trả về self.df    
    def _ensure_df(self) -> pd.DataFrame:
        if self.df is None:
            raise RuntimeError("Chưa nạp dữ liệu. Hãy gọi load_data() trước.")
        return self.df

    @staticmethod #Method không cần truy cập bất kỳ Attribute nào của đối tượng.
    # kiểm tra pandas series có phải kiểu dữ liệu số hay không
    def _is_numeric_series(series: pd.Series) -> bool:
        return bool(
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        )

    @staticmethod
    # xử lý nan
    # nhận vào bản data frame và list giá trị để thay thế cho nan
    # trả về data frame đã fill
    def _fill_nan(arr: np.ndarray, fill_vals: np.ndarray) -> np.ndarray:
        out = arr.copy()
        if out.shape[0] == 0:
            return out
        rows, cols = np.where(np.isnan(out))
        out[rows, cols] = fill_vals[cols]
        return out

    # 1. Đọc dữ liệu
    def load_data(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {self.path}")
        if not self.path.is_file():
            raise IsADirectoryError(f"Đường dẫn không phải là file: {self.path}")

        ext = self.path.suffix.lower()
        try:
            if ext == ".csv":
                df = pd.read_csv(
                    self.path, encoding=self.encoding, na_values=self.na_values
                )
            elif ext in {".xlsx", ".xls"}:
                df = pd.read_excel(self.path, na_values=self.na_values)
            else:
                raise ValueError(
                    f"Định dạng file không được hỗ trợ: '{ext}'. "
                    "Chỉ hỗ trợ .csv, .xlsx, .xls."
                )
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"File rỗng hoặc không có tiêu đề cột: {self.path}") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Không thể phân tích cú pháp file: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Lỗi mã hóa ký tự ({self.encoding}). "
                "Thử truyền encoding='utf-8-sig' hoặc 'latin1'."
            ) from exc
        except ImportError as exc:
            raise ImportError(
                "Thiếu thư viện đọc Excel. Hãy cài: pip install openpyxl (cho .xlsx) "
                "hoặc xlrd (cho .xls)."
            ) from exc

        if df.empty:
            raise ValueError("Dataset không có dòng dữ liệu nào.")
        if df.shape[1] < 2:
            raise ValueError(
                f"Dataset cần ít nhất 2 cột (feature + target), hiện có {df.shape[1]}."
            )
        if df.columns.duplicated().any():
            dups = df.columns[df.columns.duplicated()].tolist()
            raise ValueError(f"Dataset có tên cột bị trùng: {dups}")

        self.df = df
        return df

    # 2. Kiểm tra kích thước và kiểu dữ liệu -> data info
    def inspect_data(self) -> dict[str, Any]:
        df = self._ensure_df()
        numeric_cols = [col for col in df.columns if self._is_numeric_series(df[col])]
        non_numeric_cols = [col for col in df.columns if col not in numeric_cols]

        info = {
            "shape": df.shape,
            "num_rows": int(df.shape[0]),
            "num_cols": int(df.shape[1]),
            "columns": list(df.columns),
            "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
            "numeric_columns": numeric_cols,
            "non_numeric_columns": non_numeric_cols,
            "memory_bytes": int(df.memory_usage(deep=True).sum()),
        }
        self.data_info = info
        return info

    # 3. Phát hiện dữ liệu thiếu (và giá trị vô cực) -> missing report
    def detect_missing_values(self) -> dict[str, Any]:
        df = self._ensure_df()
        na_mask = df.isna()
        missing_counts = na_mask.sum()
        n_rows = len(df)

        by_column = {
            str(col): {
                "count": int(count),
                "percent": round(float(count / n_rows * 100.0), 2),
            }
            for col, count in missing_counts.items()
            if count > 0
        }

        inf_by_column: dict[str, int] = {}
        for col in df.columns:
            if self._is_numeric_series(df[col]):
                arr = df[col].to_numpy(dtype=float, na_value=np.nan)
                inf_count = int(np.isinf(arr).sum())
                if inf_count > 0:
                    inf_by_column[str(col)] = inf_count

        report = {
            "total_missing": int(missing_counts.sum()),
            "rows_with_missing": int(na_mask.any(axis=1).sum()),
            "by_column": by_column,
            "inf_by_column": inf_by_column,
        }
        self.missing_report = report
        return report

    # Tách X, Y từ DataFrame -> self.X self.Y
    def prepare_xy(
        self,
        target_col: str | int | None = None,
        drop_non_numeric_features: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        df = self._ensure_df()

        if target_col is None:
            resolved_target = df.columns[-1]
        elif isinstance(target_col, int) and not isinstance(target_col, bool):
            if not (-df.shape[1] <= target_col < df.shape[1]):
                raise IndexError(
                    f"target_col={target_col} nằm ngoài phạm vi [-{df.shape[1]}, {df.shape[1] - 1}]."
                )
            resolved_target = df.columns[target_col]
        elif target_col in df.columns:
            resolved_target = target_col
        else:
            raise ValueError(
                f"Không tìm thấy cột target '{target_col}'. "
                f"Các cột hiện có: {list(df.columns)}"
            )

        feature_df = df.drop(columns=[resolved_target])
        non_num_cols = [
            col for col in feature_df.columns if not self._is_numeric_series(feature_df[col])
        ]

        if non_num_cols:
            if drop_non_numeric_features:
                warnings.warn(
                    f"Đã bỏ qua các cột feature không phải kiểu số: {non_num_cols}",
                    stacklevel=2,
                )
                feature_df = feature_df.drop(columns=non_num_cols)
            else:
                raise ValueError(
                    f"Các cột feature không phải kiểu số: {non_num_cols}. "
                    "Hãy mã hóa trước hoặc đặt drop_non_numeric_features=True."
                )

        if feature_df.shape[1] == 0:
            raise ValueError("Không còn cột feature kiểu số nào sau khi lọc.")

        X = feature_df.to_numpy(dtype=float, na_value=np.nan)
        target_series = df[resolved_target]
        if self._is_numeric_series(target_series):
            Y = target_series.to_numpy(dtype=float, na_value=np.nan).reshape(-1, 1)
        else:
            Y = target_series.to_numpy().reshape(-1, 1)

        if np.isinf(X).any():
            inf_cols = [
                feature_df.columns[i] for i in np.where(np.isinf(X).any(axis=0))[0]
            ]
            warnings.warn(
                f"Phát hiện giá trị vô cực (inf/-inf) trong feature: {inf_cols}.",
                stacklevel=2,
            )

        self.feature_names = [str(col) for col in feature_df.columns]
        self.target_name = str(resolved_target)
        self.X = X
        self.Y = Y
        return X, Y

    # 4. Tính Mean, Median, Mode, Variance, Standard Deviation
    @staticmethod
    def _stats_for_array(arr: np.ndarray, ddof: int = 1) -> dict[str, Any]:
        if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
            raise ValueError(f"ddof phải là số nguyên không âm, nhận được {ddof!r}.")

        flat = np.asarray(arr, dtype=float).ravel()
        nan_count = int(np.isnan(flat).sum())
        inf_count = int(np.isinf(flat).sum())
        valid = flat[np.isfinite(flat)]
        n = valid.size

        if n == 0:
            raise ValueError("Cột rỗng hoặc chỉ chứa giá trị NaN/inf.")
        if n <= ddof:
            raise ValueError(
                f"Cần số phần tử hữu hạn n > ddof (hiện tại n={n}, ddof={ddof})."
            )

        # Mean (trung bình cộng)
        mean = float(np.sum(valid) / n)

        # Median (trung vị)
        sorted_arr = np.sort(valid)
        mid = n // 2
        if n % 2 == 1:
            median = float(sorted_arr[mid])
        else:
            median = float((sorted_arr[mid - 1] + sorted_arr[mid]) / 2.0)

        # Mode (giá trị xuất hiện nhiều nhất)
        values, counts = np.unique(valid, return_counts=True)
        max_count = int(np.max(counts))
        mode: list[float] | None = (
            None if max_count == 1 else [float(v) for v in values[counts == max_count]]
        )

        # Variance (phương sai) & Standard Deviation (độ lệch chuẩn)
        variance = float(np.sum((valid - mean) ** 2) / (n - ddof))
        std = float(np.sqrt(variance))

        return {
            "count_valid": int(n),
            "count_nan": nan_count,
            "count_inf": inf_count,
            "ddof": ddof,
            "mean": mean,
            "median": median,
            "mode": mode,
            "variance": variance,
            "std": std,
        }

    # nhận cột dữ liệu chỉ định -> tính thống kê cho cột dữ liệu -> self.stat
    def compute_stats(
        self, column: str | None = None, ddof: int = 1
    ) -> dict[str, Any]:
        """Tính thống kê cho 1 cột chỉ định hoặc toàn bộ cột số trong DataFrame."""
        df = self._ensure_df()

        if column is not None:
            if column not in df.columns:
                raise ValueError(
                    f"Không tìm thấy cột '{column}'. Các cột hiện có: {list(df.columns)}"
                )
            if not self._is_numeric_series(df[column]):
                raise ValueError(f"Cột '{column}' không phải kiểu số.")
            arr = df[column].to_numpy(dtype=float, na_value=np.nan)
            return self._stats_for_array(arr, ddof=ddof)

        results: dict[str, dict[str, Any]] = {}
        for col in df.columns:
            if not self._is_numeric_series(df[col]):
                continue
            arr = df[col].to_numpy(dtype=float, na_value=np.nan)
            try:
                results[str(col)] = self._stats_for_array(arr, ddof=ddof)
            except ValueError as exc:
                results[str(col)] = {"error": str(exc)}

        if not results:
            raise ValueError("Dataset không có cột kiểu số nào để tính thống kê.")

        self.stats = results
        return results

    # 5. Chia Training / Validation / Test Set (+ xử lý missing đúng cách)
    def split_dataset(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        shuffle: bool = True,
        seed: int | None = 42,
        missing_strategy: MissingStrategy = "none",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.X is None or self.Y is None:
            raise RuntimeError("Chưa tách X, Y. Hãy gọi prepare_xy() trước.")
        if missing_strategy not in {"none", "drop", "mean", "median"}:
            raise ValueError(
                f"missing_strategy không hợp lệ: '{missing_strategy}'. "
                "Chọn một trong: 'none', 'drop', 'mean', 'median'."
            )

        ratios = (train_ratio, val_ratio, test_ratio)
        if any(
            not isinstance(r, (int, float))
            or isinstance(r, bool)
            or not np.isfinite(r)
            or r < 0
            for r in ratios
        ):
            raise ValueError("Các tỷ lệ train/val/test phải là số hữu hạn và không âm.")
        if train_ratio <= 0:
            raise ValueError("train_ratio phải lớn hơn 0.")
        if not np.isclose(sum(ratios), 1.0):
            raise ValueError(
                f"Tổng tỷ lệ train + val + test phải bằng 1.0 (hiện tại: {sum(ratios)})."
            )

        X, Y = self.X, self.Y
        if X.shape[0] == 0:
            raise ValueError("Dataset rỗng.")
        if Y.shape[0] != X.shape[0]:
            raise ValueError(
                f"Số dòng của X ({X.shape[0]}) và Y ({Y.shape[0]}) không khớp."
            )

        if missing_strategy == "drop":
            valid_mask = ~(np.isnan(X).any(axis=1) | pd.isna(Y).any(axis=1))
            dropped = int((~valid_mask).sum())
            if dropped > 0:
                warnings.warn(
                    f"Đã loại bỏ {dropped} dòng chứa giá trị thiếu trước khi chia tập.",
                    stacklevel=2,
                )
            X, Y = X[valid_mask], Y[valid_mask]
        elif missing_strategy in {"mean", "median"}:
            if np.isinf(X).any():
                inf_cols = [
                    self.feature_names[i]
                    for i in np.where(np.isinf(X).any(axis=0))[0]
                ]
                raise ValueError(
                    f"Feature chứa giá trị vô cực (inf/-inf): {inf_cols}. "
                    "Hãy xử lý trước khi impute."
                )
            y_valid = ~pd.isna(Y).any(axis=1)
            dropped_y = int((~y_valid).sum())
            if dropped_y > 0:
                warnings.warn(
                    f"Đã loại bỏ {dropped_y} dòng thiếu giá trị target Y trước khi chia tập.",
                    stacklevel=2,
                )
            X, Y = X[y_valid], Y[y_valid]

        m = X.shape[0]
        if m == 0:
            raise ValueError("Không còn dòng dữ liệu nào sau khi xử lý giá trị thiếu.")

        if shuffle:
            rng = np.random.default_rng(seed)
            indices = rng.permutation(m)
        else:
            indices = np.arange(m)

        train_end = min(max(int(round(m * train_ratio)), 0), m)
        if np.isclose(test_ratio, 0.0):
            val_end = m
        elif np.isclose(val_ratio, 0.0):
            val_end = train_end
        else:
            val_end = min(max(int(round(m * (train_ratio + val_ratio))), train_end), m)

        if train_end == 0:
            raise ValueError(
                f"Tập train rỗng với m={m}, train_ratio={train_ratio}."
            )
        if val_ratio > 0 and val_end == train_end:
            warnings.warn("Tập validation rỗng do kích thước dataset quá nhỏ.", stacklevel=2)
        if test_ratio > 0 and val_end == m:
            warnings.warn("Tập test rỗng do kích thước dataset quá nhỏ.", stacklevel=2)

        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        test_idx = indices[val_end:]

        X_train, Y_train = X[train_idx], Y[train_idx]
        X_val, Y_val = X[val_idx], Y[val_idx]
        X_test, Y_test = X[test_idx], Y[test_idx]

        # Impute chỉ fit trên X_train để tránh Data Leakage
        self.impute_values = None
        if missing_strategy in {"mean", "median"}:
            all_nan_cols = [
                self.feature_names[i]
                for i in np.where(np.all(np.isnan(X_train), axis=0))[0]
            ]
            if all_nan_cols:
                raise ValueError(
                    f"Các cột sau toàn bộ là NaN trong tập train, không thể impute: {all_nan_cols}"
                )
            if missing_strategy == "mean":
                fill_vals = np.nanmean(X_train, axis=0)
            else:
                fill_vals = np.nanmedian(X_train, axis=0)
            self.impute_values = fill_vals
            X_train = self._fill_nan(X_train, fill_vals)
            X_val = self._fill_nan(X_val, fill_vals)
            X_test = self._fill_nan(X_test, fill_vals)

        self.X_train, self.Y_train = X_train, Y_train
        self.X_val, self.Y_val = X_val, Y_val
        self.X_test, self.Y_test = X_test, Y_test

        # Reset dữ liệu chuẩn hóa cũ để tránh lệch với lần chia mới
        self.scaler_params = None
        self.X_train_scaled = self.X_val_scaled = self.X_test_scaled = None

        return X_train, Y_train, X_val, Y_val, X_test, Y_test

    # 6. Chuẩn hóa dữ liệu (Feature Scaling) — không Data Leakage
    def feature_scale(
        self,
        method: ScaleMethod = "standard",
        ddof: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit tham số chuẩn hóa trên X_train và transform sang train/val/test."""
        if self.X_train is None or self.X_val is None or self.X_test is None:
            raise RuntimeError("Chưa chia tập dữ liệu. Hãy gọi split_dataset() trước.")
        if method not in {"standard", "minmax"}:
            raise ValueError(
                f"Phương pháp chuẩn hóa không hợp lệ: '{method}'. Chọn 'standard' hoặc 'minmax'."
            )

        for name, arr in (
            ("X_train", self.X_train),
            ("X_val", self.X_val),
            ("X_test", self.X_test),
        ):
            if np.isinf(arr).any():
                raise ValueError(
                    f"{name} chứa giá trị vô cực (inf/-inf), không thể chuẩn hóa."
                )

        all_nan_cols = [
            self.feature_names[i]
            for i in np.where(np.all(np.isnan(self.X_train), axis=0))[0]
        ]
        if all_nan_cols:
            raise ValueError(
                f"Các cột sau toàn bộ là NaN trong tập train: {all_nan_cols}"
            )

        if any(np.isnan(arr).any() for arr in (self.X_train, self.X_val, self.X_test)):
            warnings.warn(
                "Dữ liệu vẫn còn NaN; giá trị NaN sẽ được giữ nguyên sau khi scale. "
                "Nên dùng missing_strategy='drop', 'mean' hoặc 'median'.",
                stacklevel=2,
            )

        if method == "standard":
            if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
                raise ValueError(f"ddof phải là số nguyên không âm, nhận được {ddof!r}.")
            valid_counts = np.sum(~np.isnan(self.X_train), axis=0)
            if np.any(valid_counts <= ddof):
                raise ValueError(
                    f"Có cột trong X_train có số phần tử hợp lệ <= ddof={ddof}."
                )
            center = np.nanmean(self.X_train, axis=0, keepdims=True)
            scale = np.nanstd(self.X_train, axis=0, ddof=ddof, keepdims=True)
        else:  # minmax
            center = np.nanmin(self.X_train, axis=0, keepdims=True)
            scale = np.nanmax(self.X_train, axis=0, keepdims=True) - center

        # Tránh chia cho 0 với cột hằng số
        constant_mask = (scale == 0).ravel()
        constant_cols = [
            self.feature_names[i] for i, is_const in enumerate(constant_mask) if is_const
        ]
        safe_scale = np.where(scale == 0, 1.0, scale)

        self.scaler_params = {
            "method": method,
            "ddof": ddof if method == "standard" else None,
            "center": center,
            "scale": scale,
            "safe_scale": safe_scale,
            "constant_columns": constant_cols,
        }

        self.X_train_scaled = self.transform_features(self.X_train)
        self.X_val_scaled = self.transform_features(self.X_val)
        self.X_test_scaled = self.transform_features(self.X_test)

        return self.X_train_scaled, self.X_val_scaled, self.X_test_scaled

    # chuẩn hóa data set mới bằng tham số đã train trước đó
    def transform_features(self, X: np.ndarray) -> np.ndarray:
        """Chuẩn hóa dữ liệu mới dựa trên tham số đã fit từ X_train."""
        if self.scaler_params is None:
            raise RuntimeError("Chưa fit scaler. Hãy gọi feature_scale() trước.")

        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"X phải là mảng 2D, nhận được shape {arr.shape}.")
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Số lượng feature không khớp: cần {len(self.feature_names)}, "
                f"nhận được {arr.shape[1]}."
            )
        if np.isinf(arr).any():
            raise ValueError("Dữ liệu đầu vào chứa giá trị vô cực (inf/-inf).")
        if arr.shape[0] == 0:
            return arr.copy()

        return (arr - self.scaler_params["center"]) / self.scaler_params["safe_scale"]

    # Chạy toàn bộ pipeline & In báo cáo
    def run_pipeline(
        self,
        target_col: str | int | None = None,
        drop_non_numeric_features: bool = False,
        missing_strategy: MissingStrategy = "none",
        scale_method: ScaleMethod = "standard",
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        shuffle: bool = True,
        seed: int | None = 42,
        stats_ddof: int = 1,
    ) -> None:
        self.load_data()
        self.inspect_data()
        self.detect_missing_values()
        self.compute_stats(ddof=stats_ddof)
        self.prepare_xy(
            target_col=target_col,
            drop_non_numeric_features=drop_non_numeric_features,
        )
        self.split_dataset(
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            shuffle=shuffle,
            seed=seed,
            missing_strategy=missing_strategy,
        )
        self.feature_scale(method=scale_method)

    # in báo cáo
    def print_report(self) -> None:
        print("=== BÁO CÁO XỬ LÝ DỮ LIỆU ===")

        if self.data_info is not None:
            info = self.data_info
            print(f"\n[1] Kích thước: {info['num_rows']} dòng x {info['num_cols']} cột")
            print(f"    Kiểu dữ liệu: {info['dtypes']}")
            print(f"    Cột số: {info['numeric_columns']}")
            if info["non_numeric_columns"]:
                print(f"    Cột phi số: {info['non_numeric_columns']}")

        if self.missing_report is not None:
            mr = self.missing_report
            print(
                f"\n[2] Dữ liệu thiếu: {mr['total_missing']} ô "
                f"({mr['rows_with_missing']} dòng bị ảnh hưởng)"
            )
            if mr["by_column"]:
                for col, detail in mr["by_column"].items():
                    print(f"    - {col}: {detail['count']} ({detail['percent']}%)")
            if mr["inf_by_column"]:
                print(f"    Giá trị vô cực (inf/-inf): {mr['inf_by_column']}")

        if self.stats is not None:
            print("\n[3] Thống kê mô tả:")
            for col, s in self.stats.items():
                if "error" in s:
                    print(f"    - {col}: Lỗi ({s['error']})")
                    continue
                print(
                    f"    - {col} (n={s['count_valid']}, nan={s['count_nan']}): "
                    f"Mean={s['mean']:.4f}, Median={s['median']:.4f}, "
                    f"Mode={s['mode']}, Var={s['variance']:.4f}, Std={s['std']:.4f}"
                )

        if self.X_train is not None and self.Y_train is not None:
            print("\n[4] Chia tập dữ liệu:")
            print(f"    - Train: X={self.X_train.shape}, Y={self.Y_train.shape}")
            print(f"    - Val:   X={self.X_val.shape}, Y={self.Y_val.shape}")
            print(f"    - Test:  X={self.X_test.shape}, Y={self.Y_test.shape}")

        if self.scaler_params is not None:
            print(f"\n[5] Chuẩn hóa: method='{self.scaler_params['method']}'")
            if self.scaler_params["constant_columns"]:
                print(
                    f"    Cột hằng số (std/range = 0): "
                    f"{self.scaler_params['constant_columns']}"
                )
