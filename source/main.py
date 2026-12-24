from Data_Processing import Data_Processing
from training import train_models

dp = Data_Processing(
    data_path="data_set/data.xlsx",
    target_col=None,
    auto_run=True
)

models, results = train_models(
    X_train=dp.X_train_scaled,
    y_train=dp.Y_train,
    X_val=dp.X_val_scaled,
    y_val=dp.Y_val,
    task="regression"
)
