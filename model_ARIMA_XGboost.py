import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

def arima_predict(df, order=(3,0,3)):
    series = df['close']
    model = ARIMA(series, order=order)
    fitted = model.fit()
    arima_pred = fitted.predict(start=0, end=len(series)-1)
    return arima_pred.values

def add_features(df):
    df = df.copy()
    df['return_1'] = df['close'].pct_change()
    df['ma_10']    = df['close'].rolling(window=10).mean()
    df['ma_30']    = df['close'].rolling(window=30).mean()
    df['vol_10']   = df['return_1'].rolling(window=10).std()
    window_rsi = 14
    delta      = df['close'].diff()
    gain       = delta.clip(lower=0).rolling(window=window_rsi).mean()
    loss       = (-delta.clip(upper=0)).rolling(window=window_rsi).mean()
    RS         = gain / (loss + 1e-10)
    df['RSI']  = 100 - (100 / (1 + RS))
    ema_12     = df['close'].ewm(span=12, adjust=False).mean()
    ema_26     = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_12 - ema_26
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    ma_20 = df['close'].rolling(window=20).mean()
    std_20 = df['close'].rolling(window=20).std()
    df['Boll_upper'] = ma_20 + (2 * std_20)
    df['Boll_lower'] = ma_20 - (2 * std_20)
    df = df.dropna()
    return df

def make_windows_multifeature(data, target, window=30):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window, :])
        y.append(target[i+window])
    return np.array(X), np.array(y)

def train_xgb_arima(csv_path, window=30):
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    for col in ['open','high','low','close','volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['close'])
    df = add_features(df)
    feature_cols = [
        'close', 'return_1', 'ma_10', 'ma_30', 'vol_10', 'RSI', 'MACD', 'MACD_signal',
        'Boll_upper', 'Boll_lower', 'volume'
    ]
    df = df.dropna(subset=feature_cols)
    arima_prices = arima_predict(df)
    residuals = df['close'].values - arima_prices
    X_full = df[feature_cols].values
    y_full = residuals

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled_full = scaler_X.fit_transform(X_full)
    y_scaled_full = scaler_y.fit_transform(y_full.reshape(-1, 1)).reshape(-1)
    X, y = make_windows_multifeature(X_scaled_full, y_scaled_full, window)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    n_features = X_train.shape[2]

    model = XGBRegressor(tree_method='hist', n_jobs=-1, verbosity=0)

    X_train_2d = X_train.reshape(X_train.shape[0], -1)
    X_test_2d  = X_test.reshape(X_test.shape[0], -1)
    model.fit(X_train_2d, y_train)
    y_pred      = model.predict(X_test_2d).flatten()
    y_pred_real = scaler_y.inverse_transform(y_pred.reshape(-1,1)).flatten()
    y_test_real = scaler_y.inverse_transform(y_test.reshape(-1,1)).flatten()
    arima_prices_test = arima_prices[-len(y_pred_real):]
    y_pred_price = arima_prices_test + y_pred_real
    y_true_price = df['close'].values[-len(y_pred_real):]
    timestamps_test = df['timestamp'].values[-len(y_pred_real):]

    return y_true_price, y_pred_price, arima_prices_test, y_test_real, timestamps_test

def plot_and_metrics(
    timestamps, y_true, y_pred, asset_name,
    window=30, out_dir="outputs_xgboost", savefig=True, do_plot=False
):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(14,6))
    plt.plot(timestamps, y_true, label="Vrai", color="blue")
    plt.plot(timestamps, y_pred, label="Prévu", color="orange", alpha=0.9)
    plt.title(f"{asset_name} - XGBoost+ARIMA minute-prédiction (window={window})")
    plt.xlabel("Date")
    plt.ylabel("Prix")
    plt.legend()
    plt.tight_layout()
    outfile = f"{out_dir}/{asset_name}_xgb_arima_pred.png"
    if savefig:
        plt.savefig(outfile)
        print(f"Plot saved in {outfile}")
    if do_plot:
        plt.show()
    plt.close()
    y_persistence = y_true[:-1]
    y_true_short = y_true[1:]
    mse_xgb = mean_squared_error(y_true, y_pred)
    mae_xgb = mean_absolute_error(y_true, y_pred)
    mse_baseline = mean_squared_error(y_true_short, y_persistence)
    mae_baseline = mean_absolute_error(y_true_short, y_persistence)
    print(f"\n{asset_name} :")
    print(f"XGBoost+ARIMA MSE : {mse_xgb:.4f} | MAE : {mae_xgb:.4f}")
    print(f"Baseline     MSE : {mse_baseline:.4f} | MAE : {mae_baseline:.4f}")

actions_files = [
    "data_action/AAPL_minute_2025-11-10_2025-11-17.csv",
    "data_action/MSFT_minute_2025-11-10_2025-11-17.csv",
    "data_action/GOOG_minute_2025-11-10_2025-11-17.csv",
    "data_action/TSLA_minute_2025-11-10_2025-11-17.csv"
]
for csv_path in actions_files:
    asset_name = csv_path.split('/')[-1].split('_')[0]
    print(f"\n------------------\n{asset_name}")
    y_true_price, y_pred_price, arima_prices_test, y_resid_test, timestamps_test = train_xgb_arima(csv_path, window=30)
    plot_and_metrics(
        timestamps_test, y_true_price, y_pred_price, asset_name,
        window=30, out_dir="outputs_xgboost", savefig=True, do_plot=False
    )
