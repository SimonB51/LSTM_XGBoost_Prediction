import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ---------- 1. Lecture + nettoyage + resample horaire ----------

def read_clean_csv(csv_path):
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df = df.dropna(subset=['timestamp', 'close'])
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df = df.dropna(subset=['close'])
    df = df.sort_values('timestamp')
    
    df = df.set_index('timestamp').resample('1H').last().dropna().reset_index()
    return df

# ---------- 2. Création des fenêtres (X, y) ----------

def make_windows(series, window=30):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    X = np.array(X)
    y = np.array(y)
    return X, y

# ---------- 3. Entraînement + évaluation pour UN actif ----------

def train_lstm_on_asset(csv_path, asset_name, window=30, epochs=10, output_folder="outputs_lstm"):
    os.makedirs(output_folder, exist_ok=True)

    
    from utils import add_features

    df = read_clean_csv(csv_path)
    df = add_features(df)
    print(df.head())

    from sklearn.preprocessing import MinMaxScaler


    exclude_cols = ['timestamp']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X_full = df[feature_cols].values         
    y_full = df['close'].values               

# 2) scaling sur X et y séparément
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled_full = scaler_X.fit_transform(X_full)
    y_scaled_full = scaler_y.fit_transform(y_full.reshape(-1, 1)).reshape(-1)

# 3) création des fenêtres multi-features
    def make_windows_multifeature(data, target, window=30):
        X, y = [], []
        for i in range(len(data) - window):
            X.append(data[i:i+window, :])   
            y.append(target[i+window])      
        return np.array(X), np.array(y)

    X, y = make_windows_multifeature(X_scaled_full, y_scaled_full, window)

# 4) split train / test
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]


    # 4) modèle
    n_features = X_train.shape[2]
    model = Sequential([
        LSTM(64, input_shape=(window, n_features)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    from tensorflow.keras.callbacks import EarlyStopping
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)


    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[early_stop]
    )

    # 5) prédictions
    y_pred = model.predict(X_test).flatten()

    # inverse scaling
    y_pred_rescaled = scaler_y.inverse_transform(y_pred.reshape(-1,1)).flatten()
    y_test_rescaled = scaler_y.inverse_transform(y_test.reshape(-1,1)).flatten()
            # --- Persistance naïve : baseline ---
    y_persistence = X_test[:, -1, 0]
    y_persistence_rescaled = scaler_y.inverse_transform(y_persistence.reshape(-1,1)).flatten()

    from sklearn.metrics import mean_squared_error, mean_absolute_error

    mse_baseline = mean_squared_error(y_test_rescaled, y_persistence_rescaled)
    mae_baseline = mean_absolute_error(y_test_rescaled, y_persistence_rescaled)
    mse_lstm = mean_squared_error(y_test_rescaled, y_pred_rescaled)
    mae_lstm = mean_absolute_error(y_test_rescaled, y_pred_rescaled)

    print(f"\n➡️ {asset_name}")
    print(f"Baseline (Last Value) MSE  : {mse_baseline:.2f}")
    print(f"Baseline (Last Value) MAE  : {mae_baseline:.2f}")
    print(f"LSTM             MSE       : {mse_lstm:.2f}")
    print(f"LSTM             MAE       : {mae_lstm:.2f}")

    mse = mean_squared_error(y_test_rescaled, y_pred_rescaled)
    print(f"{asset_name} - MSE : {mse:.4f}")

    # 6) plot
    plt.figure(figsize=(14,6))
    
    test_timestamps = df['timestamp'][-len(y_test_rescaled):]
    plt.plot(test_timestamps, y_test_rescaled, label="Vrai")
    plt.plot(test_timestamps, y_pred_rescaled, label="Prévu")
    plt.title(f"{asset_name} - LSTM (window={window}, epochs={epochs})")
    plt.xlabel("Date")
    plt.ylabel("Prix")
    plt.legend()
    plt.tight_layout()

    plot_path = os.path.join(output_folder, f"{asset_name}_lstm_pred.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot sauvegardé dans {plot_path}")

    return mse

# ---------- 4. Boucle sur tous les fichiers du dossier data ----------

def train_lstm_forex_crypto(data_folder="data_forex_crypto", window=30, epochs=10, output_folder="outputs_lstm"):
    files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
    results = {}
    for file in files:
        csv_path = os.path.join(data_folder, file)
        asset_name = file.replace("_hour.csv", "").replace(".csv", "")
        print(f"\n=== Entraînement LSTM sur {asset_name} ===")
        try:
            mse = train_lstm_on_asset(csv_path, asset_name, window=window, epochs=epochs, output_folder=output_folder)
            results[asset_name] = mse
        except Exception as e:
            print(f"Erreur sur {asset_name} : {e}")
    return results

if __name__ == "__main__":
    results = train_lstm_all_assets(window=45, epochs=30)
    print("\nRésultats MSE par actif :")
    for asset, mse in results.items():
        print(f"{asset} : {mse:.4f}")
