import pandas as pd
import matplotlib.pyplot as plt
import os

def save_plot(fig, filename):
    os.makedirs("outputs", exist_ok=True)
    path = os.path.join("outputs", filename)
    fig.savefig(path)
    print(f"Plot enregistré dans {path}")
    plt.close(fig)

def read_clean_csv(csv_path):
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df = df.dropna(subset=['timestamp', 'close'])
    # Version universelle pour enlever la timezone si présente
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    if hasattr(df['timestamp'].dt, "tz"):
        df['timestamp'] = df['timestamp'].dt.tz_localize(None)
    df = df.sort_values('timestamp')
    return df
def plot_prices(data_folder="data"):
    files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
    fig, ax = plt.subplots(figsize=(16,7))
    for file in files:
        df = read_clean_csv(os.path.join(data_folder, file))
        lbl = file.replace("_hour.csv","").replace(".csv", "")
        ax.plot(df['timestamp'], df['close'], label=lbl)
    ax.set_title("Prix par actif")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close")
    ax.legend()
    plt.tight_layout()
    save_plot(fig, "prices.png")

def plot_returns_distribution(data_folder="data"):
    files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
    fig, ax = plt.subplots(figsize=(16,7))
    for file in files:
        df = read_clean_csv(os.path.join(data_folder, file))
        lbl = file.replace("_hour.csv","").replace(".csv", "")
        returns = df['close'].pct_change().dropna()*100
        ax.hist(returns, bins=50, alpha=0.5, label=lbl)
    ax.set_title("Distribution des variations (%) par actif")
    ax.set_xlabel("Variation (%)")
    ax.set_ylabel("Fréquence")
    ax.legend()
    plt.tight_layout()
    save_plot(fig, "returns_distribution.png")

def plot_rolling_volatility_all(data_folder="data", window=24):
    files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
    fig, ax = plt.subplots(figsize=(16,7))
    for file in files:
        df = read_clean_csv(os.path.join(data_folder, file))
        lbl = file.replace("_hour.csv","").replace(".csv", "")
        returns = df['close'].pct_change()
        rolling_vol = returns.rolling(window).std() * 100
        mask = ~rolling_vol.isna()
        ax.plot(df['timestamp'][mask], rolling_vol[mask], label=lbl)
    ax.set_title(f"Volatilité glissante ({window} périodes) de tous les actifs")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volatilité (%)")
    ax.legend()
    plt.tight_layout()
    save_plot(fig, f"rolling_volatility_{window}.png")

def plot_correlation(data_folder="data"):
    files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
    dfs = []
    for file in files:
        df = read_clean_csv(os.path.join(data_folder, file))
        lbl = file.replace("_hour.csv","").replace(".csv", "")
        df = df.set_index('timestamp')[[ 'close' ]].rename(columns={'close': lbl})
        dfs.append(df)
    # Join les datas sur l'union de toutes les dates
    df_all = pd.concat(dfs, axis=1, join='outer')
    corr = df_all.corr()
    print("Corrélations des prix :")
    print(corr)
    fig, ax = plt.subplots()
    cax = ax.matshow(corr)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
    plt.yticks(range(len(corr.columns)), corr.columns)
    fig.colorbar(cax)
    plt.title("Corrélation des actifs")
    plt.tight_layout()
    save_plot(fig, "correlation.png")
    return corr

if __name__ == "__main__":
    plot_prices()
    plot_correlation()
    plot_returns_distribution()
    plot_rolling_volatility_all(window=24)
