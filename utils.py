import pandas as pd




def add_features(df):
    """
    Enrichit un DataFrame financier par :
    - Retours, moyennes mobiles, vol
    - RSI, MACD, Bollinger Bands
    """
    df = df.copy()

    # Retour à 1 pas
    df['return_1'] = df['close'].pct_change()

    # Moyennes mobiles classiques
    df['ma_10'] = df['close'].rolling(window=10).mean()
    df['ma_30'] = df['close'].rolling(window=30).mean()

    # Volatilité locale 
    df['vol_10'] = df['return_1'].rolling(window=10).std()

    # RSI (Relative Strength Index)
    window_rsi = 14
    delta = df['close'].diff()
    gain = delta.clip(lower=0).rolling(window=window_rsi).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window_rsi).mean()
    RS = gain / (loss + 1e-10)  # Avoid zero division
    df['RSI'] = 100 - (100 / (1 + RS))

    # MACD (Moving Average Convergence Divergence)
    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_12 - ema_26
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # Bollinger Bands (20-period)
    ma_20 = df['close'].rolling(window=20).mean()
    std_20 = df['close'].rolling(window=20).std()
    df['Boll_upper'] = ma_20 + (2 * std_20)
    df['Boll_lower'] = ma_20 - (2 * std_20)

    # Clean NaN
    df = df.dropna()

    return df

