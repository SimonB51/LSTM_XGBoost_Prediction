import os
import pandas as pd
import yfinance as yf
import pandas as pd

def file_exists(filename):
    return os.path.exists(f"data/{filename}")

# Extraction actions via yfinance
def download_stock_data(ticker='AAPL', interval='1h', period='60d'):
    import yfinance as yf
    data = yf.download(ticker, interval=interval, period=period)
    data = data.reset_index()
    # Correction robustesse
    if 'Datetime' in data.columns:
        data = data.rename(columns={'Datetime': 'timestamp'})
    elif 'Date' in data.columns:
        data = data.rename(columns={'Date': 'timestamp'})
    elif 'index' in data.columns:
        data = data.rename(columns={'index': 'timestamp'})
    else:
        data['timestamp'] = data.index
    df = data[['timestamp', 'Close']].copy()
    df = df.rename(columns={'Close': 'close'})
    return df
def download_minute_data(ticker, start_date, end_date, interval='1m', save_csv=True, folder='data_action'):
    os.makedirs(folder, exist_ok=True)
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval=interval,
        progress=False
    )
 
    required = ['Open', 'High', 'Low', 'Close', 'Volume']
    if df.empty or not all(col in df.columns for col in required):
        print(f"Erreur sur {ticker} : colonnes manquantes ou pas de data sur cette période !")
        return None
    df = df.reset_index()
    df = df.rename(columns={'Datetime': 'timestamp',
                           'Open': 'open', 'High': 'high',
                           'Low': 'low', 'Close': 'close',
                           'Volume': 'volume'})
    df = df[['timestamp','open','high','low','close','volume']]
    if save_csv:
        filename = f"{folder}/{ticker}_minute_{start_date}_{end_date}.csv"
        df.to_csv(filename, index=False)
        print(f"Saved to {filename} ({df.shape[0]} rows)")
    return df
# Extraction crypto via ccxt
def download_crypto_data(symbol='BTC/USDT', timeframe='1h', limit=1000):
    import ccxt
    binance = ccxt.binance()
    ohlcv = binance.fetch_ohlcv(symbol, timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df[['timestamp', 'close']]

# Extraction forex via yfinance
def download_fx_data(ticker='EURUSD=X', interval='1h', period='60d'):
    return download_stock_data(ticker, interval, period)

def save_df_fc(df, filename):
    os.makedirs('data_forex_crypto', exist_ok=True)
    df.to_csv(f'data_forex_crypto/{filename}', index=False)

def save_df_action(df, filename):
    os.makedirs('data_action', exist_ok=True)
    df.to_csv(f'data_action/{filename}', index=False)

def main():
    actions_list = ['AAPL', 'MSFT', 'GOOG', 'TSLA']  

    start_date = '2025-11-10'
    end_date   = '2025-11-17'
    interval   = '1m'
    folder     = 'data_action'
     
    
    cryptos = ['BTC/USDT', 'ETH/USDT']
    fx = ['EURUSD=X', 'USDJPY=X']
    for ticker in actions_list:
        try:
            download_minute_data(ticker, start_date, end_date, interval=interval, folder=folder)
        except Exception as e:
            print(f"Erreur sur {ticker} : {e}")




    # Cryptos
    for symbol in cryptos:
        name = symbol.replace('/', '').lower()
        filename = f"{name}_hour.csv"
        if file_exists(filename):
            print(f"Déjà téléchargé : {filename}")
        else:
            df = download_crypto_data(symbol=symbol, timeframe='1h', limit=1000)
            save_df_fc(df, filename)
            print(f"Crypto téléchargée : {symbol}")

    # Forex/Matières premières
    import yfinance as yf
    for ticker in fx:
    
        name = ticker.replace('=', '').replace('X', '').lower()  # EURUSD=X → eurusd
        filename = f"{name}_hour.csv"
        if file_exists(filename):
            print(f"Déjà téléchargé : {filename}")
        else:
            
            df = download_fx_data(ticker=ticker, interval='1h', period='60d')
            save_df_fc(df, filename)
            print(f"Forex/commodité téléchargée : {ticker} (sauvegardé dans {filename})")
 

if __name__ == "__main__":
    main()
