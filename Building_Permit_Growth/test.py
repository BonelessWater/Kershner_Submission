import yfinance as yf
import pandas as pd
from time import sleep

tickers = [
    'DHI','PHM','LEN','NVR','KBH','TOL',
    'MAS','MLM',
    'ITB',
    'EQR','AVB','ESS',
    'SPY'
]

dfs = []

for t in tickers:
    print(f"Downloading {t}")
    df = yf.download(
        t,
        start="2020-01-01",
        progress=False,
        auto_adjust=False
    )
    if not df.empty:
        df['Ticker'] = t
        dfs.append(df)
    sleep(0.5)   # 🔑 prevents Yahoo throttling

data = pd.concat(dfs)
print(data.head())
