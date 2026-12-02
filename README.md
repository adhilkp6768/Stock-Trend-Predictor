# Stock Trend Predictor

A Flask web app that predicts whether a stock's price will be **up or down** after a week, a month or a year, using an XGBoost classifier trained on technical indicators from Yahoo Finance data.

Academic project exploring machine learning on financial time series. It is not investment advice.

## How it works

1. **Pick a stock.** Choose one of ten tickers (AAPL, MSFT, GOOGL, TSLA, NVDA, AMD, INTC, JPM, BAC, WMT) or type any ticker symbol.
2. **Pick a horizon.** Weekly (5 trading days), monthly (21) or yearly (252).
3. **Data.** Up to two years of daily prices are downloaded with `yfinance`, falling back to shorter periods if needed.
4. **Features.** 17 indicators are computed per day: SMA 10/50, EMA 20, RSI, MACD and signal, Bollinger Bands, volatility, momentum, lagged returns, a true-range average, plus price and volume.
5. **Model.** An XGBoost classifier (200 trees, depth 5) learns whether the close price *N* days later is higher than today's.
6. **Result.** The app shows the predicted trend, the model's confidence, its accuracy on a held-out 20% test split, and a price chart with the indicators.

If Yahoo Finance returns no data, the app falls back to randomly generated prices so the interface still works. Results in that case are not meaningful.

## Tech stack

Python · Flask · XGBoost · scikit-learn · pandas · NumPy · yfinance · Matplotlib · Gunicorn

## Run it locally

```bash
git clone https://github.com/adhilkp6768/Stock-Trend-Predictor.git
cd Stock-Trend-Predictor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd SMTPG
python run.py
```

Then open http://127.0.0.1:5000.

## Project layout

```
SMTPG/
├── run.py                  # Flask entry point, loads ticker details and live prices
├── app/
│   ├── routes/main_routes.py   # Home (predict), About, Contact pages
│   ├── models/predictor.py     # XGBoost training and prediction
│   └── utils/
│       ├── data_handler.py     # Yahoo Finance download and feature engineering
│       └── visualizer.py       # Matplotlib trend chart
├── templates/              # HTML pages
└── stock_predictor.py      # Earlier single-file version
```

## Limitations

- The train/test split is random, not chronological, so the reported accuracy is optimistic for time-series data.
- The model is retrained on every request, so the first prediction for a ticker takes a few seconds.
- Stock prices are noisy and directional accuracy near 50% is normal. Treat the output as a learning exercise.

## Author

**Adhil KP** · [GitHub](https://github.com/adhilkp6768) · [LinkedIn](https://www.linkedin.com/in/adhil-kp)
