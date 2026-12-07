"""
Stock Direction Predictor (educational)

Install:  pip install streamlit yfinance scikit-learn plotly pandas numpy
Run:      streamlit run stock_predictor.py

What it does:
  1. Downloads 1, 5 or 10 years of daily prices (Yahoo Finance via yfinance).
  2. Builds technical features (returns, volatility, moving averages, RSI, volume).
  3. Trains a gradient-boosting model to estimate P(price is higher in N days).
  4. Honestly tests itself with a walk-forward backtest (it only ever trains on
     the past, then predicts the unseen future) and compares to simple baselines.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier

st.set_page_config(page_title="Stock Direction Predictor", layout="wide")
st.title("Stock Direction Predictor")
st.caption("Educational tool only. Not financial advice. Markets are noisy; expect modest edge at best.")

# ---------------------------------------------------------------- sidebar
ticker = st.sidebar.text_input("Ticker", "AAPL").upper().strip()
period = st.sidebar.selectbox("History to use", ["1y", "5y", "10y"], index=1)
horizon = st.sidebar.slider("Predict direction N trading days ahead", 1, 20, 5)
threshold = st.sidebar.slider("Buy signal if P(up) above", 0.50, 0.70, 0.55, 0.01)


# ---------------------------------------------------------------- data
@st.cache_data(ttl=3600, show_spinner="Downloading price history...")
def load(t: str, p: str) -> pd.DataFrame:
    df = yf.download(t, period=p, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    daily = c.pct_change()
    f = pd.DataFrame(index=df.index)
    for n in (1, 5, 10, 20, 60):
        f[f"ret_{n}"] = c.pct_change(n)
    f["vol_10"] = daily.rolling(10).std()
    f["vol_30"] = daily.rolling(30).std()
    f["sma10_gap"] = c / c.rolling(10).mean() - 1
    f["sma50_gap"] = c / c.rolling(50).mean() - 1
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi"] = 100 - 100 / (1 + gain / loss)
    f["volume_chg_5"] = df["Volume"].pct_change(5)
    f["hi_lo_range"] = (df["High"] - df["Low"]) / c
    return f.replace([np.inf, -np.inf], np.nan)


def new_model() -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0
    )


def walk_forward(X: pd.DataFrame, y: pd.Series, h: int, min_train: int = 200, step: int = 21) -> pd.Series:
    """Retrain every `step` days using only data that was fully known at the time."""
    preds = pd.Series(index=X.index, dtype=float)
    for start in range(min_train, len(X), step):
        train_end = start - h  # labels look h days ahead, so avoid peeking
        if train_end < 50:
            continue
        model = new_model().fit(X.iloc[:train_end], y.iloc[:train_end])
        end = min(start + step, len(X))
        preds.iloc[start:end] = model.predict_proba(X.iloc[start:end])[:, 1]
    return preds.dropna()


# ---------------------------------------------------------------- run
df = load(ticker, period)
if df.empty or len(df) < 150:
    st.error("Not enough data for that ticker/period. Try a longer period or a different ticker.")
    st.stop()

feats = make_features(df)
future_ret = df["Close"].shift(-horizon) / df["Close"] - 1
target = (future_ret > 0).astype(float).where(future_ret.notna())

data = feats.copy()
data["y"] = target
labeled = data.dropna()
X, y = labeled.drop(columns="y"), labeled["y"]

if len(X) < 300:
    st.warning("Short history leaves little to train and test on. Results will be unreliable; try 5y or 10y.")

# Latest prediction (trained on everything with a known outcome)
latest_row = feats.dropna().iloc[[-1]]
final_model = new_model().fit(X, y)
p_up = float(final_model.predict_proba(latest_row)[0, 1])

c1, c2, c3 = st.columns(3)
c1.metric(f"{ticker} last close", f"${df['Close'].iloc[-1]:,.2f}")
c2.metric(f"P(higher in {horizon} trading days)", f"{p_up:.1%}")
c3.metric("Model leaning", "UP" if p_up > threshold else ("DOWN/NEUTRAL" if p_up < 1 - threshold else "NO CLEAR SIGNAL"))

# ---------------------------------------------------------------- backtest
st.subheader("Honest backtest (walk-forward)")
preds = walk_forward(X, y, horizon)

if len(preds) < 50:
    st.info("Not enough history for a meaningful backtest. Choose a longer period.")
else:
    actual = y.loc[preds.index]
    model_acc = ((preds > 0.5).astype(float) == actual).mean()
    always_up_acc = actual.mean()  # baseline: always guess "up"
    st.write(
        f"Directional accuracy: **{model_acc:.1%}** vs. always-guess-up baseline **{always_up_acc:.1%}** "
        f"over {len(preds)} out-of-sample days."
    )
    if model_acc <= always_up_acc:
        st.warning("The model is not beating the naive baseline on this stock/period. That is common and normal.")

    # Simple strategy: hold when P(up) > threshold, otherwise cash. No fees or slippage.
    daily_ret = df["Close"].pct_change().reindex(preds.index)
    position = (preds > threshold).astype(float).shift(1).fillna(0)
    strat = (1 + position * daily_ret).cumprod()
    buyhold = (1 + daily_ret).cumprod()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=strat.index, y=strat, name="Model strategy"))
    fig.add_trace(go.Scatter(x=buyhold.index, y=buyhold, name="Buy & hold"))
    fig.update_layout(height=420, yaxis_title="Growth of $1", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Ignores trading costs, taxes and slippage, all of which reduce real-world results.")

# ---------------------------------------------------------------- extras
with st.expander("What is the model paying attention to?"):
    imp = pd.Series(final_model.feature_importances_, index=X.columns).sort_values()
    st.bar_chart(imp)

with st.expander("Price history"):
    fig2 = go.Figure(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"]
    ))
    fig2.update_layout(height=420, xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig2, use_container_width=True)
    
