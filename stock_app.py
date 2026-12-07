"""
StockHawk: a beginner-friendly stock explorer (vibrant edition).
(Educational only. Not financial advice.)

Install:  python -m pip install streamlit yfinance scikit-learn plotly pandas numpy
Run:      python -m streamlit run stock_app.py

Tip: all colors live in the PALETTE block below, so you can re-theme the app by editing a few lines.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
import anthropic
from sklearn.ensemble import GradientBoostingClassifier

from hawk_chat import stream_reply, summarize_analysis

APP_NAME = "StockHawk"

# ------------------------------------------------------------------ PALETTE
INK = "#1E1B4B"        # main text (deep indigo)
MUTED = "#5B5B7B"      # secondary text
LINE = "#E4E1F8"       # borders
BG = "#F6F5FF"         # page background (soft lavender)
INDIGO = "#4F46E5"
VIOLET = "#7C3AED"
PINK = "#DB2777"
AMBER = "#F59E0B"      # the hawk's golden eye
UP = "#059669"
UP_TINT = "#ECFDF5"
DOWN = "#E11D48"
DOWN_TINT = "#FFF1F2"
NEUTRAL = "#6B7280"
NEUTRAL_TINT = "#F3F4F6"

HEAD_FONT = "Sora"
BODY_FONT = "DM Sans"

# AI helper settings
AI_MODEL = "claude-haiku-5-5"   # fast and low cost; use "claude-sonnet-5-5" for smarter answers
MAX_QUESTIONS = 15              # questions allowed per visitor session (helps control cost)

st.set_page_config(page_title=APP_NAME, page_icon="🦅", layout="wide")

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Sora:wght@600;700;800&display=swap');

html, body, [class*="css"], .stApp {{ font-family: '{BODY_FONT}', sans-serif; }}
.stApp {{ background: {BG}; color: {INK}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label,
.stApp li, .stApp [data-testid="stMarkdownContainer"] {{ color: {INK}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ font-family: '{HEAD_FONT}', sans-serif; }}
.stApp [data-testid="stCaptionContainer"], .stApp small {{ color: {MUTED}; }}

#MainMenu, footer, header [data-testid="stToolbar"] {{ visibility: hidden; }}
.block-container {{ padding-top: 1.6rem; max-width: 1150px; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {LINE}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 2rem; }}
[data-testid="stForm"] {{ border: none; padding: 0; }}
.side-brand {{
    font-family: '{HEAD_FONT}', sans-serif; font-weight: 800; font-size: 1.5rem; margin: 0;
    background: linear-gradient(120deg, {INDIGO}, {PINK}); -webkit-background-clip: text;
    background-clip: text; color: transparent;
}}

/* hero banner */
.hero {{
    background: linear-gradient(120deg, #4338CA 0%, {VIOLET} 55%, {PINK} 100%);
    border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
    box-shadow: 0 12px 30px rgba(79, 70, 229, 0.25);
}}
.hero-brand {{
    font-family: '{HEAD_FONT}', sans-serif; font-size: 2.1rem; font-weight: 800;
    color: #FFFFFF; margin: 0; letter-spacing: -0.5px;
}}
.hero-tag {{ color: #EDE9FE; margin: 6px 0 0 0; font-size: 1.05rem; }}

/* ticker row */
.tickerrow {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 6px 0 2px 0; }}
.ticker {{ font-family: '{HEAD_FONT}', sans-serif; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.5px; }}
.chip {{ display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 0.95rem; }}

/* metric cards */
[data-testid="stMetric"] {{
    background: #FFFFFF; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px;
    box-shadow: inset 0 4px 0 {VIOLET}, 0 6px 18px rgba(79, 70, 229, 0.07);
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-weight: 600; }}
[data-testid="stMetricValue"] {{ font-family: '{HEAD_FONT}', sans-serif; font-weight: 700; color: {INK}; }}

/* buttons */
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button {{
    background: linear-gradient(120deg, {INDIGO}, {VIOLET}); color: #FFFFFF; border: none;
    border-radius: 10px; font-weight: 700; padding: 0.6rem 1rem;
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.3);
}}
.stButton > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] > button:hover {{ filter: brightness(1.1); color: #FFFFFF; }}
.stButton > button[kind="secondary"] {{
    background: #FFFFFF; color: {INK}; border: 1px solid {LINE}; border-radius: 10px; font-weight: 600;
}}
.stButton > button:focus-visible, [data-testid="stFormSubmitButton"] > button:focus-visible {{
    outline: 3px solid #C4B5FD; outline-offset: 2px;
}}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 700; padding: 10px 14px; color: {MUTED}; }}
.stTabs [aria-selected="true"] {{ color: {VIOLET}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: linear-gradient(90deg, {INDIGO}, {PINK}); height: 3px; }}

[data-testid="stExpander"] {{ background: #FFFFFF; border: 1px solid {LINE}; border-radius: 14px; }}

/* cards */
.panel {{
    background: #FFFFFF; border: 1px solid {LINE}; border-radius: 16px; padding: 20px 22px;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.07);
}}
.tour {{
    background: #FFFFFF; border: 1px solid {LINE}; border-left: 6px solid {VIOLET};
    border-radius: 14px; padding: 16px 20px; margin-bottom: 8px;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.07);
}}
.tour-title {{ font-family: '{HEAD_FONT}', sans-serif; font-size: 1.25rem; font-weight: 800; margin: 2px 0 4px 0; color: {VIOLET}; }}
.badge {{
    display: inline-block; color: #FFFFFF; font-family: '{HEAD_FONT}', sans-serif; font-weight: 800;
    font-size: 1.5rem; padding: 6px 18px; border-radius: 999px; margin: 0 0 10px 0;
}}
.subtle {{ color: {MUTED}; font-size: 0.95rem; }}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ plain-English terms
TERMS = {
    "Stock": "A small piece of ownership in a company. If the company does well, the value of its stock can rise. If not, it can fall.",
    "Ticker symbol": "The short code a stock trades under, like AAPL for Apple or TSLA for Tesla.",
    "Closing price": "The price of a stock at the end of a trading day. It's the number most charts use.",
    "Trading day": "A day the stock market is open. Weekends and holidays don't count, so 5 trading days is about one week.",
    "Probability": "How likely something is, shown as a percentage. 50% is a coin flip. 70% means it happens about 7 times out of 10.",
    "Volatility": "How much a stock's price jumps around. High volatility means bigger swings up and down, so more risk and more surprises.",
    "Moving average": "The average closing price over the last several days, such as the last 50. It smooths out the daily noise so you can see the general direction.",
    "RSI": "Relative Strength Index. A score from 0 to 100 showing how fast the price has been rising or falling lately. Above about 70 can mean a fast rise, and below about 30 can mean a fast drop. It's a clue, not a rule.",
    "Trading volume": "How many shares were bought and sold in a day. High volume means lots of interest in the stock.",
    "Model": "A computer program that looks for patterns in past data to make an estimate. It isn't magic. It only finds patterns that already happened.",
    "Backtest": "Testing an idea on past data to see how it would have done. Here, the model never sees the answers in advance, so it can't cheat.",
    "Accuracy": "How often the model's up-or-down guess turned out to be right.",
    "Baseline": "A simple comparison to beat. Here it's always guessing 'up'. If a model can't beat the baseline, it isn't adding much.",
    "Buy and hold": "Buying a stock and keeping it without trading in and out.",
    "Signal strictness": "How confident the model has to be before StockHawk says a stock leans up or down. Higher means fewer, but more cautious, signals.",
    "Bull and bear markets": "In a bull market prices are generally rising. In a bear market prices are generally falling.",
    "Diversification": "Spreading your money across many investments so one bad pick doesn't hurt you too much.",
}


def tip(term: str) -> str:
    return f"{term}: {TERMS[term]}"


FRIENDLY = {
    "ret_1": "1-day change",
    "ret_5": "5-day change",
    "ret_10": "10-day change",
    "ret_20": "1-month change",
    "ret_60": "3-month change",
    "vol_10": "Volatility (2 weeks)",
    "vol_30": "Volatility (6 weeks)",
    "sma10_gap": "Price vs. 10-day average",
    "sma50_gap": "Price vs. 50-day average",
    "rsi": "RSI (momentum)",
    "volume_chg_5": "Trading volume change",
    "hi_lo_range": "Daily high-low range",
}

TOUR = [
    (
        "Welcome to StockHawk",
        "StockHawk looks at a stock's past prices and estimates the odds that its price will be higher soon. "
        "It also shows how well that method has worked in the past. It's built for learning, so nothing here is "
        "a recommendation to buy or sell.",
    ),
    (
        "Step 1: Pick a stock",
        "Use the panel on the left. Type a stock symbol (like AAPL for Apple), choose how much history to learn from, "
        "and choose how far ahead to look. Then select Run analysis. Hover over any small ? icon to see what a term means.",
    ),
    (
        "Step 2: Read the dial",
        "The dial shows the chance the price is higher by your chosen date. Think of 50% as a coin flip. "
        "The further from 50%, the more confident the model is, though it can still be wrong.",
    ),
    (
        "Step 3: Check if it's reliable",
        "Open the tab called How reliable is it? It replays the past to show whether the model beat a simple guess. "
        "Many stocks are hard to predict, so don't be surprised if it didn't.",
    ),
    (
        "Step 4: Learn the words",
        "Stuck on a word like volatility or RSI? Open the Glossary tab for plain-English definitions you can search.",
    ),
    (
        "Step 5: Ask the Hawk",
        "Have a question, like 'What's an index fund?' or 'I have $500, where do I start?' Open the Ask the Hawk tab "
        "and type it in. The Hawk explains things in plain words. It teaches, and it doesn't give personal financial advice. "
        "You can replay this tour any time from the left panel.",
    ),
]


def tour_go(delta: int) -> None:
    st.session_state.tour = st.session_state.tour + delta


def tour_end() -> None:
    st.session_state.tour = None


def tour_start() -> None:
    st.session_state.tour = 0


if "tour" not in st.session_state:
    st.session_state.tour = 0


SYSTEM_PROMPT = f"""You are the Hawk, the friendly guide inside {APP_NAME}, a stock-learning app for students and adults who are new to investing.

How to answer:
- Use plain, beginner-friendly words. When you use a finance term, explain it in a few words.
- Keep answers short, usually under 180 words. Use short paragraphs or a few bullets.
- Teach concepts and options rather than telling someone what to buy. Never promise returns and never claim anyone can predict prices.
- For questions like "I have $500, what should I invest in?", explain the general things to consider (an emergency fund first, paying off high-interest debt, time horizon, comfort with risk, fees, and diversification), describe common beginner-friendly categories such as broad index funds or ETFs, and ask one or two short questions about their goals and timeline. Do not name a specific stock or fund as the one to buy.
- Remind people briefly, and only when relevant, that this is education and not financial advice, and that a licensed financial advisor can help with personal decisions.
- If asked about something unrelated to money, investing, or using the app, politely steer back.
- Be honest about uncertainty. StockHawk's model often does not beat simple guessing, and you should say so when asked how reliable it is."""


def get_client():
    """Returns an Anthropic client if an API key is saved in Streamlit secrets, otherwise None."""
    try:
        key = st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        return None
    return anthropic.Anthropic(api_key=key)


def set_pending(question: str) -> None:
    st.session_state.pending_q = question


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family=f"{BODY_FONT}, sans-serif", color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=1.08, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#EEEBFB", zeroline=False)
    return fig


# ------------------------------------------------------------------ data + model
@st.cache_data(ttl=3600, show_spinner=False)
def load(t: str, p: str) -> pd.DataFrame:
    try:
        df = yf.download(t, period=p, auto_adjust=True, progress=False)
    except Exception:
        return pd.DataFrame()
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


def walk_forward(X, y, h, min_train=200, step=21):
    """Retrain every `step` days using only data that was fully known at the time."""
    preds = pd.Series(index=X.index, dtype=float)
    for start in range(min_train, len(X), step):
        train_end = start - h
        if train_end < 50:
            continue
        model = new_model().fit(X.iloc[:train_end], y.iloc[:train_end])
        end = min(start + step, len(X))
        preds.iloc[start:end] = model.predict_proba(X.iloc[start:end])[:, 1]
    return preds.dropna()


@st.cache_data(ttl=3600, show_spinner=False)
def analyze(t: str, p: str, h: int):
    df = load(t, p)
    if df.empty or len(df) < 150:
        return None
    feats = make_features(df)
    future = df["Close"].shift(-h) / df["Close"] - 1
    target = (future > 0).astype(float).where(future.notna())
    labeled = feats.assign(y=target).dropna()
    if len(labeled) < 120:
        return None
    X, y = labeled.drop(columns="y"), labeled["y"]
    model = new_model().fit(X, y)
    p_up = float(model.predict_proba(feats.dropna().iloc[[-1]])[0, 1])
    preds = walk_forward(X, y, h)
    return dict(
        df=df,
        p_up=p_up,
        preds=preds,
        actual=y.loc[preds.index],
        importance=pd.Series(model.feature_importances_, index=X.columns),
    )


# ------------------------------------------------------------------ sidebar
PERIOD_LABELS = {"1y": "1 year", "5y": "5 years", "10y": "10 years"}

with st.sidebar:
    st.markdown(f'<p class="side-brand">🦅 {APP_NAME}</p>', unsafe_allow_html=True)
    st.caption("Pick a stock, choose your settings, and let the hawk take a look.")
    with st.form("controls"):
        ticker_in = st.text_input("Stock symbol", "AAPL", help=tip("Ticker symbol"))
        period_in = st.radio(
            "History to learn from",
            list(PERIOD_LABELS),
            index=1,
            horizontal=True,
            format_func=PERIOD_LABELS.get,
            help="How far back the model looks for patterns. More history usually gives it more to learn from. 1 year is often too little to test properly.",
        )
        horizon_in = st.slider(
            "Look ahead (trading days)",
            1,
            20,
            5,
            help=tip("Trading day") + " Choose how far ahead you want the estimate.",
        )
        threshold_in = st.slider(
            "Signal strictness", 0.50, 0.70, 0.55, 0.01, help=TERMS["Signal strictness"]
        )
        submitted = st.form_submit_button("Run analysis", type="primary", use_container_width=True)
    st.button("Replay the tour", on_click=tour_start, key="tour_replay", use_container_width=True)

if submitted or "params" not in st.session_state:
    st.session_state.params = (ticker_in.upper().strip(), period_in, horizon_in, threshold_in)
ticker, period, horizon, threshold = st.session_state.params

# ------------------------------------------------------------------ hero
st.markdown(
    f"""<div class="hero">
    <div class="hero-brand">🦅 {APP_NAME}</div>
    <div class="hero-tag">Sharp eyes on the market. Learn how stocks move, and how well predictions hold up.</div>
    </div>""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ guided tour
step = st.session_state.tour
if step is not None:
    title, body = TOUR[step]
    st.markdown(
        f'<div class="tour"><div class="subtle">Quick tour: step {step + 1} of {len(TOUR)}</div>'
        f'<p class="tour-title">{title}</p><p>{body}</p></div>',
        unsafe_allow_html=True,
    )
    b1, b2, b3, _ = st.columns([1, 1, 1.2, 5])
    if step > 0:
        b1.button("Back", on_click=tour_go, args=(-1,), key="tour_back")
    if step < len(TOUR) - 1:
        b2.button("Next", on_click=tour_go, args=(1,), key="tour_next", type="primary")
    else:
        b2.button("Finish", on_click=tour_end, key="tour_finish", type="primary")
    b3.button("Skip tour", on_click=tour_end, key="tour_skip")
    st.write("")

# ------------------------------------------------------------------ analysis
if not ticker:
    st.info("Enter a stock symbol in the left panel, then select Run analysis.")
    st.stop()

with st.spinner(f"Analyzing {ticker}..."):
    result = analyze(ticker, period, horizon)

if result is None:
    st.error(
        f"Couldn't analyze '{ticker}'. Check that the symbol is correct, "
        "or choose a longer history (5 or 10 years) if the company is new."
    )
    st.stop()

df, p_up = result["df"], result["p_up"]
close = df["Close"]
last_close = float(close.iloc[-1])
last_move = float(close.pct_change().iloc[-1])
as_of = df.index[-1].strftime("%b %d, %Y")

move_color, move_tint, move_arrow = (UP, UP_TINT, "▲") if last_move >= 0 else (DOWN, DOWN_TINT, "▼")
st.markdown(
    f"""<div class="tickerrow">
    <span class="ticker">{ticker}</span>
    <span class="chip" style="background:#EDE9FE;color:#5B21B6">${last_close:,.2f}</span>
    <span class="chip" style="background:{move_tint};color:{move_color}">{move_arrow} {last_move:+.2%} last trading day</span>
    </div>
    <div class="subtle">As of {as_of}. Learning from {PERIOD_LABELS[period]} of daily prices.</div>""",
    unsafe_allow_html=True,
)
st.write("")

if p_up >= threshold:
    verdict, color, tint, icon = "Leans up", UP, UP_TINT, "▲"
elif p_up <= 1 - threshold:
    verdict, color, tint, icon = "Leans down", DOWN, DOWN_TINT, "▼"
else:
    verdict, color, tint, icon = "No clear lean", NEUTRAL, NEUTRAL_TINT, "●"

gauge = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=p_up * 100,
        number=dict(suffix="%", font=dict(size=44, color=INK, family=f"{HEAD_FONT}, sans-serif")),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor=LINE),
            bar=dict(color=color, thickness=0.3),
            bgcolor="white",
            borderwidth=0,
            steps=[
                dict(range=[0, 100 * (1 - threshold)], color="#FFD9E0"),
                dict(range=[100 * (1 - threshold), 100 * threshold], color="#ECEBFA"),
                dict(range=[100 * threshold, 100], color="#C9F2E0"),
            ],
        ),
    )
)
gauge.update_layout(
    height=230,
    margin=dict(l=20, r=20, t=20, b=0),
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family=f"{BODY_FONT}, sans-serif"),
)

left, right = st.columns([1, 1.15], gap="large")
with left:
    st.markdown(
        f'<div class="panel"><div class="subtle">The hawk\'s view: chance the price is higher in {horizon} trading days</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)
with right:
    st.markdown(
        f"""<div class="panel" style="background:{tint}; border-left:6px solid {color};">
        <span class="badge" style="background:{color}">{icon} {verdict}</span>
        <p>StockHawk estimates a <b>{p_up:.0%}</b> chance that {ticker} closes higher
        {horizon} trading days from now. A result near 50% means the model sees no real edge.
        This is a probability, not a promise.</p></div>""",
        unsafe_allow_html=True,
    )

st.write("")
with st.expander("What does this mean?"):
    st.markdown(
        f"""
- **The dial** shows a *probability*: how likely the model thinks it is that the price will be higher. 50% is a coin flip.
- **Leans up / Leans down / No clear lean** is based on your *signal strictness* ({threshold:.0%}). The model must be at least that
  confident (or at most {1 - threshold:.0%}) to lean one way.
- **A lean is not advice.** Even a confident-looking estimate can be wrong, which is why the next tabs show how reliable the method has been.
"""
    )

st.write("")
tab_price, tab_test, tab_why, tab_gloss, tab_how, tab_hawk = st.tabs(
    ["Price history", "How reliable is it?", "What drives the estimate", "Glossary", "How it works", "Ask the Hawk"]
)

# ---- Price history
with tab_price:
    daily = close.pct_change().dropna()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Change over {PERIOD_LABELS[period]}",
        f"{close.iloc[-1] / close.iloc[0] - 1:+.1%}",
        help="How much the price moved from the start of this history to the latest close.",
    )
    m2.metric("Highest close", f"${close.max():,.2f}", help=tip("Closing price"))
    m3.metric("Lowest close", f"${close.min():,.2f}", help=tip("Closing price"))
    m4.metric("Typical daily swing", f"{daily.std():.1%}", help=tip("Volatility"))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=close, name="Closing price", line=dict(color=VIOLET, width=2.5)))
    fig.add_trace(
        go.Scatter(
            x=close.index,
            y=close.rolling(50).mean(),
            name="50-day average",
            line=dict(color=AMBER, width=2, dash="dot"),
        )
    )
    st.plotly_chart(style_fig(fig, 400), use_container_width=True)

    with st.expander("What does this mean?"):
        st.markdown(
            """
- The **purple line** is the stock's *closing price* each day.
- The **gold dotted line** is the *50-day moving average*. When the price is above it, the stock has recently been doing better than usual. When it's below, worse.
- **Typical daily swing** is the stock's *volatility*. It's about how much the price usually moves in a day. Bigger numbers mean a bumpier ride.
"""
        )

# ---- Reliability
with tab_test:
    preds, actual = result["preds"], result["actual"]
    if len(preds) < 50:
        st.info("There isn't enough history for a meaningful test. Choose 5 or 10 years.")
    else:
        st.caption(
            "To test itself, StockHawk replays history: it learns only from the past, "
            "predicts the next stretch it hasn't seen, then repeats. This is called a backtest."
        )
        model_acc = float(((preds > 0.5).astype(float) == actual).mean())
        base_acc = float(actual.mean())

        daily_ret = close.pct_change().reindex(preds.index)
        position = (preds > threshold).astype(float).shift(1).fillna(0)
        strat = (1 + position * daily_ret).cumprod()
        buyhold = (1 + daily_ret).cumprod()

        a, b, c, d = st.columns(4)
        a.metric(
            "Model accuracy",
            f"{model_acc:.1%}",
            f"{(model_acc - base_acc) * 100:+.1f} pts vs. always guessing up",
            help=tip("Accuracy"),
        )
        b.metric("Always guessing up", f"{base_acc:.1%}", help=tip("Baseline"))
        c.metric(
            "Model strategy",
            f"{strat.iloc[-1] - 1:+.1%}",
            help="What you would have earned by holding the stock only on days the model leaned up, and sitting in cash otherwise.",
        )
        d.metric("Buy and hold", f"{buyhold.iloc[-1] - 1:+.1%}", help=tip("Buy and hold"))

        if model_acc > base_acc + 0.02:
            st.success("The model beat the simple baseline here. That's encouraging, but past results don't guarantee future ones.")
        else:
            st.warning(
                "The model didn't clearly beat simply guessing 'up' for this stock and period. "
                "That's common: most price movement is hard to predict."
            )

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=strat.index, y=strat, name="Model strategy", line=dict(color=VIOLET, width=2.5)))
        fig.add_trace(go.Scatter(x=buyhold.index, y=buyhold, name="Buy and hold", line=dict(color=AMBER, width=2.5)))
        fig.update_yaxes(title="Growth of $1")
        st.plotly_chart(style_fig(fig, 380), use_container_width=True)
        st.caption(
            "The strategy ignores fees, taxes and slippage (small price gaps when trading), all of which lower real-world results."
        )

        with st.expander("What does this mean?"):
            st.markdown(
                """
- **Model accuracy** is how often the up-or-down guess was right during the backtest.
- **Always guessing up** is the *baseline*. If the model can't beat it, it isn't adding much.
- **Model strategy vs. Buy and hold** compares following the model (purple) with simply owning the stock the whole time (gold).
  If the gold line ends higher, the model didn't help.
- A model that looks great in a backtest can still fail with real money. Treat strong results with healthy suspicion.
"""
            )

# ---- Drivers
with tab_why:
    imp = result["importance"].rename(index=FRIENDLY).sort_values()
    fig = go.Figure(
        go.Bar(
            x=imp.values,
            y=imp.index,
            orientation="h",
            marker=dict(color=imp.values, colorscale=[[0, "#DDD6FE"], [1, VIOLET]]),
        )
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Relative influence on the estimate")
    st.plotly_chart(style_fig(fig, 420), use_container_width=True)

    with st.expander("What does this mean?"):
        st.markdown(
            """
These bars show which *clues* the model relied on most. A longer, darker bar means more influence on the estimate.

- **Changes** (like 5-day change) are how much the price has moved recently.
- **Volatility** is how much the price jumps around.
- **Price vs. average** compares today's price to its recent *moving average*.
- **RSI** measures how fast the price has been rising or falling.

Influence doesn't mean cause. A clue the model likes isn't necessarily the reason the price moves.
"""
        )

# ---- Glossary
with tab_gloss:
    st.caption("Plain-English meanings for the words used in StockHawk.")
    query = st.text_input(
        "Search the glossary",
        placeholder="Try 'volatility' or 'RSI'",
        label_visibility="collapsed",
    ).strip().lower()
    shown = {k: v for k, v in TERMS.items() if query in k.lower() or query in v.lower()}
    if not shown:
        st.info("No terms match that search. Try a different word.")
    for term in sorted(shown):
        st.markdown(f"**{term}**  \n{shown[term]}")

# ---- How it works
with tab_how:
    st.markdown(
        f"""
**1. It collects the price history.** Daily prices and trading volume for {ticker}, from Yahoo Finance.

**2. It turns prices into clues.** Recent gains and losses, how jumpy the stock has been, where the price sits
compared with its recent averages, and momentum measures like RSI.

**3. It learns from what followed.** For each past day, it checks whether the price was higher {horizon} trading days
later, then looks for patterns between the clues and those outcomes.

**4. It estimates the odds for today.** The result is a probability, shown in the dial at the top.

**5. It checks itself honestly.** The reliability tab replays history so the model never sees the answers in
advance, and compares it with simple alternatives.

Markets are noisy, and patterns fade once many people use them. Use {APP_NAME} to explore and learn, not as a reason to
buy or sell. A common rule for new investors is *diversification*: don't put all your money in one stock.
"""
    )

st.caption(f"{APP_NAME} is an educational tool and not financial advice.")

# ---- Ask the Hawk
with tab_hawk:
    st.subheader("Ask the Hawk")
    st.caption("Ask about investing basics or the analysis on your screen. Educational only, not financial advice.")

    client = get_client()
    if client is None:
        st.info("To enable Ask the Hawk, add ANTHROPIC_API_KEY to your Streamlit app's Secrets. The rest of StockHawk works without it.")
        st.code('ANTHROPIC_API_KEY = "your-anthropic-api-key"', language="toml")
    else:
        if "hawk_history" not in st.session_state:
            st.session_state.hawk_history = []
        if "hawk_question_count" not in st.session_state:
            st.session_state.hawk_question_count = 0

        for message in st.session_state.hawk_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if st.session_state.hawk_question_count >= MAX_QUESTIONS:
            st.warning("You've reached the question limit for this browser session.")
        else:
            question = st.chat_input("Ask about stocks, investing terms, or this estimate...")
            if question:
                st.session_state.hawk_history.append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.markdown(question)

                screen_context = summarize_analysis(
                    ticker, result, PERIOD_LABELS[period], horizon, threshold, FRIENDLY
                )

                def run_hawk_analysis(other_ticker: str) -> str:
                    other = analyze(other_ticker, period, horizon)
                    if other is None:
                        return f"Could not analyze {other_ticker}. Check the ticker or try a longer history."
                    return summarize_analysis(
                        other_ticker, other, PERIOD_LABELS[period], horizon, threshold, FRIENDLY
                    )

                with st.chat_message("assistant"):
                    answer = st.write_stream(
                        stream_reply(
                            client,
                            st.session_state.hawk_history[:-1],
                            question,
                            screen_context,
                            run_hawk_analysis,
                        )
                    )
                st.session_state.hawk_history.append({"role": "assistant", "content": str(answer or "")})
                st.session_state.hawk_question_count += 1
