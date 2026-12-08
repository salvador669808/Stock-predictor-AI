"""
hawk_chat.py: the AI behind StockHawk's "Ask the Hawk" tab.

It does two things:
  1. Turns StockHawk's own analysis (probability, backtest, drivers) into plain
     text the AI can read, so its answers are grounded in your app's numbers.
  2. Lets the AI call StockHawk's analysis itself (the `analyze_stock` tool) for
     any ticker it wants to look at, e.g. when asked "how should I invest $500?".

Needs:  pip install anthropic
Key:    set the ANTHROPIC_API_KEY environment variable (or Streamlit secrets).
"""

import re
from typing import Callable, Iterator, Optional

import anthropic

MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 1200
MAX_HISTORY = 12        # past messages sent back to the AI each turn
MAX_TOOL_ROUNDS = 4     # how many times the AI may stop to run analyses per question
MAX_ANALYSES = 6        # total analyses the AI may run per question (they are slow)
TICKER_RE = re.compile(r"^[A-Z0-9.\-]{1,10}$")

SYSTEM_PROMPT = """You are the Hawk, the built-in assistant inside StockHawk, a beginner-friendly \
educational stock explorer. StockHawk estimates the probability that a stock closes higher in a few \
trading days using a gradient-boosting model, and it backtests that model honestly against simple baselines.

How to answer:
- Plain English, short paragraphs, minimal jargon (explain any term you use). Keep answers focused; \
use a short list only when comparing options.
- Ground answers in StockHawk's numbers. The block "WHAT THE USER IS LOOKING AT RIGHT NOW" is the \
analysis on their screen. If they ask about, or you want to compare, other tickers, call the \
analyze_stock tool first. Never invent prices, probabilities or backtest results.
- Be honest about the model. A probability is an estimate, not a promise. Backtests often show the \
model failing to beat the always-guess-up baseline; say so when that is what the numbers show, and \
never present a high probability as a sure thing.
- For open-ended questions like "how should I invest $500?" or "what is most likely to succeed?", \
be genuinely useful rather than evasive: explain that nobody can know which pick will succeed, then \
walk through the things that matter most (time horizon, risk tolerance, diversification, low-cost \
broad index funds or ETFs versus individual stocks, fees, fractional shares, spreading purchases over \
time, and having an emergency fund and no high-interest debt first). You may sketch example \
allocations as illustrations of how people think about it, and you may use StockHawk's analysis of a \
few relevant tickers as supporting evidence, but present them as options to consider, not \
instructions, and say what could go wrong. If one detail would change your answer a lot (like how \
long they can leave the money invested), give your best general answer and then ask for it.
- You are not a financial advisor and this is educational. Say so briefly when you discuss what to \
do with real money, not on every message.
- Stay on topic: investing, markets, and how StockHawk works. Politely decline anything else.
"""

TOOLS = [
    {
        "name": "analyze_stock",
        "description": (
            "Run StockHawk's own analysis on a stock or ETF ticker using the user's current "
            "sidebar settings. Returns the latest close, the model's probability of a higher "
            "close, the walk-forward backtest vs. the always-guess-up baseline and buy-and-hold, "
            "and what drives the estimate. Takes several seconds, so only call it for tickers "
            "that matter to the question (a handful at most)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "Ticker symbol as used on Yahoo Finance, e.g. AAPL, MSFT, VOO.",
                }
            },
            "required": ["ticker"],
        },
    }
]


def summarize_analysis(
    ticker: str,
    result: dict,
    period_label: str,
    horizon: int,
    threshold: float,
    friendly: Optional[dict] = None,
) -> str:
    """Describe one StockHawk analysis result as plain text for the AI."""
    df, p_up = result["df"], result["p_up"]
    close = df["Close"]
    daily = close.pct_change().dropna()

    if p_up >= threshold:
        lean = "Leans up"
    elif p_up <= 1 - threshold:
        lean = "Leans down"
    else:
        lean = "No clear lean"

    lines = [
        f"Ticker: {ticker}",
        f"Last close: ${float(close.iloc[-1]):,.2f} on {df.index[-1]:%b %d, %Y}",
        f"Change over {period_label}: {float(close.iloc[-1] / close.iloc[0] - 1):+.1%}",
        f"Typical daily swing (volatility): {float(daily.std()):.1%}",
        f"Model estimate: {p_up:.0%} chance of closing higher in {horizon} trading days "
        f"(verdict: {lean}; signal strictness {threshold:.0%})",
    ]

    preds, actual = result["preds"], result["actual"]
    if len(preds) >= 50:
        model_acc = float(((preds > 0.5).astype(float) == actual).mean())
        base_acc = float(actual.mean())
        daily_ret = close.pct_change().reindex(preds.index)
        position = (preds > threshold).astype(float).shift(1).fillna(0)
        strat = float((1 + position * daily_ret).cumprod().iloc[-1] - 1)
        buyhold = float((1 + daily_ret).cumprod().iloc[-1] - 1)
        beat = "beat" if model_acc > base_acc + 0.02 else "did NOT clearly beat"
        lines += [
            f"Backtest over {len(preds)} out-of-sample days: model accuracy {model_acc:.1%} vs. "
            f"always-guess-up baseline {base_acc:.1%} (the model {beat} the baseline)",
            f"Backtest strategy return {strat:+.1%} vs. buy and hold {buyhold:+.1%} "
            "(ignores fees, taxes and slippage)",
        ]
    else:
        lines.append("Backtest: not enough history for a meaningful test.")

    friendly = friendly or {}
    top = result["importance"].sort_values(ascending=False).head(3)
    lines.append("Biggest drivers of the estimate: " + ", ".join(friendly.get(k, k) for k in top.index))
    return "\n".join(lines)


def stream_reply(
    client: "anthropic.Anthropic",
    history: list,
    user_message: str,
    screen_context: str,
    run_analysis: Callable[[str], str],
) -> Iterator[str]:
    """
    Yield the AI's answer piece by piece (works with st.write_stream).

    history          earlier turns as [{"role": "user"|"assistant", "content": str}, ...]
    screen_context   text describing the analysis currently on screen
    run_analysis     function(ticker) -> text summary; called when the AI uses analyze_stock
    """
    past = list(history[-MAX_HISTORY:])
    while past and past[0]["role"] != "user":
        past.pop(0)
    messages = past + [{"role": "user", "content": user_message}]
    system = SYSTEM_PROMPT + "\nWHAT THE USER IS LOOKING AT RIGHT NOW:\n" + screen_context

    analyses_run = 0
    try:
        for round_no in range(MAX_TOOL_ROUNDS + 1):
            extra = {}
            if round_no == MAX_TOOL_ROUNDS:
                extra["tool_choice"] = {"type": "none"}  # out of rounds: force a written answer

            with client.messages.stream(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=system,
                tools=TOOLS,
                messages=messages,
                **extra,
            ) as stream:
                for text in stream.text_stream:
                    yield text
                final = stream.get_final_message()

            if final.stop_reason != "tool_use":
                return

            messages.append({"role": "assistant", "content": final.content})
            results = []
            for block in final.content:
                if block.type != "tool_use":
                    continue
                ticker = str(block.input.get("ticker", "")).upper().strip()
                if not TICKER_RE.match(ticker):
                    output = f"'{ticker}' is not a valid ticker symbol."
                elif analyses_run >= MAX_ANALYSES:
                    output = "Analysis limit reached for this question. Answer with what you already have."
                else:
                    analyses_run += 1
                    yield f"\n\n*Checking {ticker}...*\n\n"
                    try:
                        output = run_analysis(ticker)
                    except Exception:
                        output = f"Could not analyze {ticker} right now."
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            messages.append({"role": "user", "content": results})

    except anthropic.AuthenticationError:
        yield "\n\nThe API key was rejected. Check that ANTHROPIC_API_KEY is correct."
    except anthropic.RateLimitError:
        yield "\n\nThe AI service is busy right now. Please try again in a moment."
    except anthropic.APIConnectionError:
        yield "\n\nI couldn't reach the AI service. Check your internet connection and try again."
    except anthropic.APIError:
        yield "\n\nSomething went wrong talking to the AI service. Please try again."
