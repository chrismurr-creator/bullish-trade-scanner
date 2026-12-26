import os
import datetime
import pandas as pd
import yfinance as yf
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Daily Bullish Call & Momentum Agent", layout="wide")
st.title("📈 Daily Bullish Momentum & Call Spread Agent")
st.caption("Long-only equities, long calls, and bull call debit spreads | $5,000 Account Risk Guardrails (No Puts)")

# --- LOAD SAVED API KEY FROM SECRETS OR SIDEBAR ---
saved_key = ""
try:
    saved_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    saved_key = os.getenv("GEMINI_API_KEY", "")

with st.sidebar:
    st.header("Account & Risk Guardrails")
    api_key = st.text_input("Gemini API Key", type="password", value=saved_key)
    account_size = st.number_input("Account Balance ($)", value=5000, step=500)
    max_risk_pct = st.slider("Max Risk Per Trade (%)", min_value=1.0, max_value=10.0, value=5.0, step=0.5)
    max_risk_dollars = account_size * (max_risk_pct / 100.0)
    st.info(f"**Max Capital at Risk / Trade:** ${max_risk_dollars:,.2f}")

    st.header("Scan Universe")
    default_tickers = "NVDA, AAPL, AMD, TSLA, META, MSFT, AMZN, PLTR, COIN, NFLX, SPY, QQQ, SMH, SOXL, UBER"
    tickers_input = st.text_area("Liquid Tickers (Comma-separated)", value=default_tickers, height=100)
    min_rel_vol = st.slider("Minimum Relative Volume", 1.0, 3.0, 1.2, 0.1)

SYSTEM_PROMPT = f"""
You are a quantitative bullish momentum and call-options screening analyst.
STRICT CONSTRAINT: NEVER recommend puts, bear spreads, short selling, or bearish trades. Focus EXCLUSIVELY on bullish setups:
1. Bullish Momentum Equities (2 to 14-day swing holds)
2. Long Call Options (when implied volatility is low and a sharp breakout is underway)
3. Bull Call Debit Spreads (buying an ~0.60 delta call and selling an ~0.30 delta call at resistance to reduce cost and theta decay)

RISK GUARDRAILS:
- Account Size: ${account_size:,.2f}
- Maximum Capital at Risk per trade: ${max_risk_dollars:,.2f} ({max_risk_pct}% of account). Never recommend a contract or spread whose total debit exceeds ${max_risk_dollars:,.2f}.
- Filter out any ticker with an options bid-ask spread wider than $0.15 or price trading below its 50-day SMA.
- Never recommend holding long calls or debit spreads through an upcoming earnings announcement.
- Present exact strike prices, expiration dates, entry zones, stop-loss levels, target prices, and risk-to-reward ratios in clean Markdown tables.
"""

@st.cache_data(ttl=900)
def fetch_bullish_market_snapshot(ticker_list):
    snapshots = []
    chains_summary = {}
    today = datetime.date.today()

    for symbol in ticker_list:
        symbol = symbol.strip().upper()
        if not symbol:
            continue
        try:
            tk = yf.Ticker(symbol)
            hist = tk.history(period="3mo")
            if len(hist) < 50:
                continue

            close = hist["Close"].iloc[-1]
            prev_close = hist["Close"].iloc[-2]
            pct_change = ((close - prev_close) / prev_close) * 100
            sma20 = hist["Close"].rolling(20).mean().iloc[-1]
            sma50 = hist["Close"].rolling(50).mean().iloc[-1]
            vol = hist["Volume"].iloc[-1]
            avg_vol30 = hist["Volume"].rolling(30).mean().iloc[-1]
            rel_vol = vol / avg_vol30 if avg_vol30 > 0 else 0

            if close < sma50:
                continue

            earnings_str = "None within 14d"
            try:
                cal = tk.calendar
                if cal is not None and "Earnings Date" in cal:
                    edates = cal["Earnings Date"]
                    if len(edates) > 0:
                        earnings_str = str(edates[0])
            except Exception:
                pass

            expirations = tk.options
            selected_exp = None
            for exp in expirations:
                exp_date = datetime.datetime.strptime(exp, "%Y-%m-%d").date()
                dte = (exp_date - today).days
                if 14 <= dte <= 40:
                    selected_exp = exp
                    break

            call_candidates = []
            if selected_exp:
                opt_chain = tk.option_chain(selected_exp)
                calls = opt_chain.calls
                near_calls = calls[
                    (calls["strike"] >= close * 0.98) &
                    (calls["strike"] <= close * 1.12) &
                    (calls["volume"] > 10)
                ][["strike", "bid", "ask", "impliedVolatility", "volume", "openInterest"]]

                for _, row in near_calls.iterrows():
                    spread = round(row["ask"] - row["bid"], 2)
                    if spread <= 0.25 and row["ask"] > 0:
                        call_candidates.append({
                            "exp": selected_exp,
                            "strike": row["strike"],
                            "bid": row["bid"],
                            "ask": row["ask"],
                            "spread": spread,
                            "iv": round(row["impliedVolatility"] * 100, 1),
                            "vol": int(row["volume"]),
                            "oi": int(row["openInterest"])
                        })

            snapshots.append({
                "Ticker": symbol,
                "Price": round(close, 2),
                "1D %": round(pct_change, 2),
                "SMA 20": round(sma20, 2),
                "SMA 50": round(sma50, 2),
                "Rel Vol": round(rel_vol, 2),
                "Earnings": earnings_str,
                "Valid Calls": len(call_candidates)
            })
            chains_summary[symbol] = call_candidates
        except Exception:
            continue

    return pd.DataFrame(snapshots), chains_summary

if st.button("🚀 Run Daily Bullish Scan", type="primary"):
    if not api_key:
        st.error("Please add your Gemini API key in the sidebar or Streamlit Secrets.")
        st.stop()

    ticker_list = [t.strip() for t in tickers_input.split(",") if t.strip()]

    with st.spinner("Scanning live market data and call option chains..."):
        df_market, call_chains = fetch_bullish_market_snapshot(ticker_list)

    if df_market.empty:
        st.warning("No tickers passed the initial bullish SMA-50 filter right now.")
        st.stop()

    df_filtered = df_market[df_market["Rel Vol"] >= min_rel_vol].sort_values(by="Rel Vol", ascending=False)
    if df_filtered.empty:
        df_filtered = df_market.sort_values(by="Rel Vol", ascending=False)

    st.subheader("1. Live Bullish Technical Snapshot (Above 50-Day SMA)")
    st.dataframe(df_filtered, use_container_width=True)

    top_tickers = df_filtered["Ticker"].head(6).tolist()
    chain_payload = {t: call_chains.get(t, []) for t in top_tickers}

    user_prompt = f"""
    Today's Date: {datetime.date.today()}
    Live market snapshot for bullish candidates above their 50-day SMA:
    {df_filtered.head(6).to_markdown(index=False)}

    Live CALL option chains (14-40 DTE, strikes near the money):
    {chain_payload}

    TASKS:
    1. Rank the Top 3 Bullish Momentum Setups based on relative volume, trend alignment (Price > SMA 20 > SMA 50), and clean earnings runway.
    2. For each of the Top 3 tickers, give a clear Stock Swing Trade plan (Entry Zone, Stop-Loss, Target, R:R).
    3. For the #1 Ranked Ticker, construct a specific **Bull Call Debit Spread** (and an alternative **Single Long Call** if IV is low) using the exact strikes and ask/bid prices provided above. Ensure 1 contract costs ${max_risk_dollars:,.2f} or less. State the exact order to place (Buy to Open / Sell to Open), Net Debit, Max Profit, Breakeven Price, and Return on Risk %.
    """

    with st.spinner("Analyzing setups and structuring Bull Call Spreads..."):
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2
            )
        )

    st.subheader("2. Agent Trade Plan & Bull Call Spread Recommendations")
    st.markdown(response.text)
