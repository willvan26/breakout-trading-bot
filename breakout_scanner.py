"""
Momentum + Breakout SCANNER (BACKTEST + DAILY SIGNALS ONLY, no real trading).
Same strategy and risk rules as breakout_bot.py, but works on many coins AND stocks.

Install once:
    python3.13 -m pip install ccxt pandas numpy yfinance

Commands (run from the folder where this file is saved):
    python3.13 breakout_scanner.py scan              test ALL assets in the lists below
    python3.13 breakout_scanner.py today             which assets have a BUY signal today
    python3.13 breakout_scanner.py backtest ETH/USD  detailed test of ONE asset
    python3.13 breakout_scanner.py signal AAPL       today's checklist for ONE asset
    add --demo to any command to use fake prices (no internet needed)

Coins (names with a slash, like BTC/USD) come from Kraken.
Stocks (names like AAPL) come from Yahoo Finance.
Edit COINS and STOCKS below to add or remove assets.

STRATEGY (daily candles, long only)
  ENTRY: close > 20-day high, close > 50-day average, 20-day momentum > 0,
         volume above its 20-day average. Buy at the NEXT day's open.
RISK
  1% of account risked per trade, stop = 2 x ATR below entry, trailing stop,
  exit below 10-day low, max 30% of account in a trade, one trade at a time
  PER ASSET, kill switch at -20% drawdown, fees + slippage charged.
  Each asset is tested separately with its own starting $1,000.
"""
import os
import sys
import zlib
import numpy as np
import pandas as pd

COINS = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "ADA/USD",
         "DOGE/USD", "LINK/USD", "AVAX/USD", "DOT/USD", "LTC/USD"]
STOCKS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN",
          "GOOGL", "META", "TSLA", "JPM"]

CFG = dict(
    exchange="kraken", crypto_days=700, stock_period="5y",
    start_equity=1000.0,
    breakout_n=20, trend_n=50, roc_n=20, vol_n=20, exit_n=10, atr_n=14,
    stop_atr=2.0, trail_atr=3.0,
    risk_per_trade=0.01, max_position=0.30, max_drawdown=0.20,
    fee=0.001, slippage=0.0005,
)


# ---------- data ----------
def is_crypto(symbol):
    return "/" in symbol


def fetch_crypto(symbol):
    import ccxt
    ex = getattr(ccxt, CFG["exchange"])()
    day = 86_400_000
    since = ex.milliseconds() - CFG["crypto_days"] * day
    rows = []
    for _ in range(30):
        batch = ex.fetch_ohlcv(symbol, "1d", since=since, limit=300)
        if not batch:
            break
        rows += batch
        new_since = batch[-1][0] + day
        if new_since <= since:
            break
        since = new_since
        if since > ex.milliseconds():
            break
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("ts").sort_values("ts")
    df["date"] = pd.to_datetime(df["ts"], unit="ms")
    df = df.set_index("date").drop(columns="ts")
    if df.index[-1].date() == pd.Timestamp.now("UTC").date():
        df = df.iloc[:-1]  # drop today's unfinished candle
    return df


def fetch_stock(symbol):
    import yfinance as yf
    df = yf.download(symbol, period=CFG["stock_period"], interval="1d",
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError("no data returned")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    now_et = pd.Timestamp.now("America/New_York")
    if df.index[-1].date() == now_et.date() and now_et.hour < 17:
        df = df.iloc[:-1]  # market still open: drop today's unfinished candle
    return df


def demo_data(seed, n=700):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0008, 0.03, n)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, n))
    vol = rng.uniform(500, 1500, n)
    idx = pd.date_range("2023-01-01", periods=n, freq="D")
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": vol}, index=idx)


def get_data(symbol, demo=False):
    if demo:
        return demo_data(seed=zlib.crc32(symbol.encode()) % 10_000)
    return fetch_crypto(symbol) if is_crypto(symbol) else fetch_stock(symbol)


# ---------- indicators ----------
def add_indicators(df):
    c = CFG
    df = df.copy()
    df["hh"] = df["high"].rolling(c["breakout_n"]).max().shift(1)
    df["ll"] = df["low"].rolling(c["exit_n"]).min().shift(1)
    df["sma"] = df["close"].rolling(c["trend_n"]).mean()
    df["roc"] = df["close"].pct_change(c["roc_n"])
    df["vol_avg"] = df["volume"].rolling(c["vol_n"]).mean()
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(c["atr_n"]).mean()
    df["entry_signal"] = ((df["close"] > df["hh"]) & (df["close"] > df["sma"]) &
                          (df["roc"] > 0) & (df["volume"] > df["vol_avg"]))
    return df


def position_size(equity, entry, atr):
    """Units to buy so that hitting the stop loses ~risk_per_trade of equity."""
    stop = entry - CFG["stop_atr"] * atr
    units = equity * CFG["risk_per_trade"] / (entry - stop)
    units = min(units, equity * CFG["max_position"] / entry)
    return units, stop


# ---------- backtest ----------
def run_backtest(raw):
    c = CFG
    df = add_indicators(raw).dropna()
    cash = c["start_equity"]
    peak = cash
    pos = None
    pending_entry = None
    pending_exit = None
    halted = False
    trades, curve = [], []
    cost = c["fee"] + c["slippage"]

    def close_pos(price, date, reason):
        nonlocal cash, pos
        proceeds = pos["units"] * price * (1 - cost)
        pnl = proceeds - pos["cost_basis"]
        cash += proceeds
        trades.append(dict(entry_date=pos["date"], exit_date=date,
                           entry=pos["entry"], exit=price, pnl=pnl,
                           ret=pnl / pos["cost_basis"], reason=reason))
        pos = None

    for date, r in df.iterrows():
        # 1) fills at today's open
        if pos and pending_exit:
            close_pos(r.open, date, pending_exit)
            pending_exit = None
        if pending_entry is not None and not pos and not halted:
            entry = r.open
            units, stop = position_size(cash, entry, pending_entry)
            cost_basis = units * entry * (1 + cost)
            if units > 0 and cost_basis <= cash:
                cash -= cost_basis
                pos = dict(units=units, entry=entry, stop=stop, date=date,
                           high_close=entry, cost_basis=cost_basis)
        pending_entry = None

        # 2) stop check during the day
        if pos:
            if r.open <= pos["stop"]:
                close_pos(r.open, date, "stop (gap)")
            elif r.low <= pos["stop"]:
                close_pos(pos["stop"], date, "stop")

        # 3) end of day: trail stop, look for exit, mark equity
        if pos:
            pos["high_close"] = max(pos["high_close"], r.close)
            pos["stop"] = max(pos["stop"], pos["high_close"] - c["trail_atr"] * r.atr)
            if r.close < r.ll:
                pending_exit = "10-day-low exit"
        equity = cash + (pos["units"] * r.close if pos else 0)
        peak = max(peak, equity)
        curve.append((date, equity))

        # 4) kill switch
        if not halted and equity < peak * (1 - c["max_drawdown"]):
            halted = True
            if pos:
                pending_exit = "KILL SWITCH"

        # 5) new signal (fills tomorrow)
        if not pos and not halted and r.entry_signal:
            pending_entry = r.atr

    if pos:
        close_pos(df["close"].iloc[-1], df.index[-1], "end of test")
    return df, pd.Series(dict(curve)), trades, halted


def summarize(df, eq, trades, halted):
    start, end = CFG["start_equity"], eq.iloc[-1]
    t = pd.DataFrame(trades)
    s = dict(bot=end / start - 1,
             hold=df["close"].iloc[-1] / df["close"].iloc[0] - 1,
             maxdd=(eq / eq.cummax() - 1).min(),
             trades=len(t), halted=halted, win=np.nan, pf=np.nan,
             avg_win=np.nan, avg_loss=np.nan, first=df.index[0], last=df.index[-1])
    if not t.empty:
        gw = t.pnl[t.pnl > 0].sum()
        gl = -t.pnl[t.pnl <= 0].sum()
        s["win"] = (t.pnl > 0).mean()
        s["pf"] = gw / gl if gl > 0 else (np.inf if gw > 0 else np.nan)
        if (t.pnl > 0).any():
            s["avg_win"] = t.ret[t.pnl > 0].mean()
        if (t.pnl <= 0).any():
            s["avg_loss"] = t.ret[t.pnl <= 0].mean()
    return s, t


def cmd_backtest(symbol, demo):
    df, eq, trades, halted = run_backtest(get_data(symbol, demo))
    s, t = summarize(df, eq, trades, halted)
    print(f"\n{symbol} | {s['first'].date()} -> {s['last'].date()}")
    print(f"Bot return:        {s['bot']:+.1%}")
    print(f"Buy & hold return: {s['hold']:+.1%}")
    print(f"Worst drawdown:    {s['maxdd']:.1%}")
    print(f"Kill switch hit:   {s['halted']}")
    if t.empty:
        print("No trades happened.")
        return
    print(f"Trades: {s['trades']} | win rate {s['win']:.0%} | profit factor {s['pf']:.2f}")
    print(f"Avg win {np.nan_to_num(s['avg_win']):+.1%} | avg loss {np.nan_to_num(s['avg_loss']):+.1%}")
    print("\nLast trades:")
    print(t[["entry_date", "exit_date", "entry", "exit", "ret", "reason"]]
          .tail(8).to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print("\nREMINDER: past results do not predict future results.")


def cmd_scan(demo):
    rows, skipped = [], []
    for sym in COINS + STOCKS:
        try:
            df, eq, trades, halted = run_backtest(get_data(sym, demo))
            s, _ = summarize(df, eq, trades, halted)
            rows.append(dict(Asset=sym, Bot=s["bot"], Hold=s["hold"], MaxDD=s["maxdd"],
                             Trades=s["trades"], Win=s["win"], PF=s["pf"],
                             Days=len(df)))
            print(f"  tested {sym}")
        except Exception as e:
            skipped.append(f"{sym} ({str(e)[:60]})")
    if not rows:
        print("Nothing could be tested. Check your internet or the asset names.")
        return
    t = pd.DataFrame(rows).sort_values("Bot", ascending=False)
    for col in ["Bot", "Hold", "MaxDD"]:
        t[col] = t[col].map(lambda x: f"{x:+.1%}")
    t["Win"] = t["Win"].map(lambda x: "-" if pd.isna(x) else f"{x:.0%}")
    t["PF"] = t["PF"].map(lambda x: "-" if pd.isna(x) else f"{x:.2f}")
    print("\n" + t.to_string(index=False))
    raw = pd.DataFrame(rows)
    n = len(raw)
    print(f"\nBot made money on {(raw.Bot > 0).sum()} of {n} assets.")
    print(f"Bot beat buy & hold on {(raw.Bot > raw.Hold).sum()} of {n} assets.")
    print(f"Average bot return: {raw.Bot.mean():+.1%} | average buy & hold: {raw.Hold.mean():+.1%}")
    if skipped:
        print("\nSkipped:", "; ".join(skipped))
    print("\nREMINDER: with many assets, a few will look great by pure luck.")
    print("Look at the AVERAGE and how many assets worked, not the single best one.")


# ---------- today's signals ----------
def check_today(symbol, demo):
    d = add_indicators(get_data(symbol, demo)).dropna()
    r = d.iloc[-1]
    checks = [r.close > r.hh, r.close > r.sma, r.roc > 0, r.volume > r.vol_avg]
    return d, r, checks


def cmd_signal(symbol, demo):
    d, r, checks = check_today(symbol, demo)
    names = ["Breakout (close > 20d high)", "Trend (close > 50d avg)",
             "Momentum (20d ROC > 0)", "Volume above average"]
    print(f"{symbol} | last closed candle {d.index[-1].date()} | close {r.close:,.2f}")
    for n, v in zip(names, checks):
        print(f"  [{'x' if v else ' '}] {n}")
    if all(checks):
        units, stop = position_size(CFG["start_equity"], r.close, r.atr)
        print(f"\nSIGNAL: BUY at tomorrow's open (paper account ${CFG['start_equity']:,.0f})")
        print(f"  size ~{units:.6f} | stop ~{stop:,.2f} | risking ~${CFG['start_equity'] * CFG['risk_per_trade']:,.2f}")
    else:
        print("\nSIGNAL: no entry. Stay in cash.")


def cmd_today(demo):
    rows, skipped = [], []
    for sym in COINS + STOCKS:
        try:
            d, r, checks = check_today(sym, demo)
            units, stop = position_size(CFG["start_equity"], r.close, r.atr)
            rows.append(dict(Asset=sym, Close=f"{r.close:,.2f}", Checks=f"{sum(checks)}/4",
                             Signal="BUY" if all(checks) else "-",
                             Stop=f"{stop:,.2f}" if all(checks) else "-"))
        except Exception as e:
            skipped.append(f"{sym} ({str(e)[:60]})")
    if rows:
        t = pd.DataFrame(rows).sort_values(["Signal", "Checks"], ascending=False)
        print("\n" + t.to_string(index=False))
        buys = [r["Asset"] for r in rows if r["Signal"] == "BUY"]
        print("\nBUY signals today:", ", ".join(buys) if buys else "none. Stay in cash.")
        print("(Paper trade only. Log the result tomorrow.)")
        log = pd.DataFrame(rows)
        log.insert(0, "run_time", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))
        log.to_csv("signal_log.csv", mode="a", index=False,
                   header=not os.path.exists("signal_log.csv"))
        print("Saved to signal_log.csv (open it in Excel or Numbers).")
    if skipped:
        print("\nSkipped:", "; ".join(skipped))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    demo = "--demo" in sys.argv
    cmd = args[0] if args else "scan"
    sym = args[1] if len(args) > 1 else "BTC/USD"
    if cmd == "scan":
        cmd_scan(demo)
    elif cmd == "today":
        cmd_today(demo)
    elif cmd == "signal":
        cmd_signal(sym, demo)
    elif cmd == "backtest":
        cmd_backtest(sym, demo)
    else:
        print("Commands: scan | today | backtest SYMBOL | signal SYMBOL  (add --demo for fake data)")
