import io
import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import yfinance as yf

UA = {"User-Agent": "Mozilla/5.0"}
INDEX_URLS = {
    "Nifty 50": "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "Nifty 100": "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv",
    "Nifty 500": "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "Nifty Total Market": "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv",
}
EMA_PERIODS = {"D": [20, 50, 200], "W": [10, 20, 50], "M": [10, 20]}
MIN_CANDLES = 25
MCAP_TOP_N = 1500


def fetch_csv(url):
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def get_index_members():
    out = {}
    for name, url in INDEX_URLS.items():
        try:
            d = fetch_csv(url)
            out[name] = set(d["Symbol"].astype(str).str.strip())
            print(name, len(out[name]))
        except Exception as e:
            print("Index list fail:", name, e)
            out[name] = set()
    return out


def get_all_nse(members):
    """Returns dict {symbol: series}. Saari series (EQ, BE, SM, ST...) shamil hain."""
    series_map = {}
    try:
        d = fetch_csv("https://archives.nseindia.com/content/equities/EQUITY_L.csv")
        d.columns = [c.strip() for c in d.columns]
        d["SYMBOL"] = d["SYMBOL"].astype(str).str.strip()
        d["SERIES"] = d["SERIES"].astype(str).str.strip()
        for sym, ser in zip(d["SYMBOL"], d["SERIES"]):
            series_map[sym] = ser
        print("NSE list rows:", len(series_map))
        print("Series counts:", d["SERIES"].value_counts().to_dict())
    except Exception as e:
        print("NSE list fail, fallback to index lists:", e)
    for mem in members.values():
        for sym in mem:
            series_map.setdefault(sym, "EQ")
    return series_map


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return float((100 - 100 / (1 + up / dn)).iloc[-1])


def resample_close(s, tf):
    if tf == "W":
        return s.resample("W-FRI").last().dropna()
    try:
        return s.resample("ME").last().dropna()
    except ValueError:
        return s.resample("M").last().dropna()


HV_MIN_MULT = 2.0      # HV bar: volume >= 2x pichle 20 din ka average (app me aur sakht kar sakte ho)
HV_LOOKBACK = 40       # HV bar pichle 40 candles ke andar
HV_STRONG_BODY = 60    # strong body = candle ki body, high-low range ka kam se kam 60%
HV_KEYS = ["HVB_Status", "HVB_Entry", "HVB_SL", "HVB_Risk", "HVB_BaseDays", "HVB_Depth", "HVB_Dist",
           "HVB_DaysSinceHV", "HVB_HVMult", "HVB_Body",
           "PB_MA", "PB_Touch", "PB_Pullback", "PB_Bull", "PB_Entry", "PB_SL", "PB_Risk",
           "PB_DaysSinceHV", "PB_HVMult", "PB_Body", "HVB_HVDate", "PB_HVDate", "HVB_Peak", "PB_Peak"]


def hv_setups(d):
    """High-volume bar ke baad 2 setups: (A) chhota base + breakout, (B) 20/50 DMA support pullback."""
    out = {k: np.nan for k in HV_KEYS}
    out["HVB_Status"] = ""
    out["PB_MA"] = ""
    n = len(d)
    if n < 60:
        return out
    O, H, L, C, V = (d[k].values.astype(float) for k in ["Open", "High", "Low", "Close", "Volume"])
    t = n - 1
    sma = {20: pd.Series(C).rolling(20).mean().values, 50: pd.Series(C).rolling(50).mean().values}

    avg_prev = pd.Series(V).rolling(20).mean().shift(1).values
    spike = np.nan_to_num(V >= HV_MIN_MULT * avg_prev, nan=False).astype(bool)   # koi bhi volume spike (up ya down)

    hv = []  # (index, volume multiple, body %, peak?)  peak = pichle 40 din ka sabse bada volume bar
    vmax = V[max(0, t - HV_LOOKBACK):t].max()
    for i in range(t - 2, max(21, t - HV_LOOKBACK) - 1, -1):
        avg = V[i - 20:i].mean()
        if avg > 0 and V[i] / avg >= HV_MIN_MULT and C[i] > O[i] and C[i] > C[i - 1]:
            # Agar aas-paas (5 din pehle se 3 din baad tak) isse bada volume spike hai, to asli HV bar wahi hai,
            # ye sirf uska follow-through hai -> ise HV na maano
            lo_j, hi_j = max(i - 5, 21), min(i + 3, t)
            if any(spike[j] and V[j] > V[i] for j in range(lo_j, hi_j + 1) if j != i):
                continue
            rng_ = H[i] - L[i]
            body = (C[i] - O[i]) / rng_ * 100 if rng_ > 0 else 100.0     # body = range ka kitna %
            hv.append((i, V[i] / avg, body, int(V[i] >= vmax * 0.999)))
    if not hv:
        return out
    hv.sort(key=lambda x: (not x[3], x[2] < HV_STRONG_BODY, -x[0]))       # peak volume bar pehle, phir strong body, phir naya

    # ---- (A) HV Base Breakout: base = HV ke agle din se
    found = False
    for i, mult, body, pk in hv:                      # 1) aaj breakout (aaj ko chhod ke base)
        if i > t - 4:
            continue
        ln = t - 1 - i
        if ln > 30:
            continue
        bh, bl = H[i + 1:t].max(), L[i + 1:t].min()
        depth = (bh / bl - 1) * 100
        if bl < L[i] or depth > 25:
            continue
        if C[t] > bh:
            out.update({"HVB_Status": "Breakout", "HVB_Entry": bh, "HVB_SL": bl,
                        "HVB_Risk": (bh - bl) / bh * 100, "HVB_BaseDays": ln, "HVB_Depth": depth,
                        "HVB_Dist": (bh / C[t] - 1) * 100, "HVB_DaysSinceHV": t - i, "HVB_HVMult": mult,
                        "HVB_Body": body, "HVB_Peak": pk, "HVB_HVDate": d.index[i].strftime("%d-%b-%y")})
            found = True
            break
    if not found:                           # 2) breakout ke kareeb (aaj bhi base ke andar)
        for i, mult, body, pk in hv:
            if i > t - 3:
                continue
            ln = t - i
            if ln > 30:
                continue
            bh, bl = H[i + 1:t + 1].max(), L[i + 1:t + 1].min()
            depth = (bh / bl - 1) * 100
            dist = (bh / C[t] - 1) * 100
            if bl < L[i] or depth > 25 or dist > 8:
                continue
            out.update({"HVB_Status": "Near", "HVB_Entry": bh, "HVB_SL": bl,
                        "HVB_Risk": (bh - bl) / bh * 100, "HVB_BaseDays": ln, "HVB_Depth": depth,
                        "HVB_Dist": dist, "HVB_DaysSinceHV": t - i, "HVB_HVMult": mult,
                        "HVB_Body": body, "HVB_Peak": pk, "HVB_HVDate": d.index[i].strftime("%d-%b-%y")})
            break

    # ---- (B) HV ke baad 20/50 DMA support par pullback, aaj support ke upar close
    for i, mult, body, pk in hv:
        if i > t - 3:
            continue
        swing = L[i + 1:t + 1].min()
        hi_since = H[i:t].max()
        hit = None
        for p in (20, 50):
            m = sma[p][t]
            if not np.isfinite(m) or not np.isfinite(sma[p][t - 5]) or m <= sma[p][t - 5]:
                continue
            if not np.isfinite(sma[p][i]) or C[i] <= sma[p][i]:
                continue
            touch = (L[t] / m - 1) * 100
            if C[t] > m and -5 <= touch <= 3:
                hit = (p, touch)
                break
        if hit is None:
            continue
        risk = (C[t] - swing) / C[t] * 100
        if risk <= 0.2:
            continue
        out.update({"PB_MA": f"{hit[0]}DMA", "PB_Touch": hit[1],
                    "PB_Pullback": (hi_since / L[t] - 1) * 100, "PB_Bull": int(C[t] > O[t]),
                    "PB_Entry": C[t], "PB_SL": swing, "PB_Risk": risk,
                    "PB_DaysSinceHV": t - i, "PB_HVMult": mult, "PB_Body": body, "PB_Peak": pk,
                    "PB_HVDate": d.index[i].strftime("%d-%b-%y")})
        break
    return out


MRS_KEYS = ["MRS", "MRS_Chg4", "MRS_WeeksPos", "MRS_NewHigh"]


def get_benchmark_weekly(data, members):
    """Weinstein RS line ke liye benchmark (Nifty 500) ka weekly close.
    Pehle Yahoo ka ^CRSLDX; na mile to Nifty 500 stocks ka equal-weight proxy."""
    try:
        b = yf.download("^CRSLDX", period="5y", progress=False, auto_adjust=False, threads=False)
        if isinstance(b.columns, pd.MultiIndex):
            b.columns = b.columns.get_level_values(0)
        c = b["Close"].dropna()
        c.index = pd.to_datetime(c.index).tz_localize(None)
        if len(c) > 400:
            return resample_close(c, "W"), "Yahoo ^CRSLDX (Nifty 500)"
    except Exception as e:
        print("Benchmark ^CRSLDX fail:", e)
    mem = members.get("Nifty 500") or set()
    closes = {t[:-3]: d["Close"] for t, d in data.items() if t[:-3] in mem}
    if len(closes) < 20:
        closes = {t[:-3]: d["Close"] for t, d in list(data.items())[:500]}
    if len(closes) < 20:
        return None, "none"
    ret = pd.DataFrame(closes).pct_change().clip(-0.5, 0.5)
    idx = (1 + ret.mean(axis=1, skipna=True).fillna(0)).cumprod()
    return resample_close(idx, "W"), f"equal-weight proxy ({len(closes)} stocks)"


def mrs_fields(sw, bw):
    """Mansfield RS (Weinstein): (stock/benchmark) ratio apne 52 hafte ke average se kitna % upar/neeche.
    0 = zero line. WeeksPos = lagatar kitne hafte zero ke upar (0 = abhi neeche)."""
    out = {k: np.nan for k in MRS_KEYS}
    if bw is None or len(sw) < 60:
        return out
    b = bw.reindex(sw.index.union(bw.index)).ffill().reindex(sw.index)
    ratio = (sw / b).replace([np.inf, -np.inf], np.nan).dropna()
    if len(ratio) < 60:
        return out
    mrs = ((ratio / ratio.rolling(52).mean() - 1) * 100).dropna()
    if len(mrs) < 6:
        return out
    k = 0
    for v in (mrs > 0).values[::-1]:
        if not v:
            break
        k += 1
    out["MRS"] = float(mrs.iloc[-1])
    out["MRS_Chg4"] = float(mrs.iloc[-1] - mrs.iloc[-5])
    out["MRS_WeeksPos"] = float(k)
    out["MRS_NewHigh"] = float(ratio.iloc[-1] >= ratio.iloc[-52:].max() * 0.999)
    return out


def stage_fields(c):
    """Stage analysis ke liye 200 DMA / 50 DMA ka slope aur price se doori (daily close)."""
    out = {"SMA200_Dist": np.nan, "SMA200_S20": np.nan, "SMA200_Ctx": np.nan,
           "SMA50_Dist": np.nan, "SMA50_S10": np.nan}
    if len(c) < 285:
        return out
    s200 = c.rolling(200).mean().values
    s50 = c.rolling(50).mean().values
    last = float(c.iloc[-1])
    out["SMA200_Dist"] = (last / s200[-1] - 1) * 100          # price 200DMA se kitna upar/neeche
    out["SMA200_S20"] = (s200[-1] / s200[-21] - 1) * 100       # 200DMA ka pichle 20 din ka badlav
    out["SMA200_Ctx"] = (s200[-21] / s200[-81] - 1) * 100      # usse pehle ke 60 din ka badlav (context)
    out["SMA50_Dist"] = (last / s50[-1] - 1) * 100
    out["SMA50_S10"] = (s50[-1] / s50[-11] - 1) * 100
    return out


def squeeze_fields(c):
    """20 aur 50 DMA ke beech ka gap % (squeeze). Plus: signed = 20DMA upar to +, neeche to -."""
    out = {"MA_Gap": np.nan, "MA_Gap10": np.nan}
    if len(c) < 65:
        return out
    s20 = c.rolling(20).mean().values
    s50 = c.rolling(50).mean().values
    out["MA_Gap"] = (s20[-1] / s50[-1] - 1) * 100        # aaj ka gap (50DMA ke % me)
    out["MA_Gap10"] = (s20[-11] / s50[-11] - 1) * 100    # 10 din pehle ka gap
    return out


def fetch(tks):
    out = {}
    try:
        df = yf.download(tks, period="5y", group_by="ticker",
                         progress=False, threads=True, auto_adjust=False)
    except Exception as e:
        print("Batch fail", e)
        return out
    if df is None or df.empty:
        return out
    if isinstance(df.columns, pd.MultiIndex):
        avail = set(df.columns.get_level_values(0))
        for t in tks:
            if t in avail:
                sub = df[t].dropna(subset=["Close"])
                if len(sub) > 0:
                    out[t] = sub
    elif len(tks) == 1:
        sub = df.dropna(subset=["Close"])
        if len(sub) > 0:
            out[tks[0]] = sub
    return out


def main():
    members = get_index_members()
    series_map = get_all_nse(members)
    symbols = sorted(series_map.keys())
    tickers = [s + ".NS" for s in symbols]
    print("Total symbols to scan:", len(symbols))

    data = {}
    for i in range(0, len(tickers), 200):
        print("Downloading batch", i // 200 + 1, "of", len(tickers) // 200 + 1)
        data.update(fetch(tickers[i:i + 200]))

    missing = [t for t in tickers if t not in data]
    print("Missing after first pass:", len(missing), "- retrying")
    for i in range(0, len(missing), 50):
        data.update(fetch(missing[i:i + 50]))
    missing = [t for t in tickers if t not in data]
    print("No data from Yahoo:", len(missing))
    print("Sample:", missing[:40])

    bw, bsrc = get_benchmark_weekly(data, members)
    print("RS line benchmark:", bsrc)

    rows = []
    short_hist = 0
    for sym in symbols:
        t = sym + ".NS"
        d = data.get(t)
        if d is None:
            continue
        try:
            if len(d) < MIN_CANDLES:
                short_hist += 1
                continue
            c, v = d["Close"], d["Volume"]
            price = float(c.iloc[-1])
            avg20 = v.iloc[-21:-1].mean()
            high20 = float(d["High"].iloc[-20:].max())
            prev_high20 = float(d["High"].iloc[-21:-1].max())
            low20 = float(d["Low"].iloc[-20:].min())
            lowser = d["Low"]
            nl_pos = np.flatnonzero((lowser < lowser.rolling(20).min().shift(1)).values)
            days_since_low = float(len(lowser) - 1 - nl_pos[-1]) if len(nl_pos) else np.nan

            def ret3m(k):
                n = 63
                if len(c) > n + k:
                    return float(c.iloc[-1 - k] / c.iloc[-1 - k - n] - 1) * 100
                return np.nan

            row = {
                "Stock": sym,
                "Series": series_map[sym],
                "Price": round(price, 2),
                "Ret3M": ret3m(0),
                "Ret3M_1W": ret3m(5),
                "Ret3M_2W": ret3m(10),
                "Ret3M_1M": ret3m(21),
                "High20D": round(high20, 2),
                "DistBO": round((high20 / price - 1) * 100, 2),
                "BreakLevel": round(prev_high20, 2),
                "Low20D": round(low20, 2),
                "DaysSinceLow": days_since_low,
                "SwingRisk": round((high20 - low20) / high20 * 100, 2),
                "Brk": int(price > prev_high20),
                "VolRatio": float(v.iloc[-1] / avg20) if avg20 > 0 else np.nan,
                "Turnover(Cr)": float(price * v.tail(20).mean() / 1e7),
            }
            row.update({k: (round(v, 2) if isinstance(v, float) and np.isfinite(v) else v)
                        for k, v in hv_setups(d).items()})
            series = {"D": c, "W": resample_close(c, "W"), "M": resample_close(c, "M")}
            row.update({k: (round(v, 2) if np.isfinite(v) else v) for k, v in mrs_fields(series["W"], bw).items()})
            row.update({k: (round(v, 2) if np.isfinite(v) else v) for k, v in stage_fields(c).items()})
            row.update({k: (round(v, 2) if np.isfinite(v) else v) for k, v in squeeze_fields(c).items()})
            tail = c.iloc[-60:]
            row["Spark"] = " ".join(f"{x:.1f}" for x in (tail / tail.iloc[0] * 100).values)   # sparkline: 60 din, start = 100
            for tf, s in series.items():
                row[f"RSI_{tf}"] = round(rsi(s), 1) if len(s) > 15 else np.nan
                for p in EMA_PERIODS[tf]:
                    if len(s) > p:
                        ema = s.ewm(span=p, adjust=False).mean().iloc[-1]
                        row[f"EMA{p}_{tf}"] = round((s.iloc[-1] / ema - 1) * 100, 2)
                    else:
                        row[f"EMA{p}_{tf}"] = np.nan
            rows.append(row)
        except Exception as e:
            print("Skip", sym, e)
            continue

    df = pd.DataFrame(rows)
    df["MRS_Bench"] = bsrc
    print("Stocks processed:", len(df), "| too little history (<", MIN_CANDLES, "candles):", short_hist)

    lags = {"": "Ret3M", "_1W": "Ret3M_1W", "_2W": "Ret3M_2W", "_1M": "Ret3M_1M"}
    universes = dict(members)
    universes["All NSE"] = set(df["Stock"])
    for name, mem in universes.items():
        mask = df["Stock"].isin(mem)
        for suffix, ret_col in lags.items():
            col = f"RS_{name}{suffix}"
            df[col] = np.nan
            if mask.sum() > 0:
                df.loc[mask, col] = (df.loc[mask, ret_col].rank(pct=True) * 98 + 1).round(0)

    top = df.nlargest(MCAP_TOP_N, "Turnover(Cr)")["Stock"].tolist()

    def mcap(sym):
        try:
            return sym, yf.Ticker(sym + ".NS").fast_info["marketCap"] / 1e7
        except Exception:
            return sym, np.nan

    with ThreadPoolExecutor(8) as ex:
        caps = dict(ex.map(mcap, top))
    df["MCap(Cr)"] = df["Stock"].map(caps)

    df.to_csv("data.csv", index=False)
    ist = datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)
    with open("updated.txt", "w") as fh:
        fh.write(ist.strftime("%d-%b-%Y %H:%M IST"))
    print("Done")


if __name__ == "__main__":
    main()
