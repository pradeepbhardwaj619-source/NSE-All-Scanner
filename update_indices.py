import io
import os
import re
import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import yfinance as yf

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/csv,application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}
NSE_URLS = [
    "https://nsearchives.nseindia.com/content/indices/ind_close_all_{d}.csv",
    "https://archives.nseindia.com/content/indices/ind_close_all_{d}.csv",
]

# Tier-2 fallback: major NSE indices on Yahoo Finance (15mo covers 1Y + 52W H/L + 200DMA)
YF_INDICES = [
    ("Nifty 50", "Broad", "^NSEI"),
    ("Nifty Next 50", "Broad", "^NSMIDCP"),
    ("Nifty 100", "Broad", "^CNX100"),
    ("Nifty 200", "Broad", "^CNX200"),
    ("Nifty 500", "Broad", "^CRSLDX"),
    ("Nifty Midcap 50", "Broad", "^NSEMDCP50"),
    ("Nifty Midcap 100", "Broad", "^CNXMIDCAP"),
    ("Nifty Smallcap 100", "Broad", "^CNXSC"),
    ("Nifty Bank", "Sector", "^NSEBANK"),
    ("Nifty PSU Bank", "Sector", "^CNXPSUBANK"),
    ("Nifty Financial Services", "Sector", "^CNXFIN"),
    ("Nifty IT", "Sector", "^CNXIT"),
    ("Nifty Pharma", "Sector", "^CNXPHARMA"),
    ("Nifty Auto", "Sector", "^CNXAUTO"),
    ("Nifty Metal", "Sector", "^CNXMETAL"),
    ("Nifty FMCG", "Sector", "^CNXFMCG"),
    ("Nifty Realty", "Sector", "^CNXREALTY"),
    ("Nifty Media", "Sector", "^CNXMEDIA"),
    ("Nifty Energy", "Sector", "^CNXENERGY"),
    ("Nifty Infrastructure", "Thematic", "^CNXINFRA"),
    ("Nifty PSE", "Thematic", "^CNXPSE"),
    ("Nifty Commodities", "Thematic", "^CNXCMDT"),
    ("Nifty Consumption", "Thematic", "^CNXCONSUM"),
    ("Nifty Services Sector", "Thematic", "^CNXSERVICE"),
    ("Nifty MNC", "Thematic", "^CNXMNC"),
    ("Nifty CPSE", "Thematic", "^CNXCPSE"),
    ("Nifty Healthcare", "Sector", "NIFTY_HEALTHCARE.NS"),
    ("Nifty Oil and Gas", "Sector", "NIFTY_OIL_AND_GAS.NS"),
    ("Nifty Private Bank", "Sector", "NIFTY_PVT_BANK.NS"),
    ("Nifty Consumer Durables", "Sector", "NIFTY_CONSR_DURBL.NS"),
    ("Nifty India VIX", "Volatility", "^INDIAVIX"),
]

# Strictly up to 1Y (no 3Y/5Y)
PERIODS = [
    ("1W", pd.DateOffset(weeks=1)),
    ("1M", pd.DateOffset(months=1)),
    ("3M", pd.DateOffset(months=3)),
    ("6M", pd.DateOffset(months=6)),
    ("1Y", pd.DateOffset(years=1)),
]

HIST_FILE = "index_history.csv"
OUT_FILE = "indices.csv"
SECTOR_MAP_FILE = "sector_map.csv"
BACKFILL_CAL_DAYS = int(os.environ.get("IDX_BACKFILL_DAYS", "410"))
KEEP_HIST_DAYS = 450
MAX_WORKERS = 6

DEBT_KW = (
    "g-sec", "t-bill", "bharat bond", "sdl ", "composite debt",
    "liquid index", "10 yr", "5 yr", "15 yr", "4-8 yr", "8-13 yr",
    "11-15 yr", "gilt", "bond ", "arbitrage", "1d rate",
    "money market", "duration", "corporate bond",
)
STRAT_RE = re.compile(
    r"\b(alpha|momentum|value|quality|low vol\w*|volatility|dividend|"
    r"equal weight|ew|high beta|beta|top 10|top 15|top 20|"
    r"growth sectors|50:50|tr|gs)\b"
)
BROAD_RE = re.compile(
    r"\b(midcap|smallcap|microcap|largemidcap|midsmallcap|multicap|total market)\b"
)
SECTOR_RE = re.compile(
    r"\b(bank|financial|nifty it|pharma|auto\w*|metal|fmcg|realty|"
    r"media|energy|healthcare|oil and gas|consumer durables|"
    r"chemical\w*|cement|telecom|it & telecom)\b"
)


def _norm_name(name):
    s = str(name).strip().lower().replace("&", "and").replace("-", " ")
    s = s.replace("railwayspsu", "railways psu")
    s = re.sub(r"\s+index$", "", s)
    s = " ".join(s.split())
    return "nifty india vix" if s == "india vix" else s


def classify_index(name):
    n = _norm_name(name)
    if "vix" in n:
        return "Volatility"
    if STRAT_RE.search(n):
        return "Strategy"
    if n in {"nifty 50", "nifty next 50", "nifty 100", "nifty 200", "nifty 500"} or BROAD_RE.search(n):
        return "Broad"
    if SECTOR_RE.search(n):
        return "Sector"
    return "Thematic"


def get_completed_close_cutoff(now_ist):
    if now_ist.weekday() < 5 and (now_ist.hour * 60 + now_ist.minute) < (15 * 60 + 45):
        return now_ist.date() - datetime.timedelta(days=1)
    return now_ist.date()


def pct_at_offset(s, offset):
    if len(s) < 2:
        return np.nan
    last_dt, last_val = s.index[-1], float(s.iloc[-1])
    target_dt = last_dt - offset
    if s.index[0] > target_dt + pd.Timedelta(days=15):
        return np.nan
    past = s[s.index <= target_dt]
    if past.empty or float(past.iloc[-1]) <= 0:
        return np.nan
    return round((last_val / float(past.iloc[-1]) - 1.0) * 100.0, 2)


def calc_metrics(close_ser, name, category, source):
    s = close_ser.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s > 0]
    if s.empty:
        return None
    last_dt, last_c = s.index[-1], float(s.iloc[-1])
    row = {
        "Index": name,
        "Category": category,
        "Source": source,
        "Date": last_dt.strftime("%d-%b-%y"),
        "Close": round(last_c, 2),
        "1D": round((last_c / float(s.iloc[-2]) - 1.0) * 100.0, 2) if len(s) >= 2 else np.nan,
    }
    for lbl, off in PERIODS:
        row[lbl] = pct_at_offset(s, off)

    w52 = s[s.index >= last_dt - pd.Timedelta(days=365)]
    if len(w52) >= 20:
        hi52, lo52 = float(w52.max()), float(w52.min())
        row.update({
            "52W_High": round(hi52, 2),
            "52W_Low": round(lo52, 2),
            "From_52W_H": round((last_c / hi52 - 1.0) * 100.0, 2),
            "From_52W_L": round((last_c / lo52 - 1.0) * 100.0, 2),
        })
    else:
        row.update({"52W_High": np.nan, "52W_Low": np.nan, "From_52W_H": np.nan, "From_52W_L": np.nan})

    for p in (20, 50, 200):
        ma = float(s.rolling(p).mean().iloc[-1]) if len(s) >= p else np.nan
        row[f"DMA{p}_Pct"] = round((last_c / ma - 1.0) * 100.0, 2) if (np.isfinite(ma) and ma > 0) else np.nan

    wk = s.resample("W-FRI").last().dropna().iloc[-26:]
    row["Spark"] = (
        " ".join(f"{x:.1f}" for x in (wk / float(wk.iloc[0]) * 100.0).values)
        if (len(wk) >= 2 and float(wk.iloc[0]) > 0)
        else ""
    )
    return row


def parse_nse_index_csv(text, fallback_dt):
    d = pd.read_csv(io.StringIO(text))
    d.columns = [c.strip() for c in d.columns]
    cols_l = {c.lower(): c for c in d.columns}
    nm_col, cl_col = cols_l.get("index name"), cols_l.get("closing index value")
    if not nm_col or not cl_col:
        return None
    pct_col = cols_l.get("change(%)") or cols_l.get("change (%)") or cols_l.get("% change")
    out = pd.DataFrame({
        "Date": fallback_dt.strftime("%Y-%m-%d"),
        "Index": d[nm_col].astype(str).str.strip(),
        "Close": pd.to_numeric(d[cl_col], errors="coerce"),
        "NSE_1D": pd.to_numeric(d[pct_col], errors="coerce") if pct_col else np.nan,
    }).dropna(subset=["Close"])
    out = out[out["Close"] > 0]
    out = out[~out["Index"].str.lower().apply(lambda x: any(k in x for k in DEBT_KW))]
    return out if len(out) >= 10 else None


def fetch_one_nse_day(dt, timeout=10):
    d_str = dt.strftime("%d%m%Y")
    sess = requests.Session()
    sess.headers.update(UA)
    hard_blocked = False
    for pat in NSE_URLS:
        try:
            r = sess.get(pat.format(d=d_str), timeout=timeout)
            if r.status_code == 200 and len(r.text) > 200:
                parsed = parse_nse_index_csv(r.text, dt)
                if parsed is not None:
                    return dt, parsed, False
            elif r.status_code == 403:
                hard_blocked = True
        except Exception:
            hard_blocked = True
    return dt, None, hard_blocked


def load_history():
    if os.path.exists(HIST_FILE):
        try:
            h = pd.read_csv(HIST_FILE)
            h["Date"] = pd.to_datetime(h["Date"]).dt.strftime("%Y-%m-%d")
            h["Close"] = pd.to_numeric(h["Close"], errors="coerce")
            return h.dropna(subset=["Date", "Index", "Close"]).query("Close > 0")[["Date", "Index", "Close"]]
        except Exception as e:
            print("History read warning:", e)
    return pd.DataFrame(columns=["Date", "Index", "Close"])
def sync_nse_archive(now_ist, hist):
    end_dt = get_completed_close_cutoff(now_ist)
    probe_days, cur = [], end_dt
    while len(probe_days) < 7:
        if cur.weekday() < 5:
            probe_days.append(cur)
        cur -= datetime.timedelta(days=1)

    nse_reachable, frames, eod_1d_map, block_hits = False, [], {}, 0
    for dt in probe_days:
        _, df_day, blocked = fetch_one_nse_day(dt, timeout=8)
        if df_day is not None:
            nse_reachable = True
            frames.append(df_day[["Date", "Index", "Close"]])
            if not eod_1d_map:
                eod_1d_map = dict(zip(df_day["Index"].map(_norm_name), df_day["NSE_1D"]))
            print(f"NSE EOD OK: {dt} ({len(df_day)} indices)")
            if hist["Date"].nunique() >= 200 and len(frames) >= 2:
                break
        elif blocked:
            block_hits += 1
            if not nse_reachable and block_hits >= 2:
                break

    if not nse_reachable:
        print("NSE EOD archive unreachable (cloud IP block / timeout). Using Tier-2/3 fallback.")
        return hist, eod_1d_map

    existing_dates = set(hist["Date"].unique())
    for fr in frames:
        existing_dates.update(fr["Date"].unique())

    if len(existing_dates) < 200:
        start_dt = end_dt - datetime.timedelta(days=BACKFILL_CAL_DAYS)
        all_wd = [
            start_dt + datetime.timedelta(days=i)
            for i in range((end_dt - start_dt).days + 1)
            if (start_dt + datetime.timedelta(days=i)).weekday() < 5
            and (start_dt + datetime.timedelta(days=i)).strftime("%Y-%m-%d") not in existing_dates
        ]
        print(f"Backfilling {len(all_wd)} NSE weekdays ({start_dt} -> {end_dt})...")
        got = 0
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for fut in as_completed([ex.submit(fetch_one_nse_day, dt, 12) for dt in all_wd]):
                _, df_d, _ = fut.result()
                if df_d is not None:
                    frames.append(df_d[["Date", "Index", "Close"]])
                    got += 1
        print(f"NSE backfill fetched {got} trading days.")
    else:
        max_saved = pd.to_datetime(hist["Date"]).max().date()
        d_iter = max_saved + datetime.timedelta(days=1)
        while d_iter <= end_dt:
            if d_iter.weekday() < 5 and d_iter.strftime("%Y-%m-%d") not in existing_dates:
                _, df_d, _ = fetch_one_nse_day(d_iter, timeout=8)
                if df_d is not None:
                    frames.append(df_d[["Date", "Index", "Close"]])
            d_iter += datetime.timedelta(days=1)

    if frames:
        hist = pd.concat([hist] + frames, ignore_index=True).drop_duplicates(["Date", "Index"], keep="last")
        cutoff_keep = (end_dt - datetime.timedelta(days=KEEP_HIST_DAYS)).strftime("%Y-%m-%d")
        hist = hist[hist["Date"] >= cutoff_keep].sort_values(["Index", "Date"])
        hist["Close"] = hist["Close"].round(2)
        hist.to_csv(HIST_FILE, index=False)
    print(f"NSE history: {hist['Date'].nunique()} dates, {hist['Index'].nunique()} indices")
    return hist, eod_1d_map


def fetch_yf_indices(cutoff_date):
    tickers = [t for _, _, t in YF_INDICES]
    series_map, ok, fail = {}, [], []
    try:
        df = yf.download(tickers, period="15mo", group_by="ticker",
                         progress=False, threads=True, auto_adjust=False)
    except Exception as e:
        print("YF index batch error:", e)
        return series_map, ok, tickers
    if df is None or df.empty:
        return series_map, ok, tickers
    is_multi = isinstance(df.columns, pd.MultiIndex)
    avail = set(df.columns.get_level_values(0)) if is_multi else set()
    for name, cat, tk in YF_INDICES:
        try:
            sub = df[tk] if (is_multi and tk in avail) else (df if (not is_multi and len(tickers) == 1) else None)
            if sub is None or sub.empty or "Close" not in sub.columns:
                fail.append(tk)
                continue
            c = sub["Close"].dropna()
            c = c.iloc[:, 0].dropna() if isinstance(c, pd.DataFrame) else c
            idx = pd.to_datetime(c.index)
            c.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
            c = c[c.index.date <= cutoff_date]
            if len(c) < 2:
                fail.append(tk)
                continue
            series_map[name] = (cat, c)
            ok.append(tk)
        except Exception:
            fail.append(tk)
    return series_map, ok, fail


def build_ew_proxies(covered_1y, cutoff_date):
    if not os.path.exists(SECTOR_MAP_FILE):
        return []
    try:
        smap = pd.read_csv(SECTOR_MAP_FILE)
        smap["Symbol"] = smap["Symbol"].astype(str).str.strip()
        smap["Index"] = smap["Index"].astype(str).str.strip()
    except Exception as e:
        print("sector_map read fail:", e)
        return []

    missing = {}
    for idx_nm, g in smap.groupby("Index"):
        if _norm_name(idx_nm) not in covered_1y:
            syms = sorted(set(g["Symbol"].dropna().tolist()))
            if 3 <= len(syms) <= 250:
                missing[idx_nm] = syms
    if not missing:
        return []

    ordered = sorted(missing.items(), key=lambda kv: len(kv[1]))
    chosen, sym_pool = {}, set()
    for idx_nm, syms in ordered:
        if len(sym_pool | set(syms)) <= 1200:
            chosen[idx_nm] = syms
            sym_pool.update(syms)

    all_syms = sorted(sym_pool)
    tickers = [s + ".NS" for s in all_syms]
    print(f"Building EW Proxy for {len(chosen)}/{len(missing)} missing sector_map indices ({len(tickers)} stocks)...")
    close_dict = {}
    for i in range(0, len(tickers), 150):
        batch = tickers[i:i + 150]
        try:
            df = yf.download(batch, period="15mo", group_by="ticker",
                             progress=False, threads=True, auto_adjust=False)
        except Exception as e:
            print("EW proxy batch fail:", e)
            continue
        if df is None or df.empty:
            continue
        is_multi = isinstance(df.columns, pd.MultiIndex)
        avail = set(df.columns.get_level_values(0)) if is_multi else set()
        for tk in batch:
            try:
                sub = df[tk] if (is_multi and tk in avail) else (df if (not is_multi and len(batch) == 1) else None)
                if sub is None or sub.empty or "Close" not in sub.columns:
                    continue
                c = sub["Close"].dropna()
                c = c.iloc[:, 0].dropna() if isinstance(c, pd.DataFrame) else c
                idx = pd.to_datetime(c.index)
                c.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
                c = c[c.index.date <= cutoff_date]
                if len(c) >= 20:
                    close_dict[tk[:-3]] = c
            except Exception:
                continue

    proxy_rows = []
    for idx_nm, syms in chosen.items():
        cols = {s: close_dict[s] for s in syms if s in close_dict}
        if len(cols) < 3:
            continue
        ew_ret = pd.DataFrame(cols).sort_index().pct_change().clip(-0.35, 0.35).mean(axis=1, skipna=True).fillna(0.0)
        r = calc_metrics((1.0 + ew_ret).cumprod() * 100.0, idx_nm, classify_index(idx_nm), "EW Proxy (Constituents)")
        if r is not None:
            proxy_rows.append(r)
    print(f"EW Proxy built: {len(proxy_rows)} indices.")
    return proxy_rows


def main():
    now_ist = datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)
    cutoff_date = get_completed_close_cutoff(now_ist)
    print(f"IST: {now_ist:%d-%b-%Y %H:%M} | Closing cutoff: {cutoff_date:%d-%b-%Y}")

    hist = load_history()
    hist, eod_1d_map = sync_nse_archive(now_ist, hist)

    yf_map, ok, fail = fetch_yf_indices(cutoff_date)
    print(f"YF official loaded: {len(ok)} | skipped: {len(fail)}")
    if fail:
        print("YF skipped:", fail)

    yf_by_norm = {_norm_name(nm): (nm, cat, s) for nm, (cat, s) in yf_map.items()}
    rows, covered_1y, seen_all = [], set(), set()

    fill_cols = ["1W", "1M", "3M", "6M", "1Y", "52W_High", "52W_Low",
                 "From_52W_H", "From_52W_L", "DMA20_Pct", "DMA50_Pct", "DMA200_Pct", "Spark"]

    if not hist.empty:
        for idx_name, g in hist.groupby("Index"):
            nk = _norm_name(idx_name)
            s = pd.Series(g["Close"].values, index=pd.to_datetime(g["Date"]))
            r = calc_metrics(s, idx_name, classify_index(idx_name), "NSE Official EOD")
            if r is None:
                continue
            if pd.isna(r["1D"]) and nk in eod_1d_map and pd.notna(eod_1d_map[nk]):
                r["1D"] = round(float(eod_1d_map[nk]), 2)
            if nk in yf_by_norm:
                _, _, ys = yf_by_norm[nk]
                yr = calc_metrics(ys, idx_name, classify_index(idx_name), "YF Official Index")
                if yr is not None:
                    for col in fill_cols:
                        if (pd.isna(r.get(col)) or r.get(col) == "") and pd.notna(yr.get(col)) and yr.get(col) != "":
                            r[col] = yr[col]
                    if pd.notna(r.get("1Y")) and g["Date"].nunique() < 200:
                        r["Source"] = "NSE EOD + YF Hist"
            rows.append(r)
            seen_all.add(nk)
            if pd.notna(r.get("1Y")):
                covered_1y.add(nk)

    for nk, (nm, cat, s) in yf_by_norm.items():
        if nk in seen_all:
            continue
        r = calc_metrics(s, nm, cat, "YF Official Index")
        if r is not None:
            rows.append(r)
            seen_all.add(nk)
            if pd.notna(r.get("1Y")):
                covered_1y.add(nk)

    row_by_norm = {_norm_name(r["Index"]): i for i, r in enumerate(rows)}
    for pr in build_ew_proxies(covered_1y, cutoff_date):
        nk = _norm_name(pr["Index"])
        if nk in row_by_norm:
            tgt = rows[row_by_norm[nk]]
            for col in fill_cols:
                if col in ("52W_High", "52W_Low"):
                    continue
                if (pd.isna(tgt.get(col)) or tgt.get(col) == "") and pd.notna(pr.get(col)) and pr.get(col) != "":
                    tgt[col] = pr[col]
            if tgt["Source"] == "NSE Official EOD":
                tgt["Source"] = "NSE Close + EW Hist"
        else:
            rows.append(pr)

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        n50 = out_df[out_df["Index"].map(_norm_name) == "nifty 50"]
        if not n50.empty:
            ref = n50.iloc[0]
            for lbl in ["1D", "1W", "1M", "3M", "6M", "1Y"]:
                if lbl in out_df.columns and pd.notna(ref.get(lbl)):
                    out_df[f"RS_{lbl}"] = (out_df[lbl] - float(ref[lbl])).round(2)
        out_df = out_df.sort_values(["1M", "3M"], ascending=[False, False], na_position="last")

    out_df.to_csv(OUT_FILE, index=False)
    print(f"Saved {OUT_FILE}: {len(out_df)} indices | 1Y filled: {int(out_df['1Y'].notna().sum()) if '1Y' in out_df.columns else 0}")


if __name__ == "__main__":
    main()
