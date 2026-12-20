import re
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

try:
    import plotly.graph_objects as go
    PLOTLY_OK = True
except Exception:
    PLOTLY_OK = False

st.set_page_config(page_title="Index Stock Performance", layout="wide")

UP, DOWN = "#00d4aa", "#ff5c7a"
RET_COLS = ["1D", "1W", "1M", "3M", "6M", "1Y"]
PERIODS = [
    ("1W", pd.DateOffset(weeks=1)),
    ("1M", pd.DateOffset(months=1)),
    ("3M", pd.DateOffset(months=3)),
    ("6M", pd.DateOffset(months=6)),
    ("1Y", pd.DateOffset(years=1)),
]
BENCH_YF = {"Nifty 50": "^NSEI", "Nifty 500": "^CRSLDX"}
LARGE_INDEX_THRESHOLD = 120

CSS = """
<style>
.stApp { background: radial-gradient(1100px 560px at 8% -8%, #16264a 0%, #0b1220 58%); }
section[data-testid="stSidebar"] { background: #0e1626; border-right: 1px solid #1e2a44; }
.hero { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:18px 20px;
        border-radius:18px; margin-bottom:14px; box-shadow:0 10px 30px rgba(29,78,216,.28);
        background: linear-gradient(120deg,#0f766e 0%,#1d4ed8 55%,#7c3aed 100%); }
.hero-t { font-size:1.45rem; font-weight:800; color:#fff; letter-spacing:.2px; }
.hero-s { color:rgba(255,255,255,.82); font-size:.82rem; margin-top:2px; }
.pill { background:rgba(255,255,255,.16); color:#fff; padding:6px 12px; border-radius:999px;
        font-size:.76rem; white-space:nowrap; }
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:12px; margin:6px 0 14px; }
.kpi { background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.08); border-left:4px solid var(--accent);
       border-radius:14px; padding:12px 14px; }
.kpi-l { font-size:.7rem; text-transform:uppercase; letter-spacing:.09em; color:#8fa3c7; }
.kpi-v { font-size:1.35rem; font-weight:800; color:#fff; line-height:1.2; margin-top:2px; }
.kpi-s { font-size:.74rem; color:#9fb0d0; margin-top:2px; }
button[data-baseweb="tab"] { font-weight:700; }
</style>
"""


def norm_idx_name(name):
    s = str(name).strip().lower().replace("&", "and").replace("-", " ")
    s = s.replace("railwayspsu", "railways psu")
    s = re.sub(r"\s+index$", "", s)
    s = " ".join(s.split())
    return "nifty india vix" if s == "india vix" else s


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


def calc_stock_row(sym, close_ser):
    s = close_ser.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s > 0]
    if s.empty:
        return None
    last_dt, last_c = s.index[-1], float(s.iloc[-1])
    row = {
        "Stock": sym,
        "Date": last_dt.strftime("%d-%b-%y"),
        "Close": round(last_c, 2),
        "1D": round((last_c / float(s.iloc[-2]) - 1.0) * 100.0, 2) if len(s) >= 2 else np.nan,
    }
    for lbl, off in PERIODS:
        row[lbl] = pct_at_offset(s, off)
    w52 = s[s.index >= last_dt - pd.Timedelta(days=365)]
    if len(w52) >= 20:
        hi52, lo52 = float(w52.max()), float(w52.min())
        row["52W_High"] = round(hi52, 2)
        row["52W_Low"] = round(lo52, 2)
        row["From_52W_H"] = round((last_c / hi52 - 1.0) * 100.0, 2)
        row["From_52W_L"] = round((last_c / lo52 - 1.0) * 100.0, 2)
    else:
        row["52W_High"] = np.nan
        row["52W_Low"] = np.nan
        row["From_52W_H"] = np.nan
        row["From_52W_L"] = np.nan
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


def dma_badge(r):
    d20, d50, d200 = r.get("DMA20_Pct"), r.get("DMA50_Pct"), r.get("DMA200_Pct")
    if pd.isna(d200):
        return "-"
    if pd.notna(d20) and pd.notna(d50) and d20 > 0 and d50 > 0 and d200 > 0:
        return "🟢 >20/50/200"
    if d200 > 0:
        return "🟡 >200 DMA"
    if pd.notna(d20) and d20 > 0:
        return "🔵 Rebound (>20)"
    return "🔴 <200 DMA"


def mom_quadrant(r):
    m1, m3 = r.get("1M"), r.get("3M")
    if pd.isna(m1) or pd.isna(m3):
        return "-"
    if m1 >= 0 and m3 >= 0:
        return "🟢 Leading"
    if m1 >= 0 and m3 < 0:
        return "🔵 Improving"
    if m1 < 0 and m3 >= 0:
        return "🟠 Weakening"
    return "🔴 Lagging"


def parse_spark(x):
    if not isinstance(x, str) or not x:
        return None
    try:
        return [float(v) for v in x.split()]
    except ValueError:
        return None


def kpi_cards(items):
    html = '<div class="kpi-grid">' + "".join(
        f'<div class="kpi" style="--accent:{c}"><div class="kpi-l">{l}</div>'
        f'<div class="kpi-v">{v}</div><div class="kpi-s">{s}</div></div>' for l, v, s, c in items
    ) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


def style_pct_df(df, cols):
    def _color(val):
        if pd.isna(val):
            return ""
        if val > 0:
            return f"color: {UP}; font-weight: 600;"
        if val < 0:
            return f"color: {DOWN}; font-weight: 600;"
        return ""
    valid = [c for c in cols if c in df.columns]
    if not valid:
        return df
    try:
        styler = df.style
        if hasattr(styler, "map"):
            return styler.map(_color, subset=valid)
        return styler.applymap(_color, subset=valid)
    except Exception:
        return df


def style_fig(fig, height):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=8, r=8, t=30, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(size=12),
    )
    return fig


@st.cache_data(ttl=3600)
def load_smap():
    m = pd.read_csv("sector_map.csv")
    m["Symbol"] = m["Symbol"].astype(str).str.strip().str.upper()
    m["Index"] = m["Index"].astype(str).str.strip()
    m["_nk"] = m["Index"].map(norm_idx_name)
    return m


@st.cache_data(ttl=300)
def load_indices_opt():
    try:
        ix = pd.read_csv("indices.csv")
        ix["_nk"] = ix["Index"].map(norm_idx_name)
        return ix
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def load_scanner_meta():
    try:
        with open("updated.txt") as fh:
            upd = fh.read().strip()
    except Exception:
        upd = "unknown"
    rs_map = {}
    try:
        d = pd.read_csv("data.csv")
        d["Stock"] = d["Stock"].astype(str).str.strip().str.upper()
        for col in ("RS_Nifty Total Market", "RS_Nifty 500", "RS_Nifty 50", "RS_All NSE"):
            if col in d.columns:
                rs_map = d.set_index("Stock")[col].to_dict()
                break
    except Exception:
        pass
    return upd, rs_map


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_constituents_perf(symbols_tuple, cutoff_iso):
    syms = list(symbols_tuple)
    cutoff_dt = datetime.date.fromisoformat(cutoff_iso) if cutoff_iso else None
    rows, skipped = [], []
    tickers = [s + ".NS" for s in syms]
    for i in range(0, len(tickers), 100):
        batch = tickers[i:i + 100]
        try:
            df = yf.download(batch, period="15mo", group_by="ticker",
                             progress=False, threads=True, auto_adjust=False)
        except Exception:
            skipped.extend(t[:-3] for t in batch)
            continue
        if df is None or df.empty:
            skipped.extend(t[:-3] for t in batch)
            continue
        is_multi = isinstance(df.columns, pd.MultiIndex)
        avail = set(df.columns.get_level_values(0)) if is_multi else set()
        for tk in batch:
            sym = tk[:-3]
            try:
                sub = df[tk] if (is_multi and tk in avail) else (df if (not is_multi and len(batch) == 1) else None)
                if sub is None or sub.empty or "Close" not in sub.columns:
                    skipped.append(sym)
                    continue
                c = sub["Close"].dropna()
                c = c.iloc[:, 0].dropna() if isinstance(c, pd.DataFrame) else c
                idx = pd.to_datetime(c.index)
                c.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
                if cutoff_dt is not None:
                    c = c[c.index.date <= cutoff_dt]
                r = calc_stock_row(sym, c)
                if r is None:
                    skipped.append(sym)
                else:
                    rows.append(r)
            except Exception:
                skipped.append(sym)
    return pd.DataFrame(rows), sorted(set(skipped))


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_yf_benchmark_rets(ticker, cutoff_iso):
    cutoff_dt = datetime.date.fromisoformat(cutoff_iso) if cutoff_iso else None
    try:
        df = yf.download(ticker, period="15mo", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        c = df["Close"].dropna()
        c = c.iloc[:, 0].dropna() if isinstance(c, pd.DataFrame) else c
        idx = pd.to_datetime(c.index)
        c.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        if cutoff_dt is not None:
            c = c[c.index.date <= cutoff_dt]
        return calc_stock_row(ticker, c)
    except Exception:
        return None
  st.markdown(CSS, unsafe_allow_html=True)

try:
    smap = load_smap()
except FileNotFoundError:
    st.error("`sector_map.csv` repo me nahi mili.")
    st.stop()

idx_df = load_indices_opt()
updated, rs_map = load_scanner_meta()

vix_pill = ""
if not idx_df.empty and "Category" in idx_df.columns:
    vr_df = idx_df[idx_df["Category"] == "Volatility"]
    if not vr_df.empty and pd.notna(vr_df.iloc[0].get("Close")):
        vr = vr_df.iloc[0]
        vchg = f" ({vr['1D']:+.1f}%)" if pd.notna(vr.get("1D")) else ""
        vix_pill = f'<span class="pill">⚡ VIX: {vr["Close"]:.2f}{vchg}</span>'

st.markdown(
    f'<div class="hero"><div><div class="hero-t">🧭 Index Stock Performance</div>'
    f'<div class="hero-s">Definedge-style · Selected Index Only · 1D / 1W / 1M / 3M / 6M / 1Y · 52W H/L</div></div>'
    f'<div style="display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end;">'
    f'{vix_pill}<span class="pill">🕒 {updated}</span></div></div>',
    unsafe_allow_html=True,
)

# Build mapped index catalog sorted by 1M return (from indices.csv when available)
smap_cnt = smap.groupby("_nk")["Symbol"].nunique().to_dict()
smap_lbl = smap.groupby("_nk")["Index"].first().to_dict()
idx_meta = {}
if not idx_df.empty:
    for _, r in idx_df.iterrows():
        if r.get("Category") == "Volatility":
            continue
        nk = r["_nk"]
        if nk not in idx_meta:
            idx_meta[nk] = r

catalog = []
for nk, cnt in smap_cnt.items():
    ir = idx_meta.get(nk)
    nm = str(ir["Index"]) if ir is not None else smap_lbl[nk]
    m1 = float(ir["1M"]) if (ir is not None and pd.notna(ir.get("1M"))) else np.nan
    catalog.append({"nk": nk, "name": nm, "cnt": int(cnt), "m1": m1})
cat_df = pd.DataFrame(catalog).sort_values(["m1", "cnt"], ascending=[False, False], na_position="last")
meta_by_k = {r["nk"]: r for _, r in cat_df.iterrows()}

c1, c2, c3 = st.columns([2.2, 1.3, 1.2])
placeholder = "__NONE__"
opts = [placeholder] + cat_df["nk"].tolist()


def _fmt_opt(nk):
    if nk == placeholder:
        return "— Index chuno (sirf wahi open hoga) —"
    r = meta_by_k[nk]
    m1_s = f"1M {r['m1']:+.1f}%" if pd.notna(r["m1"]) else "1M n/a"
    return f"{r['name']}  ({m1_s} · {r['cnt']} stocks)"


sel_nk = c1.selectbox("Index (Group)", opts, format_func=_fmt_opt, key="ip_idx_pick")
MODE_OPTS = ["📊 Returns % (TABLE)", "⚡ RS vs Benchmark (pp)"]
if hasattr(st, "segmented_control"):
    view_mode = c2.segmented_control("View", MODE_OPTS, default=MODE_OPTS[0],
                                     label_visibility="collapsed", key="ip_mode") or MODE_OPTS[0]
else:
    view_mode = c2.radio("View", MODE_OPTS, index=0, horizontal=True,
                         label_visibility="collapsed", key="ip_mode")
is_rs = view_mode.startswith("⚡")

BENCH_OPTS = ["Selected Index (Self)", "Nifty 50", "Nifty 500"]
bench_choice = c3.selectbox("Denominator (Benchmark)", BENCH_OPTS, index=0, key="ip_bench")

if sel_nk == placeholder:
    st.info("Upar dropdown se koi bhi index select karein — **sirf usi index ke stocks** ka `1D / 1W / 1M / 3M / 6M / 1Y` aur `52W High/Low %` data load hoga.")
    st.stop()

sel_info = meta_by_k[sel_nk]
sel_syms = tuple(sorted(set(smap.loc[smap["_nk"] == sel_nk, "Symbol"].tolist())))

# Compact inline controls + slider (no need to open sidebar on mobile)
f1, f2, f3, f4 = st.columns([1.1, 1.3, 1.2, 0.9])
sort_opts = ["1M", "1W", "3M", "6M", "1Y", "1D", "From_52W_H", "From_52W_L"]
sort_col = f1.selectbox("Sort by", sort_opts, index=0, key="ip_sort")
max_off_52w = f2.slider("52W High se max doori (%)", -100, 0, -100, 5, key="ip_52w_sl",
                        help="-10% set karo to sirf 52W close high ke 10% andar wale stocks dikhenge.")
search_q = f3.text_input("Search stock", "", key="ip_search").strip().upper()
sort_asc = f4.checkbox("Lowest first", False, key="ip_asc")

with st.expander("⚙️ Extra Options", expanded=False):
    ec1, ec2, ec3 = st.columns(3)
    closing_only = ec1.checkbox("Closing Basis (15:45 IST cutoff)", True, key="ip_close_only")
    only_200 = ec2.checkbox("Sirf >200 DMA stocks", False, key="ip_only_200")
    if ec3.button("🔄 Refresh Yahoo Data", key="ip_refresh"):
        fetch_constituents_perf.clear()
        fetch_yf_benchmark_rets.clear()

now_ist = datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)
cutoff_iso = get_completed_close_cutoff(now_ist).isoformat() if closing_only else ""

# Safety gate for very large broad indices (>120 stocks)
if len(sel_syms) > LARGE_INDEX_THRESHOLD:
    load_key = f"ip_loaded_{sel_nk}_{cutoff_iso}"
    if not st.session_state.get(load_key, False):
        st.warning(f"**{sel_info['name']}** me **{len(sel_syms)} stocks** hain — Yahoo se load hone me ~30–60 sec lag sakte hain.")
        if st.button(f"📥 Load {len(sel_syms)} Stocks", key=f"ip_btn_{sel_nk}"):
            st.session_state[load_key] = True
            st.rerun()
        st.stop()

with st.spinner(f"{sel_info['name']} ({len(sel_syms)} stocks) ka closing data fetch ho raha hai..."):
    perf_df, skipped = fetch_constituents_perf(sel_syms, cutoff_iso)

if perf_df.empty:
    st.warning("Yahoo Finance se is index ke stocks ka data nahi mila. Thodi der baad retry karein.")
    st.stop()

perf_df["DMA Status"] = perf_df.apply(dma_badge, axis=1)
perf_df["Trend"] = perf_df.apply(mom_quadrant, axis=1)
if rs_map:
    perf_df["RS 3M"] = perf_df["Stock"].map(rs_map)

close_dt = ""
_dts = pd.to_datetime(perf_df["Date"], format="%d-%b-%y", errors="coerce").dropna()
if len(_dts):
    close_dt = _dts.max().strftime("%d-%b-%y")

# Resolve benchmark returns for RS mode (indices.csv -> YF index -> EW avg fallback)
bench_rets = {}
bench_lbl = ""
if bench_choice == "Selected Index (Self)":
    ir_self = idx_meta.get(sel_nk)
    if ir_self is not None and pd.notna(ir_self.get("1M")):
        bench_rets = {c: ir_self.get(c, np.nan) for c in RET_COLS}
        bench_lbl = sel_info["name"]
    else:
        bench_rets = {c: perf_df[c].dropna().mean() if perf_df[c].notna().any() else np.nan for c in RET_COLS}
        bench_lbl = f"{sel_info['name']} (EW avg)"
else:
    bnk = norm_idx_name(bench_choice)
    ir_b = idx_meta.get(bnk)
    if ir_b is not None and pd.notna(ir_b.get("1M")):
        bench_rets = {c: ir_b.get(c, np.nan) for c in RET_COLS}
        bench_lbl = bench_choice
    else:
        br_yf = fetch_yf_benchmark_rets(BENCH_YF[bench_choice], cutoff_iso)
        if br_yf is not None:
            bench_rets = {c: br_yf.get(c, np.nan) for c in RET_COLS}
            bench_lbl = f"{bench_choice} (YF)"
        else:
            bench_rets = {c: np.nan for c in RET_COLS}
            bench_lbl = bench_choice

# KPI Cards (from full loaded index constituents before filtering)
kpis = []
ir_show = idx_meta.get(sel_nk)
if ir_show is not None and pd.notna(ir_show.get("1M")):
    _m3 = f"{ir_show['3M']:+.1f}%" if pd.notna(ir_show.get("3M")) else "n/a"
    _y1 = f"{ir_show['1Y']:+.1f}%" if pd.notna(ir_show.get("1Y")) else "n/a"
    kpis.append((f"{sel_info['name'][:16]}", f"1M {ir_show['1M']:+.1f}%", f"3M {_m3} · 1Y {_y1}", "#4cc9f0"))
else:
    _ew1m = perf_df["1M"].dropna().mean() if perf_df["1M"].notna().any() else np.nan
    kpis.append((f"{sel_info['name'][:16]}", f"EW {_ew1m:+.1f}%" if pd.notna(_ew1m) else f"{len(perf_df)} stocks",
                 f"Close: {close_dt}", "#4cc9f0"))

for tf, colr in [("1W", "#00d4aa"), ("1M", "#ff9f43")]:
    if perf_df[tf].notna().any():
        tp = perf_df.loc[perf_df[tf].idxmax()]
        kpis.append((f"Top {tf}", str(tp["Stock"]), f"{tp[tf]:+.2f}% close", colr))

near_52 = int((perf_df["From_52W_H"] >= -5.0).sum()) if perf_df["From_52W_H"].notna().any() else 0
kpis.append(("Near 52W High", f"{near_52}/{len(perf_df)}", "5% ke andar (close)", "#a78bfa"))
above_200 = int((perf_df["DMA200_Pct"] > 0).sum()) if perf_df["DMA200_Pct"].notna().any() else 0
pct_200 = round(above_200 / len(perf_df) * 100) if len(perf_df) else 0
kpis.append((">200 DMA", f"{pct_200}%", f"{above_200}/{len(perf_df)} stocks", "#34d399"))
kpi_cards(kpis)

# Apply view transform (TABLE vs RS) and filters
view_df = perf_df.copy()
if is_rs:
    for c in RET_COLS:
        bv = bench_rets.get(c, np.nan)
        view_df[c] = (view_df[c] - float(bv)).round(2) if pd.notna(bv) else np.nan
    st.caption(f"⚡ **RS Mode:** Har stock ka return minus **{bench_lbl}** (pp). Plus (+) = benchmark ko beat kar raha hai. Close: **{close_dt}**.")
else:
    st.caption(f"📊 **Closing Basis ({close_dt}):** `52W High %` = `0%` matlab 52W close high par (minus = high se neeche). `52W Low %` = plus matlab low se upar.")

if max_off_52w > -100:
    view_df = view_df[view_df["From_52W_H"].notna() & (view_df["From_52W_H"] >= max_off_52w)]
if only_200:
    view_df = view_df[view_df["DMA200_Pct"].notna() & (view_df["DMA200_Pct"] > 0)]
if search_q:
    view_df = view_df[view_df["Stock"].str.contains(search_q, na=False, regex=False)]

view_df = view_df.sort_values(sort_col, ascending=sort_asc, na_position="last").reset_index(drop=True)

if view_df.empty:
    st.info("Filter se koi stock match nahi hua. Slider ya search reset karein.")
    st.stop()

out = pd.DataFrame()
out["Sr"] = np.arange(1, len(view_df) + 1)
out["Stock"] = view_df["Stock"]
out["26W"] = view_df["Spark"].map(parse_spark)
out["Close"] = view_df["Close"]
for c in RET_COLS:
    out[c] = view_df[c]
out["52W High %"] = view_df["From_52W_H"]
out["52W Low %"] = view_df["From_52W_L"]
out["Trend"] = view_df["Trend"]
out["DMA Status"] = view_df["DMA Status"]
if "RS 3M" in view_df.columns:
    out["RS 3M"] = view_df["RS 3M"]

cc = st.column_config
cfg = {
    "Sr": cc.NumberColumn("Sr", width="small", format="%d"),
    "26W": cc.LineChartColumn("26W", width="small"),
    "Close": cc.NumberColumn("LCP", format="%.2f"),
}
unit_lbl = "pp" if is_rs else "%"
for c in RET_COLS:
    cfg[c] = cc.NumberColumn(f"{c} ({unit_lbl})", format="%.2f")
cfg["52W High %"] = cc.NumberColumn("52W High %", format="%.2f")
cfg["52W Low %"] = cc.NumberColumn("52W Low %", format="%.2f")
if "RS 3M" in out.columns:
    cfg["RS 3M"] = cc.ProgressColumn("RS 3M", min_value=0, max_value=100, format="%d")

pct_cols = RET_COLS + ["52W High %", "52W Low %"]
st.dataframe(style_pct_df(out, pct_cols), use_container_width=True, hide_index=True,
             height=min(620, 42 * len(out) + 56), column_config=cfg)

safe_fn = re.sub(r"[^a-z0-9]+", "_", sel_info["name"].lower()).strip("_")
st.download_button("⬇️ Download CSV", out.drop(columns=["26W"], errors="ignore").to_csv(index=False),
                   f"{safe_fn}_performance.csv")

if skipped:
    with st.expander(f"Yahoo data nahi mila: {len(skipped)} stocks"):
        st.write(", ".join(skipped))

# Visual Charts
if PLOTLY_OK and view_df[sort_col].notna().any():
    ch_df = view_df.dropna(subset=[sort_col]).sort_values(sort_col, ascending=True)
    if len(ch_df) > 40:
        st.caption(f"Chart readability ke liye Top 20 + Bottom 20 dikh rahe hain ({len(ch_df)} me se).")
        ch_df = pd.concat([ch_df.head(20), ch_df.tail(20)]).drop_duplicates(subset=["Stock"])
    unit = "pp" if (is_rs and sort_col in RET_COLS) else "%"
    st.markdown(f"**{sel_info['name']} · {sort_col} ({'vs ' + bench_lbl if (is_rs and sort_col in RET_COLS) else 'Closing %'})**")
    fig = go.Figure(go.Bar(
        x=ch_df[sort_col], y=ch_df["Stock"], orientation="h",
        marker_color=[UP if v >= 0 else DOWN for v in ch_df[sort_col]],
        text=[f"{v:+.2f}{unit}" for v in ch_df[sort_col]], textposition="outside",
    ))
    fig.add_vline(x=0, line_color="#8892b0", line_width=1)
    fig.update_xaxes(title=f"{sort_col} ({unit})", zeroline=False)
    st.plotly_chart(style_fig(fig, max(340, 22 * len(ch_df) + 70)),
                    use_container_width=True, config={"displayModeBar": False})

    if not is_rs:
        qd = view_df.dropna(subset=["1M", "3M"])
        if len(qd) >= 3:
            st.markdown("**Momentum Map (1M vs 3M)** · Top-Right = Strongest Leaders")
            qf = go.Figure(go.Scatter(
                x=qd["3M"], y=qd["1M"], mode="markers+text", text=qd["Stock"],
                textposition="top center", textfont=dict(size=10),
                marker=dict(size=10, color=[UP if (m1 >= 0 and m3 >= 0) else ("#f7b955" if m1 >= 0 or m3 >= 0 else DOWN)
                                            for m1, m3 in zip(qd["1M"], qd["3M"])]),
            ))
            qf.add_hline(y=0, line_color="#8892b0", line_dash="dot")
            qf.add_vline(x=0, line_color="#8892b0", line_dash="dot")
            qf.update_xaxes(title="3M Return %")
            qf.update_yaxes(title="1M Return %")
            st.plotly_chart(style_fig(qf, 420), use_container_width=True, config={"displayModeBar": False})
