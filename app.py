import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_OK = True
except Exception:
    PLOTLY_OK = False

st.set_page_config(page_title="My Stock Scanner", layout="wide")

EMA_PERIODS = {"D": [20, 50, 200], "W": [10, 20, 50], "M": [10, 20]}
UNIVERSES = ["Nifty 50", "Nifty 100", "Nifty 500", "Nifty Total Market", "All NSE"]
CMP = {"1 Week ago": "_1W", "2 Weeks ago": "_2W", "1 Month ago": "_1M"}
W_LB_OPTS = {
    "20W High (~5M)": 20,
    "10W High (~2.5M)": 10,
    "4W High (~1M)": 4,
    "52W High (1Y)": 52,
}


@st.cache_data(ttl=300)
def load():
    data = pd.read_csv("data.csv")
    try:
        with open("updated.txt") as fh:
            upd = fh.read().strip()
    except Exception:
        upd = "unknown"
    return data, upd


@st.cache_data(ttl=3600)
def load_sector_map():
    m = pd.read_csv("sector_map.csv")
    m["Symbol"] = m["Symbol"].astype(str).str.strip()
    m["Index"] = m["Index"].astype(str).str.strip()
    if "Group" not in m.columns:
        m["Group"] = m["Index"]
    if "Core" not in m.columns:
        m["Core"] = 1
    return m


def primary_sector(smap):
    """Har stock ka 'sahi' sector: core sector index pehle, phir sabse chhota (specific) index."""
    t = smap.copy()
    if "Tier" not in t.columns:
        t["Tier"] = 5
    t["Size"] = t["Index"].map(t.groupby("Index")["Symbol"].nunique())
    t = t.sort_values(["Core", "Tier", "Size", "Index"],
                      ascending=[False, True, True, True]).drop_duplicates("Symbol")
    return t.set_index("Symbol")["Group"].to_dict(), t.set_index("Symbol")["Index"].to_dict()


def sector_table(data, smap, bench, method, min_n):
    """Har index ka 3M return (constituents se), benchmark se muqabla."""
    agg = (lambda s: s.mean()) if method.startswith("Equal") else (lambda s: s.median())
    has_lag = "Ret3M_1W" in data.columns
    bmask = data[f"RS_{bench}"].notna()
    b0 = agg(data.loc[bmask, "Ret3M"].dropna())
    b1 = agg(data.loc[bmask, "Ret3M_1W"].dropna()) if has_lag else np.nan
    rows, skipped = [], []
    for name, g in smap.groupby("Index"):
        syms = set(g["Symbol"])
        m = data[data["Stock"].isin(syms)]
        v = m["Ret3M"].dropna()
        if len(v) < min_n:
            skipped.append(f"{name} ({len(v)})")
            continue
        r0 = agg(v)
        ex = r0 - b0
        chg = np.nan
        if has_lag:
            chg = ex - (agg(m["Ret3M_1W"].dropna()) - b1)
        rows.append({
            "Index": name,
            "Stocks": f"{len(v)}/{len(syms)}",
            "Ret 3M %": round(r0, 1),
            "Bench 3M %": round(b0, 1),
            "Excess pp": round(ex, 1),
            "Excess chg vs 1W": round(chg, 1) if np.isfinite(chg) else np.nan,
            "Stocks beating %": round((v > b0).mean() * 100, 0),
        })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("Excess pp", ascending=False).reset_index(drop=True)
    return out, skipped


STAGES = ["1 Base", "1 Late (MA ke upar)", "2 Advancing", "2 Weakening", "3 Top", "4 Decline"]


def add_stage(f, flat, weak_n):
    """Weinstein stage, 200 DMA ke slope + price se. Stage 2 me warning bhi gine jate hain."""
    f = f.copy()
    s, ctx, d = f["SMA200_S20"], f["SMA200_Ctx"], f["SMA200_Dist"]
    na = s.isna() | ctx.isna() | d.isna()
    above = d > 0
    rising, falling = s > flat, s < -flat
    flatm = ~rising & ~falling
    came_up = ctx >= 0
    w1 = f["SMA50_Dist"] < 0
    w2 = f["SMA50_S10"] < 0
    w3 = (ctx > 0) & (s < 0.5 * ctx / 3)
    w4 = (f["MRS"] < 0) if "MRS" in f.columns else pd.Series(False, index=f.index)
    n_warn = w1.astype(int) + w2.astype(int) + w3.astype(int) + w4.astype(int)
    f["Stage"] = np.select(
        [na, above & rising & (n_warn >= weak_n), above & rising, falling,
         (~above & rising) | (flatm & came_up), flatm & ~came_up & above, flatm & ~came_up],
        ["n/a", "2 Weakening", "2 Advancing", "4 Decline", "3 Top", "1 Late (MA ke upar)", "1 Base"],
        default="n/a")
    names = ["Close < 50DMA", "50DMA gir raha", "200DMA slow ho raha", "RS line negative"]
    flags = zip(w1.values, w2.values, w3.values, w4.values)
    f["Stage Warnings"] = [
        ", ".join(n for n, x in zip(names, fl) if x) if st_.startswith("2") else ""
        for st_, fl in zip(f["Stage"].values, flags)
    ]
    return f


STAGE_COLORS = {"2 Advancing": "#00d4aa", "2 Weakening": "#f7b955", "1 Late (MA ke upar)": "#4cc9f0",
                "1 Base": "#8892b0", "3 Top": "#ff9f43", "4 Decline": "#ff5c7a", "n/a": "#4a5568"}
STAGE_BADGE = {"2 Advancing": "🟢 2 Advancing", "2 Weakening": "🟠 2 Weakening", "1 Late (MA ke upar)": "🔵 1 Late",
               "1 Base": "⚪ 1 Base", "3 Top": "🟡 3 Top", "4 Decline": "🔴 4 Decline", "n/a": "—"}
UP, DOWN = "#00d4aa", "#ff5c7a"

CSS = """
<style>
.stApp { background: radial-gradient(1100px 560px at 8% -8%, #16264a 0%, #0b1220 58%); }
section[data-testid="stSidebar"] { background: #0e1626; border-right: 1px solid #1e2a44; }
.hero { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:18px 20px;
        border-radius:18px; margin-bottom:14px; box-shadow:0 10px 30px rgba(29,78,216,.28);
        background: linear-gradient(120deg,#0f766e 0%,#1d4ed8 55%,#7c3aed 100%); }
.hero-t { font-size:1.5rem; font-weight:800; color:#fff; letter-spacing:.2px; }
.hero-s { color:rgba(255,255,255,.82); font-size:.82rem; margin-top:2px; }
.pill { background:rgba(255,255,255,.16); color:#fff; padding:6px 12px; border-radius:999px;
        font-size:.76rem; white-space:nowrap; }
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:4px 0 14px; }
.kpi { background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.08); border-left:4px solid var(--accent);
       border-radius:14px; padding:12px 14px; }
.kpi-l { font-size:.7rem; text-transform:uppercase; letter-spacing:.09em; color:#8fa3c7; }
.kpi-v { font-size:1.65rem; font-weight:800; color:#fff; line-height:1.15; margin-top:2px; }
.kpi-s { font-size:.74rem; color:#9fb0d0; margin-top:2px; }
.chips { display:flex; flex-wrap:wrap; gap:8px; margin:0 0 12px; }
.chip { background:rgba(255,209,102,.12); border:1px solid rgba(255,209,102,.45); color:#ffd166;
        padding:4px 10px; border-radius:999px; font-size:.76rem; font-weight:700; }
.stock-head { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:8px 0 6px; }
.stock-head .name { font-size:1.3rem; font-weight:800; color:#fff; margin-right:4px; }
.tag { padding:3px 10px; border-radius:999px; font-size:.74rem; font-weight:700;
       background:rgba(255,255,255,.09); color:#dbe6ff; }
button[data-baseweb="tab"] { font-weight:700; }
</style>
"""


def kpi_cards(items):
    html = '<div class="kpi-grid">' + "".join(
        f'<div class="kpi" style="--accent:{c}"><div class="kpi-l">{l}</div>'
        f'<div class="kpi-v">{v}</div><div class="kpi-s">{s}</div></div>' for l, v, s, c in items) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


def parse_spark(x):
    if not isinstance(x, str) or not x:
        return None
    try:
        return [float(v) for v in x.split()]
    except ValueError:
        return None


def style_fig(fig, height):
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=8, r=8, t=30, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.12), font=dict(size=12))
    return fig


def fig_sector_bars(tbl, selected, bench):
    t = tbl.sort_values("Excess pp")
    colors = [UP if v > 0 else DOWN for v in t["Excess pp"]]
    widths = [3 if n in selected else 0 for n in t["Index"]]
    names = [n.replace("NIFTY ", "").title() for n in t["Index"]]
    fig = go.Figure(go.Bar(
        x=t["Excess pp"], y=names, orientation="h",
        marker=dict(color=colors, line=dict(color="#ffd166", width=widths)),
        text=[f"{v:+.1f}" for v in t["Excess pp"]], textposition="outside",
        customdata=t[["Ret 3M %", "Stocks beating %"]].values,
        hovertemplate="<b>%{y}</b><br>Excess: %{x:+.1f} pp<br>3M: %{customdata[0]:.1f}%<br>Stocks beating: %{customdata[1]:.0f}%<extra></extra>"))
    fig.add_vline(x=0, line_color="#8892b0", line_width=1)
    fig.update_xaxes(title=f"3M excess vs {bench} (pp)", zeroline=False)
    return style_fig(fig, max(340, 24 * len(t) + 60))


def fig_treemap(g):
    fig = go.Figure(go.Treemap(
        labels=list(g.index), parents=[""] * len(g), values=list(g["Stocks"]),
        marker=dict(colors=list(g["AvgRS"]), colorscale=[[0, DOWN], [0.5, "#f7b955"], [1, UP]],
                    cmin=50, cmax=95, colorbar=dict(title="Avg RS")),
        texttemplate="<b>%{label}</b><br>%{value} stocks", textfont=dict(size=14),
        hovertemplate="<b>%{label}</b><br>%{value} stocks<br>Avg RS %{color:.0f}<extra></extra>"))
    return style_fig(fig, 380)


def fig_stage_donut(vc):
    fig = go.Figure(go.Pie(
        labels=list(vc.index), values=list(vc.values), hole=0.62, sort=False,
        marker=dict(colors=[STAGE_COLORS.get(k, "#4a5568") for k in vc.index]),
        textinfo="label+value", textfont=dict(size=12)))
    fig.update_layout(showlegend=False)
    return style_fig(fig, 340)


def fig_scatter(f, rs_col, y_col="DistBO", size_col="VolRatio", y_title="20D high se doori % (upar = breakout zone)", hline_lbl="20D high"):
    fig = go.Figure()
    sizes = (f[size_col].clip(0.5, 4).fillna(1) * 7 + 5)
    order = [s for s in STAGES + ["n/a"] if s in set(f["Stage"])] if "Stage" in f.columns else [None]
    for stg in order:
        m = f if stg is None else f[f["Stage"] == stg]
        fig.add_trace(go.Scatter(
            x=m[rs_col], y=m[y_col], mode="markers", name=stg or "Stocks",
            marker=dict(size=sizes.loc[m.index], color=STAGE_COLORS.get(stg, UP), opacity=0.85, line=dict(width=0)),
            text=m["Stock"], customdata=m["Sector"],
            hovertemplate="<b>%{text}</b><br>%{customdata}<br>RS %{x:.0f} | to high %{y:.1f}%<extra></extra>"))
    fig.add_hline(y=0, line_color="#ffd166", line_dash="dot", annotation_text=hline_lbl, annotation_position="top left")
    fig.add_vline(x=80, line_color="#8892b0", line_dash="dot")
    fig.update_xaxes(title="RS rating (3M)", range=[min(60, float(f[rs_col].min()) - 2), 100])
    fig.update_yaxes(title=y_title, range=[25, -6])
    return style_fig(fig, 460)


@st.cache_data(ttl=1800, show_spinner=False)
def get_ohlc(sym):
    try:
        d = yf.download(sym + ".NS", period="2y", progress=False, auto_adjust=False)
    except Exception:
        return None
    if d is None or d.empty:
        return None
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    d.index = pd.to_datetime(d.index).tz_localize(None)
    return d


def fig_stock(d, row):
    d = d.copy()
    for p in (20, 50, 200):
        d[f"SMA{p}"] = d["Close"].rolling(p).mean()
    d["H20"] = d["High"].rolling(20).max()
    d["L20"] = d["Low"].rolling(20).min()
    v = d.tail(170)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"], close=v["Close"],
                                 increasing_line_color=UP, decreasing_line_color=DOWN, name="Price"), row=1, col=1)
    for col, nm, colr, w in [("SMA20", "20 DMA", "#4cc9f0", 1.2), ("SMA50", "50 DMA", "#f7b955", 1.4),
                             ("SMA200", "200 DMA", "#a78bfa", 1.8), ("H20", "20D High", "rgba(255,209,102,.55)", 1),
                             ("L20", "20D Low", "rgba(255,92,122,.45)", 1)]:
        fig.add_trace(go.Scatter(x=v.index, y=v[col], name=nm, mode="lines", line=dict(width=w, color=colr)), row=1, col=1)
    up = (v["Close"] >= v["Open"]).values
    fig.add_trace(go.Bar(x=v.index, y=v["Volume"], marker_color=[UP if u_ else DOWN for u_ in up],
                         name="Volume", opacity=0.7, showlegend=False), row=2, col=1)
    for key, nm, colr in [("Entry", "Entry", UP), ("SL", "SL", DOWN), ("Target", "Target", "#4cc9f0")]:
        val = row.get(key) if hasattr(row, "get") else None
        if val is not None and pd.notna(val):
            fig.add_hline(y=float(val), line_color=colr, line_dash="dash", annotation_text=f"{nm} {float(val):,.1f}",
                          annotation_position="right", row=1, col=1)
    hvd = row.get("HV date") if hasattr(row, "get") else None
    if isinstance(hvd, str) and hvd:
        try:
            x0 = pd.to_datetime(hvd, format="%d-%b-%y")
            if v.index[0] <= x0 <= v.index[-1]:
                fig.add_shape(type="line", x0=x0, x1=x0, y0=0, y1=1, xref="x", yref="paper",
                              line=dict(color="rgba(255,209,102,.85)", width=1.5, dash="dot"))
                fig.add_annotation(x=x0, y=1.0, xref="x", yref="paper", text="HV bar", showarrow=False,
                                   font=dict(color="#ffd166", size=11), yshift=8)
        except Exception:
            pass
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[dict(bounds=["sat", "mon"])])
    return style_fig(fig, 600)
def fig_stock_weekly(d, row, w_lb_num):
    """Completed weekly candles (<= W_Cutoff / W_EndDate) + 10/20/40W SMA + 20W Avg Vol line."""
    sub = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    cut_str = row.get("W_Cutoff")
    if not isinstance(cut_str, str) or not cut_str:
        cut_str = row.get("W_EndDate")
    if isinstance(cut_str, str) and cut_str:
        try:
            cut_dt = pd.to_datetime(cut_str, format="%d-%b-%y").date()
            sub = sub[sub.index.date <= cut_dt]
        except Exception:
            pass
    w = sub.resample("W-FRI").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna(subset=["Open", "High", "Low", "Close"])
    if len(w) < 5:
        return None
    for p in (10, 20, 40):
        w[f"SMA{p}"] = w["Close"].rolling(p).mean()
    w["VAvg20"] = w["Volume"].rolling(20).mean().shift(1)
    v = w.tail(80)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"], close=v["Close"],
                                 increasing_line_color=UP, decreasing_line_color=DOWN, name="Weekly"), row=1, col=1)
    for col, nm, colr, lw in [("SMA10", "10W SMA", "#4cc9f0", 1.2), ("SMA20", "20W SMA", "#f7b955", 1.5),
                              ("SMA40", "40W SMA", "#a78bfa", 1.8)]:
        fig.add_trace(go.Scatter(x=v.index, y=v[col], name=nm, mode="lines", line=dict(width=lw, color=colr)), row=1, col=1)
    prev_hi = row.get(f"W_PrevHigh{w_lb_num}")
    if prev_hi is not None and pd.notna(prev_hi):
        fig.add_hline(y=float(prev_hi), line_color="#ffd166", line_dash="dash",
                      annotation_text=f"Prev {w_lb_num}W High {float(prev_hi):,.1f}",
                      annotation_position="right", row=1, col=1)
    up = (v["Close"] >= v["Open"]).values
    fig.add_trace(go.Bar(x=v.index, y=v["Volume"], marker_color=[UP if u_ else DOWN for u_ in up],
                         name="W Volume", opacity=0.72, showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=v["VAvg20"], name="20W Avg Vol", mode="lines",
                             line=dict(width=1.6, color="#ffd166")), row=2, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    return style_fig(fig, 600)


def add_52w_dist(d):
    out = d.copy()
    if "Dist_52WH" in out.columns and out["Dist_52WH"].notna().any():
        out["From_52WH"] = pd.to_numeric(out["Dist_52WH"], errors="coerce").round(2) + 0.0
    elif "W_PrevHigh52" in out.columns and "Price" in out.columns:
        p = pd.to_numeric(out["Price"], errors="coerce")
        hi_prev = pd.to_numeric(out["W_PrevHigh52"], errors="coerce")
        hi_eff = np.maximum(hi_prev, p)
        valid = p.notna() & hi_prev.notna() & (hi_prev > 0) & (hi_eff > 0)
        out["From_52WH"] = ((p / hi_eff.where(valid) - 1.0) * 100.0).round(2) + 0.0
    elif "W_DistBO52" in out.columns:
        wd = pd.to_numeric(out["W_DistBO52"], errors="coerce")
        out["From_52WH"] = ((-np.maximum(0.0, wd)).where(wd.notna()).round(2) + 0.0)
    else:
        out["From_52WH"] = np.nan
    return out


TOP_OPTS = {"Top 1": 1, "Top 2": 2, "Top 3": 3, "Top 4": 4, "Top 5": 5, "Top 7": 7,
            "Top 10": 10, "Sab (jo beat kar rahe)": 999}

try:
    df, updated = load()
    df = add_52w_dist(df)
except FileNotFoundError:
    st.error("data.csv nahi mila. GitHub > Actions > 'Update Data' > Run workflow chalao.")
    st.stop()

have_weekly = all(c in df.columns for c in ["W_EndDate", "W_Close", "W_Body", "W_VolRatio", "W_Brk20"])
w_cutoff_lbl = ""
if have_weekly:
    _wcol = "W_Cutoff" if "W_Cutoff" in df.columns else "W_EndDate"
    _vals = df[_wcol].dropna().astype(str)
    _vals = _vals[_vals != ""]
    if len(_vals):
        w_cutoff_lbl = _vals.iloc[0]

st.markdown(CSS, unsafe_allow_html=True)
_wk_pill = f'<span class="pill">📆 Wk: {w_cutoff_lbl}</span>' if w_cutoff_lbl else ""
st.markdown(f'<div class="hero"><div><div class="hero-t">📊 My Stock Scanner</div>'
            f'<div class="hero-s">RS · Sector · Setups · Stage · Weekly</div></div>'
            f'<div style="display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end;">'
            f'{_wk_pill}<span class="pill">🕒 {updated}</span></div></div>', unsafe_allow_html=True)

# Top quick switcher (Daily stays default & untouched)
MODE_OPTS = ["📅 Daily (Live)", "📆 Weekly (Completed Week)"]
if hasattr(st, "segmented_control"):
    view_mode = st.segmented_control("Scan Mode", MODE_OPTS, default=MODE_OPTS[0],
                                     label_visibility="collapsed", key="view_mode") or MODE_OPTS[0]
else:
    view_mode = st.radio("Scan Mode", MODE_OPTS, index=0, horizontal=True,
                         label_visibility="collapsed", key="view_mode")
is_weekly = view_mode.startswith("📆")
if is_weekly and not have_weekly:
    st.warning("Weekly breakout data abhi nahi bana. `update_data.py` replace karke GitHub Actions me Update Data run karo. Tab tak Daily view dikh raha hai.")
    is_weekly = False

sb = st.sidebar
sb.header("Filters")

uni = sb.selectbox("RS Universe", UNIVERSES, index=3)
rs_min = sb.slider("3M RS Rating (min)", 1, 99, 80)

sb.subheader("🏭 Sector RS (3M)")
sec_on = sb.checkbox("Sector RS filter on", True)
sec_bench = sb.selectbox("Sector ko kisse beat karna hai",
                         ["Nifty 500", "Nifty Total Market", "Nifty 100", "Nifty 50"], index=0)
sec_method = sb.selectbox("Index ka return kaise nikale", ["Equal-weight average", "Median"])
sec_top_lbl = sb.selectbox("Kitne top sectors se stocks lene hain", list(TOP_OPTS.keys()), index=2)
sec_min_n = sb.slider("Index me kam se kam valid stocks", 3, 15, 5)

sb.subheader("RS Trend (Rising / Declining)")
cmp_label = sb.selectbox("Compare RS with", list(CMP.keys()))
rs_trend = sb.selectbox("RS Trend filter", ["All", "Rising", "Declining"])
rs_thr = sb.slider("Rising / Declining = RS change of at least (points)", 1, 30, 5)

sb.subheader("📈 Weinstein RS Line (Mansfield)")
wein_mode = sb.selectbox(
    "RS line filter",
    ["Off",
     "RS line zero ke upar (MRS > 0)",
     "Fresh cross: zero ke neeche se upar",
     "RS line uptrend (MRS > 0 aur badh raha)",
     "Avoid: RS line downtrend (MRS gir raha)",
     "Killer: Breakout + Fresh RS cross",
     "Look out below: naya 20D low + MRS < 0"],
    index=0,
)
wein_weeks = sb.slider("Fresh cross: pichle kitne hafte me", 1, 13, 4)

sb.subheader("📊 Stage Analysis (200 DMA slope)")
stage_sel = sb.multiselect("Stage chuno (khaali = filter off)", STAGES, default=[])
stage_flat = sb.slider("200DMA 'flat' = 20 din ka badlav ±% ke andar", 0.2, 2.0, 0.5, 0.1)
stage_weak_n = sb.slider("Stage 2 'weakening' = kam se kam kitne warning", 1, 4, 2)

sb.subheader("RSI")
rsi_d = sb.slider("RSI Daily", 0, 100, (0, 100))
rsi_w = sb.slider("RSI Weekly", 0, 100, (0, 100))
rsi_m = sb.slider("RSI Monthly", 0, 100, (0, 100))
dist_52w = sb.slider(
    "52W High se doori (%)", -100, 0, (-100, 0), 1,
    help="0% = 52W High par. Jaise (-10, 0) = 10% ke andar; (-25, 0) = 25% ke andar.",
)

sb.subheader("Price above EMA")
ema_sel = {}
for tf, name in [("D", "Daily"), ("W", "Weekly"), ("M", "Monthly")]:
    ema_sel[tf] = sb.multiselect(f"{name} EMA", EMA_PERIODS[tf], default=[])

sb.subheader("20 Day High Breakout")
bo_mode = sb.selectbox(
    "Setup",
    ["All", "Breakout + Near", "Only Breakout", "Only Near"],
)
bo_dist = sb.slider("Near = max distance to 20D high (%)", 1, 20, 5)
low_on = sb.checkbox("Pehle 20D low bana ho (look back)", False)
low_days = sb.slider("20D low kitne din ke andar bana (max)", 1, 60, 10)

sb.subheader("📆 Weekly Breakout (Completed Week)")
w_lb_lbl = sb.selectbox("Weekly High Lookback", list(W_LB_OPTS.keys()), index=0)
w_lb_num = W_LB_OPTS[w_lb_lbl]
w_bo_mode = sb.selectbox("Weekly Setup", ["All", "Breakout + Near", "Only Breakout", "Only Near"], index=0)
w_bo_dist = sb.slider("Weekly Near = max distance to high (%)", 1, 20, 5)
w_vol_min = sb.slider("Breakout Volume / 20W avg (min x)", 0.0, 10.0, 1.5, 0.1)
w_body_min = sb.slider("Weekly candle body (> % bullish)", 0, 100, 60, 5)
w_strict_bo = sb.checkbox("Weekly Breakout me Vol & Body rule lagao", True)
w_filter_daily = sb.checkbox("Daily view me bhi Weekly filter lagao", False)

sb.subheader("🎯 Entry Setups (High Volume ke baad)")
setup_mode = sb.selectbox(
    "Setup filter",
    ["Off", "HV Base Breakout", "HV Pullback (20/50 DMA support)", "Dono mein se koi"],
    index=0,
)
hv_min = sb.slider("HV bar: volume kam se kam kitne x (20D avg se)", 2.0, 10.0, 3.0, 0.5)
rr = sb.selectbox("Target R:R", [1.5, 2.0, 3.0], index=1)
max_risk = sb.slider("Max risk % (entry se SL tak)", 3, 25, 15)
hv_age = sb.slider("HV bar max kitne din purani", 5, 40, 30)
hv_body = sb.slider("HV bar ki body kam se kam % (day range ka)", 0, 100, 60, 5)
hv_peak = sb.checkbox("HV bar = pichle 40 din ka sabse bada volume bar", True)
sb.caption("HV Base Breakout")
hvb_status_lbl = sb.selectbox("Base status", ["Breakout + Near", "Only Breakout", "Only Near"])
hvb_days = sb.slider("Base kitne din ki (min, max)", 3, 30, (3, 25))
hvb_depth = sb.slider("Base ki max depth %", 3, 25, 15)
hvb_near = sb.slider("Near = entry se max kitna door %", 0.5, 8.0, 3.0, 0.5)
sb.caption("HV Pullback")
pb_ma = sb.multiselect("Support MA", ["20DMA", "50DMA"], default=["20DMA", "50DMA"])
pb_touch = sb.slider("Low MA se max kitna upar tak (touch %)", 0.5, 3.0, 1.5, 0.5)
pb_depth = sb.slider("Pullback min depth % (HV ke baad ke high se)", 0, 15, 3)
pb_bull = sb.checkbox("Support candle bullish ho (close > open)", False)
sq_on = sb.checkbox("20/50 DMA squeeze filter (pullback ke liye)", False)
sq_max = sb.slider("Squeeze: 20 aur 50 DMA ka gap max %", 0.5, 10.0, 3.0, 0.5)
sq_narrow = sb.checkbox("Gap pichle 10 din se kam ho raha ho (narrowing)", False)

sb.subheader("Volume")
vol_min = sb.number_input("Volume / 20D avg (min x)", 0.0, 50.0, 0.0, 0.1)

sb.subheader("Market Cap (Cr)")
mc1, mc2 = sb.columns(2)
mcap_min = mc1.number_input("Min", 0, 10_000_000, 0, 500)
mcap_max = mc2.number_input("Max", 0, 10_000_000, 10_000_000, 500)

sb.subheader("Price (₹)")
p1, p2 = sb.columns(2)
price_min = p1.number_input("Min ", 0, 1_000_000, 0, 50)
price_max = p2.number_input("Max ", 0, 1_000_000, 1_000_000, 50)

sb.subheader("Liquidity")
turn_min = sb.number_input("Min avg turnover (Cr/day)", 0.0, 100000.0, 0.0, 0.5)

series_sel = []
if "Series" in df.columns:
    sb.subheader("NSE Series")
    series_all = sorted(df["Series"].dropna().unique().tolist())
    series_sel = sb.multiselect(
        "EQ = normal, BE = trade-to-trade, SM/ST = SME",
        series_all,
        default=series_all,
    )

rs_col = f"RS_{uni}"
prev_col = f"RS_{uni}{CMP[cmp_label]}"
has_prev = prev_col in df.columns

sec_tbl, sec_skipped, sel_names, sect_of, best_rank, smap = None, [], [], None, None, None
sector_of, prim_index = {}, {}
try:
    smap = load_sector_map()
    sector_of, prim_index = primary_sector(smap)
except FileNotFoundError:
    if sec_on:
        st.warning("sector_map.csv repo me nahi mili. Use upload karo. Tab tak sector filter band hai.")
    sec_on = False
if smap is not None:
    sec_tbl, sec_skipped = sector_table(df, smap, sec_bench, sec_method, sec_min_n)
    beating = sec_tbl[sec_tbl["Excess pp"] > 0] if len(sec_tbl) else sec_tbl
    sel_names = beating.head(TOP_OPTS[sec_top_lbl])["Index"].tolist() if (sec_on and len(beating)) else []
    rank_of = {n: i + 1 for i, n in enumerate(sel_names)}
    ssel = smap[smap["Index"].isin(sel_names)].copy()
    ssel["rank"] = ssel["Index"].map(rank_of)
    ssel = ssel.sort_values("rank")
    sect_of = ssel.groupby("Symbol")["Index"].apply(lambda s: " | ".join(s))
    best_rank = ssel.groupby("Symbol")["rank"].min()

f = df.copy()
if rs_min > 1:
    f = f[f[rs_col] >= rs_min]
f = f.copy()

if sec_on:
    f = f[f["Stock"].isin(sect_of.index)].copy()
    f["Beating Indices"] = f["Stock"].map(sect_of)
    f["Index Rank"] = f["Stock"].map(best_rank)

if has_prev:
    f["RS Chg"] = (f[rs_col] - f[prev_col]).round(0)
    f["RS Trend"] = np.where(
        f["RS Chg"].isna(), "-",
        np.where(f["RS Chg"] >= rs_thr, "📈 Rising",
                 np.where(f["RS Chg"] <= -rs_thr, "📉 Declining", "➡️ Flat")),
    )
    if rs_trend == "Rising":
        f = f[f["RS Chg"] >= rs_thr]
    elif rs_trend == "Declining":
        f = f[f["RS Chg"] <= -rs_thr]
elif rs_trend != "All":
    st.warning("RS trend data abhi nahi bana. GitHub Actions me Update Data dobara run karo.")

if rsi_d != (0, 100):
    f = f[f["RSI_D"].between(*rsi_d)]
if rsi_w != (0, 100):
    f = f[f["RSI_W"].between(*rsi_w)]
if rsi_m != (0, 100):
    f = f[f["RSI_M"].between(*rsi_m)]

if dist_52w != (-100, 0):
    if "From_52WH" in df.columns and df["From_52WH"].notna().any():
        f = f[f["From_52WH"].notna() & f["From_52WH"].between(*dist_52w)]
    else:
        st.warning("52W High data abhi `data.csv` me nahi hai, isliye 52W High filter off hai.")

for tf, periods in ema_sel.items():
    for p in periods:
        f = f[f[f"EMA{p}_{tf}"] > 0]

if "Brk" in f.columns:
    is_brk = f["Brk"] == 1
    is_near = (~is_brk) & (f["DistBO"] <= bo_dist)
    if bo_mode == "Only Breakout":
        f = f[is_brk]
    elif bo_mode == "Only Near":
        f = f[is_near]
    elif bo_mode == "Breakout + Near":
        f = f[is_brk | is_near]
elif bo_mode != "All":
    st.warning("Breakout data abhi nahi bana. GitHub Actions me Update Data dobara run karo.")

if low_on:
    if "DaysSinceLow" in f.columns:
        f = f[f["DaysSinceLow"] <= low_days]
    else:
        st.warning("20D low data abhi nahi bana. GitHub Actions me Update Data dobara run karo.")

if wein_mode != "Off":
    if "MRS" not in f.columns:
        st.warning("RS line (MRS) data abhi nahi bana. GitHub Actions me Update Data dobara run karo.")
    else:
        fresh = (f["MRS_WeeksPos"] >= 1) & (f["MRS_WeeksPos"] <= wein_weeks)
        if wein_mode.startswith("RS line zero"):
            f = f[f["MRS"] > 0]
        elif wein_mode.startswith("Fresh"):
            f = f[fresh]
        elif wein_mode.startswith("RS line uptrend"):
            f = f[(f["MRS"] > 0) & (f["MRS_Chg4"] > 0)]
        elif wein_mode.startswith("Avoid"):
            f = f[~(f["MRS_Chg4"] < 0)]
        elif wein_mode.startswith("Killer"):
            brk_now = (f["Brk"] == 1) if "Brk" in f.columns else pd.Series(False, index=f.index)
            if "HVB_Status" in f.columns:
                brk_now = brk_now | (f["HVB_Status"] == "Breakout")
            f = f[brk_now & fresh]
        elif wein_mode.startswith("Look out"):
            if "DaysSinceLow" in f.columns:
                f = f[(f["DaysSinceLow"] == 0) & (f["MRS"] < 0)]

if "SMA200_S20" in f.columns:
    f = add_stage(f, stage_flat, stage_weak_n)
    if stage_sel:
        f = f[f["Stage"].isin(stage_sel)]
elif stage_sel:
    st.warning("Stage data abhi nahi bana. GitHub Actions me Update Data dobara run karo.")
# ---- Weekly Breakout filter (completed week <= cutoff)
w_brk_col = f"W_Brk{w_lb_num}"
w_dist_col = f"W_DistBO{w_lb_num}"
w_prev_col = f"W_PrevHigh{w_lb_num}"
w_have_lb = have_weekly and all(c in f.columns for c in [w_brk_col, w_dist_col, w_prev_col])
if w_have_lb and (is_weekly or w_filter_daily):
    w_raw_bo = (f[w_brk_col] == 1)
    w_vol_ok = (f["W_VolRatio"] >= w_vol_min) if w_vol_min > 0 else pd.Series(True, index=f.index)
    w_body_ok = (f["W_Body"] > w_body_min) if w_body_min > 0 else pd.Series(True, index=f.index)
    w_qual_bo = w_raw_bo & w_vol_ok & w_body_ok
    w_near_ok = (~w_raw_bo) & (f[w_dist_col] <= w_bo_dist)
    w_bo_target = w_qual_bo if w_strict_bo else w_raw_bo
    if w_bo_mode == "Only Breakout":
        f = f[w_bo_target]
    elif w_bo_mode == "Only Near":
        f = f[w_near_ok]
    elif w_bo_mode == "Breakout + Near":
        f = f[w_bo_target | w_near_ok]

HVB_STATUS = {"Breakout + Near": ["Breakout", "Near"], "Only Breakout": ["Breakout"], "Only Near": ["Near"]}
hvb_f = pb_f = None
have_setup = all(c in f.columns for c in ["HVB_Status", "PB_MA", "HVB_Entry", "PB_Entry"])
if setup_mode != "Off" and not have_setup:
    st.warning("Setup data abhi nahi bana. GitHub Actions me Update Data dobara run karo.")
    setup_mode = "Off"
if have_setup:
    body_h = (f["HVB_Body"] >= hv_body) if "HVB_Body" in f.columns else True
    body_p = (f["PB_Body"] >= hv_body) if "PB_Body" in f.columns else True
    if hv_peak and "HVB_Peak" in f.columns and "PB_Peak" in f.columns:
        body_h = body_h & (f["HVB_Peak"] == 1)
        body_p = body_p & (f["PB_Peak"] == 1)
    elif hv_peak:
        st.warning("HV 'sabse bada volume bar' wala data abhi nahi bana, isliye ye filter kaam nahi kar raha. "
                   "GitHub > Actions > Update Data dobara run karo.")
    if hv_body > 0 and ("HVB_Body" not in f.columns or "PB_Body" not in f.columns):
        st.warning("HV bar body ka data abhi nahi bana, isliye body filter kaam nahi kar raha. "
                   "update_data.py replace karke GitHub Actions me Update Data dobara run karo.")
    near_ok = (f["HVB_Status"] == "Breakout") | (f["HVB_Dist"] <= hvb_near)
    hvb_ok = (f["HVB_Status"].isin(HVB_STATUS[hvb_status_lbl]) & (f["HVB_HVMult"] >= hv_min)
              & f["HVB_BaseDays"].between(*hvb_days) & (f["HVB_Depth"] <= hvb_depth)
              & (f["HVB_DaysSinceHV"] <= hv_age) & (f["HVB_Risk"] <= max_risk) & near_ok & body_h)
    sq_cols = "MA_Gap" in f.columns and "MA_Gap10" in f.columns
    if sq_on and not sq_cols:
        st.warning("20/50 DMA squeeze ka data abhi nahi bana, isliye squeeze filter kaam nahi kar raha. "
                   "update_data.py replace karke GitHub Actions me Update Data dobara run karo.")
    sq_flag = (f["MA_Gap"].abs() <= sq_max) if sq_cols else pd.Series(False, index=f.index)
    if sq_cols and sq_narrow:
        sq_flag = sq_flag & (f["MA_Gap"].abs() < f["MA_Gap10"].abs())
    sq_p = sq_flag if (sq_on and sq_cols) else True
    pb_ok = (f["PB_MA"].isin(pb_ma) & (f["PB_HVMult"] >= hv_min) & (f["PB_DaysSinceHV"] <= hv_age)
             & (f["PB_Touch"] <= pb_touch) & (f["PB_Pullback"] >= pb_depth)
             & (f["PB_Risk"] <= max_risk) & ((f["PB_Bull"] == 1) | (not pb_bull)) & body_p & sq_p)
    use_hvb = setup_mode in ("Off", "HV Base Breakout", "Dono mein se koi")
    use_pb = setup_mode in ("Off", "HV Pullback (20/50 DMA support)", "Dono mein se koi")
    hvb_f = hvb_ok if use_hvb else pd.Series(False, index=f.index)
    pb_f = pb_ok if use_pb else pd.Series(False, index=f.index)
    if setup_mode != "Off":
        keep = hvb_f | pb_f
        f = f[keep]
        hvb_f, pb_f = hvb_f.loc[f.index], pb_f.loc[f.index]

if vol_min > 0:
    f = f[f["VolRatio"] >= vol_min]

if mcap_min > 0 or mcap_max < 10_000_000:
    f = f[f["MCap(Cr)"].between(mcap_min, mcap_max)]

if turn_min > 0:
    f = f[f["Turnover(Cr)"] >= turn_min]

if series_sel:
    f = f[f["Series"].isin(series_sel)]

f = f[f["Price"].between(price_min, price_max)]
f = f.sort_values(rs_col, ascending=False).copy()

# Weekly derived display column
if w_have_lb:
    _w_raw = (f[w_brk_col] == 1)
    _w_vok = (f["W_VolRatio"] >= w_vol_min) if w_vol_min > 0 else pd.Series(True, index=f.index)
    _w_bok = (f["W_Body"] > w_body_min) if w_body_min > 0 else pd.Series(True, index=f.index)
    _w_qual = _w_raw & _w_vok & _w_bok
    _w_near = (~_w_raw) & (f[w_dist_col] <= w_bo_dist)
    f["W Setup"] = np.select(
        [_w_qual, _w_raw, _w_near],
        ["🔥 W Breakout", "⚡ High BO (weak vol/body)", "⚠️ W Near"],
        default="-",
    )

if hvb_f is not None:
    hvb_f, pb_f = hvb_f.loc[f.index], pb_f.loc[f.index]
    f["Setup Type"] = np.select(
        [hvb_f & pb_f, hvb_f & (f["HVB_Status"] == "Breakout"), hvb_f, pb_f],
        ["HV Base + Pullback", "HV Base Breakout", "HV Base Near", "HV Pullback " + f["PB_MA"].astype(str)],
        default="-")
    f["Entry"] = np.where(hvb_f, f["HVB_Entry"], np.where(pb_f, f["PB_Entry"], np.nan)).round(2)
    f["SL"] = np.where(hvb_f, f["HVB_SL"], np.where(pb_f, f["PB_SL"], np.nan)).round(2)
    f["Risk %"] = ((f["Entry"] - f["SL"]) / f["Entry"] * 100).round(1)
    f["Target"] = (f["Entry"] + rr * (f["Entry"] - f["SL"])).round(2)
    f["To Entry %"] = ((f["Entry"] / f["Price"] - 1) * 100).round(1)
    f["HV days ago"] = np.where(hvb_f, f["HVB_DaysSinceHV"], f["PB_DaysSinceHV"])
    f["HV x"] = np.where(hvb_f, f["HVB_HVMult"], f["PB_HVMult"]).round(1)
    if "HVB_Body" in f.columns and "PB_Body" in f.columns:
        f["HV body %"] = np.where(hvb_f, f["HVB_Body"], f["PB_Body"]).round(0)
    if "MA_Gap" in f.columns:
        f["20/50 gap %"] = f["MA_Gap"].round(1)
    if "HVB_HVDate" in f.columns and "PB_HVDate" in f.columns:
        f["HV date"] = np.where(hvb_f, f["HVB_HVDate"].fillna(""), f["PB_HVDate"].fillna(""))

    def _detail(r, hb, pb):
        parts = []
        if hb:
            tail = "breakout aaj" if r["HVB_Status"] == "Breakout" else f"entry se {r['HVB_Dist']:.1f}% neeche"
            hb_body = f", HV body {int(r['HVB_Body'])}%" if pd.notna(r.get("HVB_Body")) else ""
            parts.append(f"Base {int(r['HVB_BaseDays'])}d, depth {r['HVB_Depth']:.1f}%, {tail}{hb_body}")
        if pb:
            pb_body = f", HV body {int(r['PB_Body'])}%" if pd.notna(r.get("PB_Body")) else ""
            pb_gap = f", 20/50 gap {r['MA_Gap']:+.1f}%" if pd.notna(r.get("MA_Gap")) else ""
            parts.append(f"{r['PB_MA']} support, touch {r['PB_Touch']:+.1f}%, pullback {r['PB_Pullback']:.1f}%{pb_body}{pb_gap}")
        return " | ".join(parts)

    f["Setup Detail"] = [_detail(r, h, p) for (_, r), h, p in zip(f.iterrows(), hvb_f.values, pb_f.values)]

f["Sector"] = f["Stock"].map(sector_of).fillna("Unmapped")
cols = ["Stock", "Sector"] + (["Beating Indices", "Index Rank"] if sec_on else []) + (["Series"] if "Series" in f.columns else []) + ["Price"]
if w_have_lb:
    cols += ["W Setup", "W_Close", "W_Ret", w_prev_col, w_dist_col, "W_VolRatio", "W_Body", "W_Days", "W_EndDate", "W_LastTrade"]
if "Setup Type" in f.columns:
    cols += ["Setup Type", "Entry", "SL", "Risk %", "Target", "To Entry %", "HV days ago", "HV x"]
    if "HV date" in f.columns:
        cols.append("HV date")
    if "HV body %" in f.columns:
        cols.append("HV body %")
    if "20/50 gap %" in f.columns:
        cols.append("20/50 gap %")
    cols.append("Setup Detail")
if "Brk" in f.columns:
    f["Setup"] = np.where(f["Brk"] == 1, "Breakout", np.where(f["DistBO"] <= bo_dist, "Near", "-"))
    cols += ["High20D", "DistBO", "BreakLevel", "Setup"]
if "MRS" in f.columns:
    _pos = f["MRS"] > 0
    _up = f["MRS_Chg4"] > 0
    f["RS Line"] = np.select(
        [f["MRS"].isna(),
         (f["MRS_WeeksPos"] >= 1) & (f["MRS_WeeksPos"] <= wein_weeks),
         _pos & _up, _pos & ~_up, ~_pos & _up],
        ["-", "🚀 Fresh cross", "🟢 Positive, rising", "🟡 Positive, falling", "🟠 Negative, improving"],
        default="🔴 Negative, falling")
for extra in ["DaysSinceLow", "Low20D", "SwingRisk"]:
    if extra in f.columns:
        cols.append(extra)
if "Stage" in f.columns:
    cols += ["Stage", "Stage Warnings", "SMA200_S20"]
cols += [rs_col]
if "From_52WH" in f.columns:
    cols += ["From_52WH"]
if "MRS" in f.columns:
    cols += ["RS Line", "MRS", "MRS_Chg4", "MRS_WeeksPos"]
    if "MRS_NewHigh" in f.columns:
        f["RS 52W High"] = np.where(f["MRS_NewHigh"] == 1, "✅", "")
        cols += ["RS 52W High"]
if has_prev:
    cols += [prev_col, "RS Chg", "RS Trend"]
cols += ["MCap(Cr)", "Turnover(Cr)", "VolRatio", "RSI_D", "RSI_W", "RSI_M"]
cols += [f"EMA{p}_{tf}" for tf, ps in EMA_PERIODS.items() for p in ps]

rename = {
    rs_col: "RS 3M", "VolRatio": "Vol x", "DistBO": "Dist to 20D High %", "BreakLevel": "Prev 20D High",
    "SMA200_S20": "200DMA slope 20d %", "MRS": "MRS %", "MRS_Chg4": "MRS 4W chg", "MRS_WeeksPos": "Weeks above 0",
    "DaysSinceLow": "Days since 20D Low", "Low20D": "20D Low (SL)", "SwingRisk": "Risk to 20D Low %",
    "W_Close": "W Close", "W_Ret": "W Chg %", w_prev_col: f"Prev {w_lb_num}W High",
    w_dist_col: f"To {w_lb_num}W High %", "W_VolRatio": "W Vol x (20W)", "W_Body": "W Body %",
    "W_Days": "W Days", "W_EndDate": "W End", "W_LastTrade": "W Last Day",
    "From_52WH": "52W High %",
}
if has_prev:
    rename[prev_col] = "RS Prev"
show = f[cols].rename(columns=rename)
show["Vol x"] = show["Vol x"].round(2)
show["MCap(Cr)"] = show["MCap(Cr)"].round(0)
show["Turnover(Cr)"] = show["Turnover(Cr)"].round(2)

# ======================= VISUAL OUTPUT =======================
core_groups = set(smap.loc[smap["Core"] == 1, "Group"]) if smap is not None else set()


def sector_groups(fx):
    if not len(fx):
        return pd.DataFrame(), pd.DataFrame(), 0
    gg = fx.groupby("Sector").agg(Stocks=("Stock", "count"), AvgRS=(rs_col, "mean"), Avg3M=("Ret3M", "mean"),
                                  Top=("Stock", lambda s: ", ".join(list(s)[:6])))
    gg["Share %"] = (gg["Stocks"] / len(fx) * 100).round(0)
    gg = gg.sort_values(["Stocks", "AvgRS"], ascending=[False, False])
    return gg, gg[gg.index.isin(core_groups)], int(gg.loc[~gg.index.isin(core_groups), "Stocks"].sum())


n_f = len(f)
g, known, n_other = sector_groups(f)

# ---- quick view masks (cards isi list se count karte hain)
qmask = {}
if n_f:
    if is_weekly and w_have_lb:
        _w_raw = (f[w_brk_col] == 1)
        _w_vok = (f["W_VolRatio"] >= w_vol_min) if w_vol_min > 0 else pd.Series(True, index=f.index)
        _w_bok = (f["W_Body"] > w_body_min) if w_body_min > 0 else pd.Series(True, index=f.index)
        qmask["w_breakout"] = _w_raw & _w_vok & _w_bok
        qmask["w_all_bo"] = _w_raw
        qmask["w_near"] = (~_w_raw) & (f[w_dist_col] <= w_bo_dist)
    else:
        if "Brk" in f.columns:
            brk_now = (f["Brk"] == 1)
            if "HVB_Status" in f.columns:
                brk_now = brk_now | (f["HVB_Status"] == "Breakout")
            qmask["breakout"] = brk_now
        if pb_f is not None:
            qmask["pullback"] = pb_f
            if "MA_Gap" in f.columns and "MA_Gap10" in f.columns:
                _sq = f["MA_Gap"].abs() <= sq_max
                if sq_narrow:
                    _sq = _sq & (f["MA_Gap"].abs() < f["MA_Gap10"].abs())
                qmask["squeeze"] = pb_f & _sq
        if w_have_lb:
            _w_raw = (f[w_brk_col] == 1)
            _w_vok = (f["W_VolRatio"] >= w_vol_min) if w_vol_min > 0 else pd.Series(True, index=f.index)
            _w_bok = (f["W_Body"] > w_body_min) if w_body_min > 0 else pd.Series(True, index=f.index)
            qmask["w_breakout"] = _w_raw & _w_vok & _w_bok
    if "RS Line" in f.columns:
        qmask["fresh"] = (f["RS Line"] == "🚀 Fresh cross")
    if "Stage" in f.columns:
        qmask["stage2"] = (f["Stage"] == "2 Advancing")
        qmask["weak"] = (f["Stage"] == "2 Weakening")

# ---- KPI cards
kp = [("Stocks mile", n_f, f"{len(df)} me se", "#00d4aa")]
if len(known):
    lead = known.iloc[0]
    kp.append(("Top sector", known.index[0].split(" (")[0][:22], f"{int(lead['Stocks'])} stocks · {int(lead['Share %'])}%", "#4cc9f0"))
if is_weekly and w_have_lb:
    kp.append(("W Breakout", int(qmask["w_breakout"].sum()),
               f"{w_lb_num}W · Vol ≥{w_vol_min:.1f}x · Body >{w_body_min}%", "#ff9f43"))
    kp.append(("W Near / All BO", int(qmask["w_near"].sum()),
               f"{int(qmask['w_all_bo'].sum())} total {w_lb_num}W high BO", "#f472b6"))
else:
    if "breakout" in qmask:
        kp.append(("Breakout", int(qmask["breakout"].sum()), "20D high / HV base", "#ff9f43"))
    if "pullback" in qmask:
        kp.append(("Pullback", int(qmask["pullback"].sum()), "HV ke baad 20/50 DMA support", "#f472b6"))
if "fresh" in qmask:
    kp.append(("RS fresh cross", int(qmask["fresh"].sum()), f"pichle {wein_weeks} hafte", "#a78bfa"))
if "stage2" in qmask:
    kp.append(("Stage 2", int(qmask["stage2"].sum()), f"{int(qmask['weak'].sum())} weakening", "#34d399"))
kpi_cards(kp)

# ---- Quick view pills
QV_LABEL = {
    "breakout": "🔥 Breakout", "pullback": "🔄 Pullback", "squeeze": "🗜 Squeeze",
    "w_breakout": f"📆 W BO ({w_lb_num}W)", "w_all_bo": "⚡ All W High BO", "w_near": "⚠️ W Near",
    "fresh": "🚀 RS fresh cross", "stage2": "🟢 Stage 2", "weak": "🟠 Weakening",
}
qv_order = (["w_breakout", "w_all_bo", "w_near", "fresh", "stage2", "weak"]
            if is_weekly else ["breakout", "pullback", "squeeze", "fresh", "stage2", "weak", "w_breakout"])
qv_opts = ["all"] + [k for k in qv_order if k in qmask]


def _qv_fmt(k):
    return "Sab" if k == "all" else f"{QV_LABEL[k]} ({int(qmask[k].sum())})"


qv = "all"
qv_key = "qv_w" if is_weekly else "qv_d"
if len(qv_opts) > 1:
    if hasattr(st, "pills"):
        qv = st.pills("Quick view", qv_opts, format_func=_qv_fmt, selection_mode="single",
                      default="all", key=qv_key, label_visibility="collapsed")
    else:
        qv = st.radio("Quick view", qv_opts, format_func=_qv_fmt, horizontal=True, key=qv_key,
                      label_visibility="collapsed")
    qv = qv or "all"
if qv != "all" and qv in qmask:
    f = f[qmask[qv]]
    show = show.loc[f.index]
    n_f = len(f)
    g, known, n_other = sector_groups(f)

if sec_on:
    if sel_names:
        st.markdown('<div class="chips">' + "".join(f'<span class="chip">★ {n.replace("NIFTY ", "").title()}</span>' for n in sel_names)
                    + "</div>", unsafe_allow_html=True)
    elif sec_tbl is not None:
        st.warning(f"Abhi koi bhi index {sec_bench} ko 3M me beat nahi kar raha, isliye sector filter se koi stock nahi aayega.")

if is_weekly and w_cutoff_lbl:
    st.caption(f"📆 Completed Week Data: **Week Ending {w_cutoff_lbl}** (incomplete current week excluded; Daily view live/EOD chalta rehta hai).")

if not PLOTLY_OK:
    st.warning("Charts ke liye requirements.txt me `plotly` line add karo, phir app Reboot karo.")

t_stk, t_sec, t_map = st.tabs(["📋 Stocks", "🏭 Sectors", "🎯 Map"])
# ---------------- Stocks tab ----------------
with t_stk:
    if n_f == 0:
        st.info("Koi stock nahi mila. Sidebar ke filters thode dheele karo.")
    else:
        full_view = st.checkbox("Sab columns dikhao", False)
        vis = show.copy()
        if is_weekly and "W_Spark" in f.columns:
            vis.insert(1, "26W", f["W_Spark"].map(parse_spark).values)
        elif "Spark" in f.columns:
            vis.insert(1, "60D", f["Spark"].map(parse_spark).values)
        if "Stage" in vis.columns:
            vis["Stage"] = vis["Stage"].map(STAGE_BADGE).fillna(vis["Stage"])
        if "Setup" in vis.columns:
            vis["Setup"] = vis["Setup"].map({"Breakout": "🔥 Breakout", "Near": "⚠️ Near"}).fillna("")

        if is_weekly and w_have_lb:
            focus = ["Stock", "26W", "W Close", "W Chg %", "W Setup", f"Prev {w_lb_num}W High",
                     f"To {w_lb_num}W High %", "W Vol x (20W)", "W Body %", "W Days", "W End", "52W High %", "RS 3M", "Stage", "RS Line", "Sector"]
        else:
            focus = ["Stock", "60D", "Price", "52W High %", "RS 3M", "RS Trend", "Stage", "RS Line", "Setup", "Dist to 20D High %", "Vol x", "Sector"]
            if "Setup Type" in vis.columns and (setup_mode != "Off" or qv in ("pullback", "squeeze")):
                focus = ["Stock", "60D", "Price", "52W High %", "Setup Type", "HV date", "HV body %", "20/50 gap %", "Entry", "SL", "Target", "Risk %", "RS 3M", "Stage", "RS Line", "Sector"]
            elif qv == "breakout":
                focus = ["Stock", "60D", "Price", "52W High %", "Setup", "Prev 20D High", "Dist to 20D High %", "Vol x", "Setup Type",
                         "Entry", "SL", "Target", "HV body %", "RS 3M", "Stage", "RS Line", "Sector"]
            elif qv == "w_breakout" and w_have_lb:
                focus = ["Stock", "60D", "Price", "52W High %", "W Setup", f"Prev {w_lb_num}W High", "W Vol x (20W)",
                         "W Body %", "W End", "RS 3M", "Stage", "RS Line", "Sector"]

        view = vis if full_view else vis[[c for c in focus if c in vis.columns]]
        cc = st.column_config
        cfg = {}
        if "60D" in view.columns:
            cfg["60D"] = cc.LineChartColumn("60D", width="small")
        if "26W" in view.columns:
            cfg["26W"] = cc.LineChartColumn("26W", width="small")
        if "RS 3M" in view.columns:
            cfg["RS 3M"] = cc.ProgressColumn("RS", min_value=0, max_value=100, format="%d")
        if "Price" in view.columns:
            cfg["Price"] = cc.NumberColumn("Price ₹", format="%.1f")
        if "W Close" in view.columns:
            cfg["W Close"] = cc.NumberColumn("W Close ₹", format="%.1f")
        if "W Chg %" in view.columns:
            cfg["W Chg %"] = cc.NumberColumn("W Chg %", format="%.1f")
        if "W Vol x (20W)" in view.columns:
            cfg["W Vol x (20W)"] = cc.NumberColumn("W Vol (20W)", format="%.2fx")
        if "W Body %" in view.columns:
            cfg["W Body %"] = cc.NumberColumn("W Body %", format="%.1f")
        if "Dist to 20D High %" in view.columns:
            cfg["Dist to 20D High %"] = cc.NumberColumn("To 20D high %", format="%.1f")
        if f"To {w_lb_num}W High %" in view.columns:
            cfg[f"To {w_lb_num}W High %"] = cc.NumberColumn(f"To {w_lb_num}W high %", format="%.1f")
        if "Vol x" in view.columns:
            cfg["Vol x"] = cc.NumberColumn("Vol", format="%.1fx")
        for _c in ("Entry", "SL", "Target", "Prev 20D High", f"Prev {w_lb_num}W High"):
            if _c in view.columns:
                cfg[_c] = cc.NumberColumn(_c, format="%.1f")
        if "20/50 gap %" in view.columns:
            cfg["20/50 gap %"] = cc.NumberColumn("20/50 gap %", format="%.1f")
        if "Risk %" in view.columns:
            cfg["Risk %"] = cc.NumberColumn("Risk %", format="%.1f")
        if "52W High %" in view.columns:
            cfg["52W High %"] = cc.NumberColumn("52W High %", format="%.1f")
        sel_row = None
        tbl_key = "stk_tbl_w" if is_weekly else "stk_tbl_d"
        try:
            ev = st.dataframe(view, use_container_width=True, hide_index=True, height=480, column_config=cfg,
                              on_select="rerun", selection_mode="single-row", key=tbl_key)
            rows_ = getattr(getattr(ev, "selection", None), "rows", None) or []
            if rows_ and rows_[0] < len(view):
                sel_row = view.iloc[rows_[0]]["Stock"]
        except TypeError:
            st.dataframe(view, use_container_width=True, hide_index=True, height=480, column_config=cfg)
        csv_name = f"scan_weekly_{w_cutoff_lbl}.csv" if (is_weekly and w_cutoff_lbl) else "scan.csv"
        st.download_button("⬇️ CSV", show.to_csv(index=False), csv_name)

        # ---- stock chart
        syms = f["Stock"].tolist()
        if sel_row in syms and st.session_state.get("_last_sel") != sel_row:
            st.session_state["chart_pick"] = sel_row
            st.session_state["_last_sel"] = sel_row
        if st.session_state.get("chart_pick") not in syms:
            st.session_state["chart_pick"] = syms[0]
        c_p1, c_p2 = st.columns([3, 1])
        pick = c_p1.selectbox("📈 Chart dekho", syms, key="chart_pick")
        chart_tf = c_p2.radio("Chart TF", ["Daily", "Weekly"],
                              index=(1 if is_weekly else 0), horizontal=True,
                              key=f"ctf_{'w' if is_weekly else 'd'}")
        if PLOTLY_OK:
            r_ = f[f["Stock"] == pick].iloc[0]
            if chart_tf == "Weekly" and w_have_lb:
                _wend = r_.get("W_EndDate")
                tags = [f"W Close ₹{r_['W_Close']:,.1f}" if pd.notna(r_.get("W_Close")) else "",
                        f"W Vol {r_['W_VolRatio']:.2f}x" if pd.notna(r_.get("W_VolRatio")) else "",
                        f"Body {r_['W_Body']:+.1f}%" if pd.notna(r_.get("W_Body")) else "",
                        f"Wk {_wend}" if isinstance(_wend, str) and _wend else "",
                        f"RS {int(r_[rs_col])}" if pd.notna(r_[rs_col]) else "",
                        r_.get("W Setup", ""), r_.get("Sector", "")]
            else:
                tags = [f"₹{r_['Price']:,.1f}", f"RS {int(r_[rs_col])}" if pd.notna(r_[rs_col]) else "", r_.get("Sector", "")]
                if "Stage" in f.columns:
                    tags.append(STAGE_BADGE.get(r_["Stage"], r_["Stage"]))
                if "RS Line" in f.columns:
                    tags.append(r_["RS Line"])
                if "Setup Type" in f.columns and isinstance(r_.get("Setup Type"), str) and r_.get("Setup Type") != "-":
                    tags.append(r_["Setup Type"])
            if pd.notna(r_.get("From_52WH")):
                tags.append(f"52WH {r_['From_52WH']:.1f}%")
            st.markdown(f'<div class="stock-head"><span class="name">{pick}</span>'
                        + "".join(f'<span class="tag">{t}</span>' for t in tags if t and t != "-") + "</div>", unsafe_allow_html=True)
            ohlc = get_ohlc(pick)
            if ohlc is None or len(ohlc) < 30:
                st.info("Is stock ka chart data Yahoo se nahi aaya.")
            else:
                try:
                    if chart_tf == "Weekly" and w_have_lb:
                        wfig = fig_stock_weekly(ohlc, r_, w_lb_num)
                        if wfig is not None:
                            st.plotly_chart(wfig, use_container_width=True, config={"displayModeBar": False})
                        else:
                            st.info("Weekly chart ke liye kam candles hain.")
                    else:
                        st.plotly_chart(fig_stock(ohlc, r_), use_container_width=True, config={"displayModeBar": False})
                except Exception as e:
                    st.caption(f"Chart nahi bana: {e}")

# ---------------- Sectors tab ----------------
with t_sec:
    if sec_tbl is None or not len(sec_tbl):
        st.info("sector_map.csv repo me upload karo, tab sector chart dikhega.")
    elif PLOTLY_OK:
        st.markdown(f"**Sector RS (3M) vs {sec_bench}**  · ★ pila border = select hue")
        try:
            st.plotly_chart(fig_sector_bars(sec_tbl, sel_names, sec_bench), use_container_width=True,
                            config={"displayModeBar": False})
        except Exception as e:
            st.caption(f"Chart nahi bana: {e}")
    if PLOTLY_OK and len(known):
        st.markdown("**Is list ke stocks kis sector se (size = stocks, rang = avg RS)**")
        try:
            st.plotly_chart(fig_treemap(known), use_container_width=True, config={"displayModeBar": False})
        except Exception as e:
            st.caption(f"Chart nahi bana: {e}")
    if n_other:
        st.caption(f"{n_other} stocks ka asli sector pata nahi (thematic ya map me nahi), upar ke ranking me nahi gine.")
    if len(g):
        with st.expander("Sector-wise table"):
            bt = g.reset_index()[["Sector", "Stocks", "Share %", "AvgRS", "Avg3M", "Top"]].rename(
                columns={"AvgRS": "Avg RS", "Avg3M": "Avg 3M %", "Top": "Top stocks (RS ke order me)"})
            bt["Avg RS"] = bt["Avg RS"].round(0)
            bt["Avg 3M %"] = bt["Avg 3M %"].round(1)
            st.dataframe(bt, use_container_width=True, hide_index=True)
    if sec_tbl is not None and len(sec_tbl):
        with st.expander("Sector RS table"):
            t_ = sec_tbl.copy()
            beat_rank = {n: i + 1 for i, n in enumerate(sec_tbl.loc[sec_tbl["Excess pp"] > 0, "Index"])}
            t_.insert(0, "Rank", t_["Index"].map(beat_rank).fillna("-"))
            t_["Selected"] = t_["Index"].apply(lambda n: "✅" if n in sel_names else "")
            st.dataframe(t_, use_container_width=True, hide_index=True)
            if sec_skipped:
                st.caption("Valid stocks kam hone se chhoote indices: " + ", ".join(sec_skipped))

# ---------------- Map tab ----------------
with t_map:
    if n_f == 0 or not PLOTLY_OK:
        st.info("Map ke liye stocks aur plotly chahiye.")
    else:
        if is_weekly and w_have_lb and w_dist_col in f.columns:
            st.markdown(f"**RS vs {w_lb_num}W high se doori (Completed Week)** · bada bubble = zyada weekly volume")
            try:
                st.plotly_chart(
                    fig_scatter(f, rs_col, y_col=w_dist_col, size_col="W_VolRatio",
                                y_title=f"{w_lb_num}W high se doori % (upar = breakout zone)",
                                hline_lbl=f"{w_lb_num}W high"),
                    use_container_width=True, config={"displayModeBar": False})
            except Exception as e:
                st.caption(f"Chart nahi bana: {e}")
        elif "DistBO" in f.columns:
            st.markdown("**RS vs 20D high se doori** · bada bubble = zyada volume")
            try:
                st.plotly_chart(fig_scatter(f, rs_col), use_container_width=True, config={"displayModeBar": False})
            except Exception as e:
                st.caption(f"Chart nahi bana: {e}")
        if "Stage" in f.columns:
            st.markdown("**Stage mix**")
            try:
                st.plotly_chart(fig_stage_donut(f["Stage"].value_counts()), use_container_width=True,
                                config={"displayModeBar": False})
            except Exception as e:
                st.caption(f"Chart nahi bana: {e}")

# ---------------- Samjho (sab explanation yahin) ----------------
with st.expander("ℹ️ Columns ka matlab"):
    st.markdown(
        "- **RS** = 3M return ki ranking (1-99) chune hue universe me. **RS Chg** = pehle se badlav.\n"
        "- **Sector RS** = index ke stocks ka 3M return minus benchmark. Pila border = select hue sectors.\n"
        "- **Stage** (200 DMA ke slope se): 1 Base, 1 Late, 2 Advancing, 2 Weakening, 3 Top, 4 Decline.\n"
        "- **RS Line / MRS** = stock/index ratio apne 52 hafte ke average se. 0 se upar = index se behtar.\n"
        "- **To 20D high %** = price 20D high se kitna neeche (minus = upar).\n"
        "- **52W High %** = price apne 52W high se kitna % neeche hai (`0.0` = 52W high par). Exact `Dist_52WH` na hone par `W_PrevHigh52` aur `Price` se approximate niklta hai.\n"
        "- **Weekly Breakout (Completed Week)** = Mon-Thu ya Fri close se pehle pichle completed Friday week ka data; Fri post-close / Sat-Sun ko naya week update hota hai. **W Vol x (20W)** = weekly volume / pichle 20 completed hafton ka avg volume. **W Body %** = `(Close - Open) / (High - Low) × 100` (bullish > 60%).\n"
        "- **Setup**: HV Base Breakout (Entry = base high, SL = base low) ya HV Pullback (Entry = close, SL = swing low). Target = Entry + R:R x risk.\n"
        "- Market cap sirf top 1500 liquid stocks ka hai. 3 mahine se nayi listing ka RS nahi banta."
    )
    if "MRS_Bench" in df.columns and df["MRS_Bench"].notna().any():
        st.caption(f"RS line benchmark: {df['MRS_Bench'].dropna().iloc[0]}")

with st.expander("🔎 Kisi stock ke saare indices dekho"):
    q = st.text_input("Stock symbol (jaise RELIANCE)", "").strip().upper()
    if q and smap is not None:
        r_ = smap[smap["Symbol"] == q]
        if r_.empty:
            st.write("Ye stock sector_map me nahi mila.")
        else:
            st.write(f"**Primary sector:** {sector_of.get(q, '-')} (index: {prim_index.get(q, '-')})")
            st.write("**Saare indices:** " + ", ".join(sorted(r_["Index"])))
