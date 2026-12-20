import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    PLOTLY_OK = True
except Exception:
    PLOTLY_OK = False

st.set_page_config(page_title="Sector & Index Scanner", layout="wide")

UP, DOWN = "#00d4aa", "#ff5c7a"
RET_COLS = ["1D", "1W", "1M", "3M", "6M", "1Y"]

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
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:4px 0 14px; }
.kpi { background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.08); border-left:4px solid var(--accent);
       border-radius:14px; padding:12px 14px; }
.kpi-l { font-size:.7rem; text-transform:uppercase; letter-spacing:.09em; color:#8fa3c7; }
.kpi-v { font-size:1.35rem; font-weight:800; color:#fff; line-height:1.2; margin-top:2px; }
.kpi-s { font-size:.74rem; color:#9fb0d0; margin-top:2px; }
button[data-baseweb="tab"] { font-weight:700; }
</style>
"""


@st.cache_data(ttl=300)
def load_indices():
    idx_df = pd.read_csv("indices.csv")
    try:
        with open("updated.txt") as fh:
            upd = fh.read().strip()
    except Exception:
        upd = "unknown"
    return idx_df, upd


@st.cache_data(ttl=300)
def load_constituents():
    d = pd.read_csv("data.csv")
    m = pd.read_csv("sector_map.csv")
    m["Symbol"] = m["Symbol"].astype(str).str.strip()
    m["Index"] = m["Index"].astype(str).str.strip()
    return d, m


def parse_spark(x):
    if not isinstance(x, str) or not x:
        return None
    try:
        return [float(v) for v in x.split()]
    except ValueError:
        return None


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


def kpi_cards(items):
    html = '<div class="kpi-grid">' + "".join(
        f'<div class="kpi" style="--accent:{c}"><div class="kpi-l">{l}</div>'
        f'<div class="kpi-v">{v}</div><div class="kpi-s">{s}</div></div>' for l, v, s, c in items) + "</div>"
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
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=8, r=8, t=30, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(size=12))
    return fig


st.markdown(CSS, unsafe_allow_html=True)
try:
    raw, updated = load_indices()
except FileNotFoundError:
    st.markdown('<div class="hero"><div><div class="hero-t">🧭 Market Scenario & Index Scanner</div>'
                '<div class="hero-s">All NSE Indices · Closing Basis</div></div></div>', unsafe_allow_html=True)
    st.warning("`indices.csv` abhi nahi bani. Pehle `update_indices.py` aur updated `Update.yml` commit karke "
               "GitHub → Actions → **Update Data** run karein.")
    st.stop()

if raw.empty:
    st.warning("`indices.csv` khaali hai. GitHub Actions log check karein.")
    st.stop()

vix_row = raw[raw["Category"] == "Volatility"] if "Category" in raw.columns else pd.DataFrame()
df = raw[raw["Category"] != "Volatility"].copy() if "Category" in raw.columns else raw.copy()
df["DMA Status"] = df.apply(dma_badge, axis=1)
df["Trend"] = df.apply(mom_quadrant, axis=1)

close_dt = ""
if "Date" in df.columns:
    _dts = pd.to_datetime(df["Date"], format="%d-%b-%y", errors="coerce").dropna()
    if len(_dts):
        close_dt = _dts.max().strftime("%d-%b-%y")

_vix_pill = ""
if not vix_row.empty and pd.notna(vix_row.iloc[0].get("Close")):
    vr = vix_row.iloc[0]
    _vchg = f" ({vr['1D']:+.1f}%)" if pd.notna(vr.get("1D")) else ""
    _vix_pill = f'<span class="pill">⚡ VIX: {vr["Close"]:.2f}{_vchg}</span>'

_dt_pill = f'<span class="pill">📅 Close: {close_dt}</span>' if close_dt else ""
st.markdown(f'<div class="hero"><div><div class="hero-t">🧭 Market Scenario & Index Scanner</div>'
            f'<div class="hero-s">All NSE Indices · Closing Basis · 1W / 1M / 3M / 6M / 1Y</div></div>'
            f'<div style="display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end;">'
            f'{_vix_pill}{_dt_pill}<span class="pill">🕒 {updated}</span></div></div>', unsafe_allow_html=True)

sec_only = df[df["Category"].isin(["Sector", "Thematic"])] if "Category" in df.columns else df
if sec_only.empty:
    sec_only = df
kpis = []
n50 = df[df["Index"].str.lower().str.strip() == "nifty 50"]
if not n50.empty:
    nr = n50.iloc[0]
    _s = f"1M {nr['1M']:+.1f}% · 3M {nr['3M']:+.1f}%" if (pd.notna(nr.get("1M")) and pd.notna(nr.get("3M"))) else nr["DMA Status"]
    kpis.append(("Nifty 50", f"{nr['Close']:,.0f}", _s, "#4cc9f0"))
for tf, colr in [("1W", "#00d4aa"), ("1M", "#ff9f43"), ("3M", "#a78bfa"), ("1Y", "#34d399")]:
    if tf in sec_only.columns and sec_only[tf].notna().any():
        top = sec_only.loc[sec_only[tf].idxmax()]
        nm = str(top["Index"]).replace("Nifty ", "").replace("NIFTY ", "")[:18]
        kpis.append((f"Top {tf}", nm, f"{top[tf]:+.2f}% close", colr))
if kpis:
    kpi_cards(kpis)

sb = st.sidebar
sb.header("Index Filters")
cats_all = sorted(df["Category"].dropna().unique().tolist()) if "Category" in df.columns else []
cats_sel = sb.multiselect("Category", cats_all, default=cats_all)
bench_opts = df["Index"].tolist()
def_b_idx = next((i for i, x in enumerate(bench_opts) if str(x).lower().strip() == "nifty 50"), 0)
bench_name = sb.selectbox("RS Benchmark (Denominator)", bench_opts, index=def_b_idx) if bench_opts else ""
sort_opts = [c for c in ["1M", "1W", "3M", "6M", "1Y", "1D", "From_52W_H", "From_52W_L"] if c in df.columns]
sort_col = sb.selectbox("Sort by", sort_opts, index=0) if sort_opts else "Index"
sort_asc = sb.checkbox("Lowest first (ascending)", False)
search_q = sb.text_input("Search index name", "").strip().lower()

MODE_OPTS = ["📊 Returns % (TABLE)", "⚡ RS vs Benchmark (pp)"]
if hasattr(st, "segmented_control"):
    tbl_mode = st.segmented_control("View Mode", MODE_OPTS, default=MODE_OPTS[0],
                                    label_visibility="collapsed", key="idx_mode") or MODE_OPTS[0]
else:
    tbl_mode = st.radio("View Mode", MODE_OPTS, index=0, horizontal=True,
                        label_visibility="collapsed", key="idx_mode")
is_rs = tbl_mode.startswith("⚡")

t1, t2 = st.tabs([f"📊 All NSE Indices ({len(df)})", "🏭 Sector Constituents (3M)"])

with t1:
    view_df = df.copy()
    if cats_sel and "Category" in view_df.columns:
        view_df = view_df[view_df["Category"].isin(cats_sel)]
    if search_q:
        view_df = view_df[view_df["Index"].str.lower().str.contains(search_q, na=False, regex=False)]

    ref_row = df[df["Index"] == bench_name]
    ref = ref_row.iloc[0] if not ref_row.empty else None
    disp_ret_cols = [c for c in RET_COLS if c in view_df.columns]
    if is_rs and ref is not None:
        for c in disp_ret_cols:
            view_df[c] = (view_df[c] - float(ref[c])).round(2) if pd.notna(ref.get(c)) else np.nan
        st.caption(f"⚡ **RS Mode:** Har index ka return minus **{bench_name}** (percentage points, pp). Positive (+) = benchmark se tezi.")
    else:
        st.caption("📊 **Closing Basis:** Har return daily close se hai. **52W High %**: `0%` = 52W high par (minus = high se neeche). **52W Low %**: plus = low se upar.")

    if sort_col in view_df.columns:
        view_df = view_df.sort_values(sort_col, ascending=sort_asc, na_position="last")
    view_df = view_df.reset_index(drop=True)

    if view_df.empty:
        st.info("Filter se koi index match nahi hua.")
    else:
        out = pd.DataFrame()
        out["Sr"] = np.arange(1, len(view_df) + 1)
        out["Index"] = view_df["Index"]
        if "Spark" in view_df.columns:
            out["26W"] = view_df["Spark"].map(parse_spark)
        out["Close"] = view_df["Close"]
        for c in disp_ret_cols:
            out[c] = view_df[c]
        if "From_52W_H" in view_df.columns:
            out["52W High %"] = view_df["From_52W_H"]
        if "From_52W_L" in view_df.columns:
            out["52W Low %"] = view_df["From_52W_L"]
        out["Trend"] = view_df["Trend"]
        out["DMA Status"] = view_df["DMA Status"]
        if "Category" in view_df.columns:
            out["Category"] = view_df["Category"]
        if "Source" in view_df.columns:
            out["Source"] = view_df["Source"]

        cc = st.column_config
        cfg = {
            "Sr": cc.NumberColumn("Sr", width="small", format="%d"),
            "Close": cc.NumberColumn("LCP", format="%.2f"),
            "26W": cc.LineChartColumn("26W", width="small"),
        }
        unit_lbl = "pp" if is_rs else "%"
        for c in disp_ret_cols:
            if c in out.columns:
                cfg[c] = cc.NumberColumn(f"{c} ({unit_lbl})", format="%.2f")
        for c in ["52W High %", "52W Low %"]:
            if c in out.columns:
                cfg[c] = cc.NumberColumn(c, format="%.2f")

        pct_cols = disp_ret_cols + [c for c in ("52W High %", "52W Low %") if c in out.columns]
        st.dataframe(style_pct_df(out, pct_cols), use_container_width=True, hide_index=True,
                     height=min(620, 42 * len(out) + 56), column_config=cfg)
        st.download_button("⬇️ Download CSV", out.drop(columns=["26W"], errors="ignore").to_csv(index=False),
                           "nse_indices_performance.csv")

        if PLOTLY_OK and sort_col in view_df.columns and view_df[sort_col].notna().any():
            ch_df = view_df.dropna(subset=[sort_col]).sort_values(sort_col, ascending=True)
            if len(ch_df) > 40:
                st.caption(f"Chart readability ke liye Top 20 + Bottom 20 dikh rahe hain ({len(ch_df)} me se). Full list upar table mein hai.")
                ch_df = pd.concat([ch_df.head(20), ch_df.tail(20)]).drop_duplicates(subset=["Index"])
            unit = "pp" if is_rs else "%"
            st.markdown(f"**{sort_col} Performance ({'vs ' + bench_name if is_rs else 'Absolute Closing Return'})**")
            fig = go.Figure(go.Bar(
                x=ch_df[sort_col], y=ch_df["Index"], orientation="h",
                marker_color=[UP if v >= 0 else DOWN for v in ch_df[sort_col]],
                text=[f"{v:+.2f}{unit}" for v in ch_df[sort_col]], textposition="outside",
            ))
            fig.add_vline(x=0, line_color="#8892b0", line_width=1)
            fig.update_xaxes(title=f"{sort_col} ({unit})", zeroline=False)
            st.plotly_chart(style_fig(fig, max(380, 22 * len(ch_df) + 70)),
                            use_container_width=True, config={"displayModeBar": False})

            if not is_rs and "1M" in view_df.columns and "3M" in view_df.columns:
                qd = view_df.dropna(subset=["1M", "3M"])
                if len(qd) >= 3:
                    st.markdown("**Sector Momentum Map (1M vs 3M)** · Top-Right = Strongest Leaders")
                    qf = go.Figure(go.Scatter(
                        x=qd["3M"], y=qd["1M"], mode="markers+text", text=qd["Index"].str.replace("Nifty ", ""),
                        textposition="top center", textfont=dict(size=10),
                        marker=dict(size=10, color=[UP if (m1 >= 0 and m3 >= 0) else ("#f7b955" if m1 >= 0 or m3 >= 0 else DOWN)
                                                    for m1, m3 in zip(qd["1M"], qd["3M"])]),
                    ))
                    qf.add_hline(y=0, line_color="#8892b0", line_dash="dot")
                    qf.add_vline(x=0, line_color="#8892b0", line_dash="dot")
                    qf.update_xaxes(title="3M Return %")
                    qf.update_yaxes(title="1M Return %")
                    st.plotly_chart(style_fig(qf, 430), use_container_width=True, config={"displayModeBar": False})

with t2:
    st.caption("Yeh view `data.csv` + `sector_map.csv` se 3M equal-weight constituent return dikhata hai.")
    try:
        stk_df, smap = load_constituents()
        b_col = "RS_Nifty 50" if "RS_Nifty 50" in stk_df.columns else None
        b_ret = stk_df.loc[stk_df[b_col].notna(), "Ret3M"].dropna().mean() if b_col else stk_df["Ret3M"].dropna().mean()
        srows = []
        for idx_nm, grp in smap.groupby("Index"):
            m = stk_df[stk_df["Stock"].isin(set(grp["Symbol"]))]
            v = m["Ret3M"].dropna()
            if len(v) < 3:
                continue
            r3 = float(v.mean())
            srows.append({
                "Index": idx_nm,
                "Stocks": f"{len(v)}/{grp['Symbol'].nunique()}",
                "3M Avg %": round(r3, 2),
                "Excess vs N50 (pp)": round(r3 - float(b_ret), 2),
                "Beating %": round((v > b_ret).mean() * 100.0, 0),
                "Top 3M Stocks": ", ".join(m.sort_values("Ret3M", ascending=False)["Stock"].head(5).tolist()),
            })
        stbl = pd.DataFrame(srows).sort_values("3M Avg %", ascending=False).reset_index(drop=True)
        stbl.insert(0, "Sr", np.arange(1, len(stbl) + 1))
        st.dataframe(style_pct_df(stbl, ["3M Avg %", "Excess vs N50 (pp)"]),
                     use_container_width=True, hide_index=True, height=520)
    except Exception as e:
        st.info(f"`data.csv` / `sector_map.csv` se snapshot nahi bana: {e}")
