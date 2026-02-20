"""
Streamlit Dashboard — Trader Behaviour vs Market Sentiment
Primetrade.ai Data Science Intern Assignment
"""

import os
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, roc_curve, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Trader Behaviour Insights",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {"Fear": "#e74c3c", "Neutral": "#95a5a6", "Greed": "#2ecc71"}

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load_data():
    fg_raw = pd.read_csv("fear_greed_index.csv")
    hd_raw = pd.read_csv("historical_data.csv")

    # Fear/Greed
    fg = fg_raw.copy()
    fg["date"] = pd.to_datetime(fg["date"])
    fg.rename(columns={"value": "sentiment_score", "classification": "sentiment"}, inplace=True)
    fg.drop(columns=["timestamp"], inplace=True)
    fg["sentiment_broad"] = fg["sentiment"].replace(
        {"Extreme Fear": "Fear", "Extreme Greed": "Greed"}
    )

    # Historical trades
    hd = hd_raw.copy()
    hd["date"] = pd.to_datetime(hd["Timestamp IST"], format="%d-%m-%Y %H:%M").dt.normalize()

    # Align & merge
    date_min, date_max = hd["date"].min(), hd["date"].max()
    fg_trim = fg[(fg["date"] >= date_min) & (fg["date"] <= date_max)].copy()
    hd = hd.merge(
        fg_trim[["date", "sentiment_score", "sentiment", "sentiment_broad"]],
        on="date", how="inner",
    )

    # Flags
    hd["is_long"]  = hd["Direction"].isin(["Open Long", "Long > Short", "Buy"])
    hd["is_short"] = hd["Direction"].isin(["Open Short", "Short > Long", "Sell"])
    hd["is_win"]   = hd["Closed PnL"] > 0
    hd["is_loss"]  = hd["Closed PnL"] < 0
    hd["has_pnl"]  = hd["Closed PnL"] != 0

    # Daily per-account
    daily_acct = hd.groupby(["date", "Account", "sentiment_broad", "sentiment_score"]).agg(
        daily_pnl    = ("Closed PnL", "sum"),
        trade_count  = ("Trade ID",   "count"),
        win_trades   = ("is_win",     "sum"),
        pnl_trades   = ("has_pnl",   "sum"),
        avg_size_usd = ("Size USD",   "mean"),
        long_trades  = ("is_long",    "sum"),
        short_trades = ("is_short",   "sum"),
    ).reset_index()
    daily_acct["win_rate"] = daily_acct["win_trades"] / daily_acct["pnl_trades"].clip(lower=1)
    daily_acct["ls_ratio"] = daily_acct["long_trades"] / daily_acct["short_trades"].clip(lower=1)

    # Trader-level
    trader_stats = hd.groupby("Account").agg(
        total_pnl      = ("Closed PnL", "sum"),
        total_trades   = ("Trade ID",   "count"),
        win_trades     = ("is_win",     "sum"),
        pnl_trades     = ("has_pnl",   "sum"),
        avg_size_usd   = ("Size USD",   "mean"),
        total_volume   = ("Size USD",   "sum"),
        trading_days   = ("date",       "nunique"),
    ).reset_index()
    trader_stats["win_rate"]         = trader_stats["win_trades"] / trader_stats["pnl_trades"].clip(lower=1)
    trader_stats["avg_daily_trades"] = trader_stats["total_trades"] / trader_stats["trading_days"]
    trader_stats["freq_segment"] = np.where(
        trader_stats["avg_daily_trades"] >= trader_stats["avg_daily_trades"].median(),
        "Frequent", "Infrequent",
    )
    trader_stats["size_segment"] = np.where(
        trader_stats["avg_size_usd"] >= trader_stats["avg_size_usd"].median(),
        "High Volume", "Low Volume",
    )
    trader_stats["perf_segment"] = np.where(
        trader_stats["total_pnl"] > 0, "Net Winner", "Net Loser"
    )

    daily_seg = daily_acct.merge(
        trader_stats[["Account", "freq_segment", "size_segment", "perf_segment"]],
        on="Account", how="left",
    )
    hd_seg = hd.merge(
        trader_stats[["Account", "freq_segment", "size_segment", "perf_segment"]],
        on="Account", how="left",
    )

    daily_total = hd.groupby(["date", "sentiment_score", "sentiment_broad"]).agg(
        total_pnl   = ("Closed PnL", "sum"),
        trade_count = ("Trade ID",   "count"),
    ).reset_index().sort_values("date")

    return hd, fg_trim, daily_acct, trader_stats, daily_seg, hd_seg, daily_total


hd, fg_trim, daily_acct, trader_stats, daily_seg, hd_seg, daily_total = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📊 Trader Insights")
    st.markdown("**Primetrade.ai — Intern Assignment**")
    st.divider()

    date_range = st.date_input(
        "Date Range",
        value=(hd["date"].min().date(), hd["date"].max().date()),
        min_value=hd["date"].min().date(),
        max_value=hd["date"].max().date(),
    )
    sentiment_filter = st.multiselect(
        "Sentiment Filter",
        options=["Fear", "Neutral", "Greed"],
        default=["Fear", "Neutral", "Greed"],
    )
    coin_options = ["All"] + sorted(hd["Coin"].value_counts().head(15).index.tolist())
    coin_filter = st.selectbox("Coin", options=coin_options)

    st.divider()
    st.markdown("**Navigation**")
    page = st.radio(
        "",
        ["🏠 Overview", "📈 Sentiment Analysis", "👥 Trader Segments",
         "🔍 Behaviour Patterns", "🤖 Predictive Model"],
        label_visibility="collapsed",
    )

# ── Apply filters ──────────────────────────────────────────────────────────────
d_start = pd.Timestamp(date_range[0])
d_end   = pd.Timestamp(date_range[1]) if len(date_range) > 1 else pd.Timestamp(date_range[0])

hd_f = hd[(hd["date"] >= d_start) & (hd["date"] <= d_end) &
           (hd["sentiment_broad"].isin(sentiment_filter))]
if coin_filter != "All":
    hd_f = hd_f[hd_f["Coin"] == coin_filter]

daily_f = daily_acct[
    (daily_acct["date"] >= d_start) & (daily_acct["date"] <= d_end) &
    (daily_acct["sentiment_broad"].isin(sentiment_filter))
]

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Overview
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("🏠 Overview — Dataset Summary")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Trades", f"{len(hd_f):,}")
    c2.metric("Unique Accounts", hd_f["Account"].nunique())
    c3.metric("Trading Days", hd_f["date"].nunique())
    c4.metric("Total Realised PnL", f"${hd_f['Closed PnL'].sum():,.0f}")
    c5.metric("Unique Coins", hd_f["Coin"].nunique())

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Sentiment Distribution")
        sent_cnt = fg_trim[
            (fg_trim["date"] >= d_start) & (fg_trim["date"] <= d_end) &
            (fg_trim["sentiment_broad"].isin(sentiment_filter))
        ]["sentiment_broad"].value_counts().reset_index()
        sent_cnt.columns = ["Sentiment", "Days"]
        fig = px.pie(sent_cnt, names="Sentiment", values="Days",
                     color="Sentiment", color_discrete_map=PALETTE,
                     title="Sentiment Day Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Daily Trade Volume")
        daily_vol = hd_f.groupby(["date", "sentiment_broad"])["Trade ID"].count().reset_index()
        daily_vol.columns = ["date", "sentiment_broad", "trades"]
        fig = px.bar(daily_vol, x="date", y="trades", color="sentiment_broad",
                     color_discrete_map=PALETTE,
                     title="Daily Trade Count by Sentiment",
                     labels={"date": "Date", "trades": "Trades", "sentiment_broad": "Sentiment"})
        fig.update_layout(showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sentiment Score Over Time")
    fig = px.line(
        fg_trim[(fg_trim["date"] >= d_start) & (fg_trim["date"] <= d_end)],
        x="date", y="sentiment_score",
        color="sentiment_broad", color_discrete_map=PALETTE,
        title="Fear & Greed Index (Value)",
        labels={"date": "Date", "sentiment_score": "F&G Score", "sentiment_broad": "Regime"},
    )
    fig.add_hline(y=50, line_dash="dash", line_color="grey", annotation_text="Neutral (50)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top Coins by Volume")
    top_coins = hd_f.groupby("Coin")["Size USD"].sum().nlargest(12).reset_index()
    fig = px.bar(top_coins, x="Coin", y="Size USD", color="Size USD",
                 color_continuous_scale="Blues", title="Top Coins by Total Volume (USD)")
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Sentiment Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Sentiment Analysis":
    st.title("📈 Sentiment Analysis — Fear vs Greed")

    st.subheader("Performance by Sentiment")
    col1, col2 = st.columns(2)

    with col1:
        avg_pnl = daily_f.groupby("sentiment_broad")["daily_pnl"].mean().reset_index()
        avg_pnl.columns = ["Sentiment", "Avg PnL"]
        fig = px.bar(avg_pnl, x="Sentiment", y="Avg PnL", color="Sentiment",
                     color_discrete_map=PALETTE, title="Avg Daily PnL per Account",
                     text_auto=".1f")
        fig.update_traces(texttemplate="$%{y:.1f}", textposition="outside")
        fig.add_hline(y=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        avg_wr = daily_f.groupby("sentiment_broad")["win_rate"].mean().reset_index()
        avg_wr.columns = ["Sentiment", "Win Rate"]
        fig = px.bar(avg_wr, x="Sentiment", y="Win Rate", color="Sentiment",
                     color_discrete_map=PALETTE, title="Avg Win Rate by Sentiment")
        fig.update_traces(texttemplate="%{y:.1%}", textposition="outside")
        fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("PnL Distribution — Fear vs Greed")
    fg_grd = daily_f[daily_f["sentiment_broad"].isin(["Fear", "Greed"])].copy()
    fg_grd["daily_pnl_clipped"] = fg_grd["daily_pnl"].clip(-5000, 20000)
    fig = px.box(fg_grd, x="sentiment_broad", y="daily_pnl_clipped",
                 color="sentiment_broad", color_discrete_map=PALETTE,
                 title="Daily PnL Distribution (clipped for visibility)",
                 labels={"sentiment_broad": "Sentiment", "daily_pnl_clipped": "PnL (USD)"},
                 points="outliers")
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Rolling 7-Day PnL vs Sentiment Score")
    dt = daily_total[
        (daily_total["date"] >= d_start) & (daily_total["date"] <= d_end) &
        (daily_total["sentiment_broad"].isin(sentiment_filter))
    ].copy()
    dt["rolling_pnl"] = dt["total_pnl"].rolling(7, min_periods=1).mean()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=dt["date"], y=dt["total_pnl"], name="Daily PnL",
                         marker_color=[PALETTE.get(s, "grey") for s in dt["sentiment_broad"]],
                         opacity=0.5), secondary_y=False)
    fig.add_trace(go.Scatter(x=dt["date"], y=dt["rolling_pnl"], name="7d Rolling PnL",
                             line=dict(color="steelblue", width=2)), secondary_y=False)
    fig.add_trace(go.Scatter(x=dt["date"], y=dt["sentiment_score"], name="F&G Score",
                             line=dict(color="orange", width=1.5, dash="dot")), secondary_y=True)
    fig.update_layout(title="Daily Total PnL vs Fear & Greed Score",
                      xaxis_title="Date", hovermode="x unified")
    fig.update_yaxes(title_text="PnL (USD)", secondary_y=False)
    fig.update_yaxes(title_text="F&G Score", secondary_y=True, range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Statistical Summary by Sentiment")
    stats_tbl = daily_f.groupby("sentiment_broad").agg(
        Days          = ("date",        "nunique"),
        Avg_PnL       = ("daily_pnl",   "mean"),
        Median_PnL    = ("daily_pnl",   "median"),
        Avg_Win_Rate  = ("win_rate",    "mean"),
        Avg_Trades    = ("trade_count", "mean"),
        Avg_Size_USD  = ("avg_size_usd","mean"),
    ).round(2).reset_index()
    st.dataframe(stats_tbl, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Trader Segments
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👥 Trader Segments":
    st.title("👥 Trader Segments")

    st.subheader("Segment Overview")
    col1, col2, col3 = st.columns(3)
    for col, seg_col, title in [
        (col1, "freq_segment",  "Frequency Segment"),
        (col2, "size_segment",  "Size Segment"),
        (col3, "perf_segment",  "Performance Segment"),
    ]:
        grp = trader_stats.groupby(seg_col).agg(
            Traders   = ("Account",         "count"),
            Total_PnL = ("total_pnl",       "sum"),
            Win_Rate  = ("win_rate",         "mean"),
            Avg_Size  = ("avg_size_usd",     "mean"),
        ).reset_index().rename(columns={seg_col: "Segment"}).round(2)
        col.markdown(f"**{title}**")
        col.dataframe(grp, use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Segments: Total PnL")
        for seg_col, title in [
            ("freq_segment", "Frequency"),
            ("size_segment", "Position Size"),
            ("perf_segment", "Performance"),
        ]:
            grp = trader_stats.groupby(seg_col)["total_pnl"].sum().reset_index()
            grp.columns = ["Segment", "Total PnL"]
            fig = px.bar(grp, x="Segment", y="Total PnL",
                         color="Total PnL", color_continuous_scale="RdYlGn",
                         title=f"Total PnL by {title} Segment", text_auto=".2s")
            fig.add_hline(y=0, line_dash="dash", line_color="black")
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Segments: Win Rate")
        for seg_col, title in [
            ("freq_segment", "Frequency"),
            ("size_segment", "Position Size"),
            ("perf_segment", "Performance"),
        ]:
            grp = trader_stats.groupby(seg_col)["win_rate"].mean().reset_index()
            grp.columns = ["Segment", "Win Rate"]
            fig = px.bar(grp, x="Segment", y="Win Rate",
                         color="Win Rate", color_continuous_scale="Greens",
                         title=f"Win Rate by {title} Segment",
                         range_y=[0, 1])
            fig.update_traces(texttemplate="%{y:.1%}", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Segment Behaviour by Sentiment")
    seg_choice = st.selectbox("Segment Type", ["freq_segment", "size_segment", "perf_segment"])
    metric_choice = st.selectbox("Metric", ["trade_count", "avg_size_usd", "daily_pnl", "win_rate"])

    grp = daily_seg[daily_seg["sentiment_broad"].isin(sentiment_filter)].groupby(
        ["sentiment_broad", seg_choice])[metric_choice].mean().reset_index()
    fig = px.bar(grp, x="sentiment_broad", y=metric_choice, color=seg_choice,
                 barmode="group", color_discrete_sequence=px.colors.qualitative.Set2,
                 title=f"{metric_choice} by Sentiment & {seg_choice}",
                 labels={"sentiment_broad": "Sentiment"})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Individual Trader Leaderboard")
    display_cols = ["Account", "total_pnl", "total_trades", "win_rate",
                    "avg_size_usd", "total_volume", "freq_segment", "size_segment", "perf_segment"]
    leaderboard = trader_stats[display_cols].sort_values("total_pnl", ascending=False).copy()
    leaderboard["Account"] = leaderboard["Account"].str[:10] + "…"
    leaderboard = leaderboard.rename(columns={
        "total_pnl": "Total PnL", "total_trades": "Trades",
        "win_rate": "Win Rate", "avg_size_usd": "Avg Size (USD)",
        "total_volume": "Total Volume",
    })
    leaderboard["Win Rate"] = leaderboard["Win Rate"].map("{:.2%}".format)
    leaderboard["Total PnL"] = leaderboard["Total PnL"].map("${:,.0f}".format)
    leaderboard["Avg Size (USD)"] = leaderboard["Avg Size (USD)"].map("${:,.0f}".format)
    leaderboard["Total Volume"] = leaderboard["Total Volume"].map("${:,.0f}".format)
    st.dataframe(leaderboard, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Behaviour Patterns
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Behaviour Patterns":
    st.title("🔍 Behaviour Patterns")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Long/Short Bias by Sentiment")
        hd_filt = hd_f[hd_f["sentiment_broad"].isin(sentiment_filter)]
        ls_data = hd_filt.groupby(["sentiment_broad", "is_long"]).size().unstack(fill_value=0)
        ls_data.columns = ["Short/Sell", "Long/Buy"]
        ls_pct = ls_data.div(ls_data.sum(axis=1), axis=0).reset_index()
        fig = px.bar(ls_pct, x="sentiment_broad", y=["Short/Sell", "Long/Buy"],
                     color_discrete_map={"Long/Buy": "#2ecc71", "Short/Sell": "#e74c3c"},
                     title="Long vs Short Proportion by Sentiment",
                     labels={"sentiment_broad": "Sentiment", "value": "Proportion"})
        fig.update_layout(yaxis_tickformat=".0%", barmode="stack")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Avg Position Size by Sentiment")
        ps = daily_f.groupby("sentiment_broad")["avg_size_usd"].mean().reset_index()
        fig = px.bar(ps, x="sentiment_broad", y="avg_size_usd",
                     color="sentiment_broad", color_discrete_map=PALETTE,
                     title="Avg Position Size (USD)",
                     labels={"sentiment_broad": "Sentiment", "avg_size_usd": "USD"})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Trade Frequency Heatmap (Day-of-Week × Sentiment)")
    hd_temp = hd_f.copy()
    hd_temp["dow"] = hd_temp["date"].dt.day_name()
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = hd_temp.groupby(["dow", "sentiment_broad"])["Trade ID"].count().unstack(fill_value=0)
    pivot = pivot.reindex(dow_order).fillna(0)
    fig = px.imshow(pivot, color_continuous_scale="Blues",
                    title="Trade Count Heatmap: Day of Week × Sentiment",
                    labels={"x": "Sentiment", "y": "Day of Week"})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("PnL vs Position Size (scatter)")
    sample = hd_f.sample(min(3000, len(hd_f)), random_state=42)
    fig = px.scatter(sample, x="Size USD", y="Closed PnL",
                     color="sentiment_broad", color_discrete_map=PALETTE,
                     opacity=0.5, title="PnL vs Trade Size by Sentiment",
                     log_x=True, range_y=[-2000, 5000],
                     labels={"Size USD": "Trade Size (USD, log)", "Closed PnL": "PnL (USD)"})
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Direction Breakdown by Sentiment")
    dir_data = hd_f.groupby(["sentiment_broad", "Direction"])["Trade ID"].count().reset_index()
    dir_data.columns = ["Sentiment", "Direction", "Count"]
    top_dirs = hd_f["Direction"].value_counts().head(6).index.tolist()
    dir_data = dir_data[dir_data["Direction"].isin(top_dirs)]
    fig = px.bar(dir_data, x="Direction", y="Count", color="Sentiment",
                 color_discrete_map=PALETTE, barmode="group",
                 title="Trade Direction Counts by Sentiment")
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Predictive Model
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Predictive Model":
    st.title("🤖 Predictive Model & Clustering")
    st.markdown(
        "**Task:** Predict whether a trader will be profitable the **next day**, "
        "using today's sentiment score, behaviour metrics, and current-day PnL."
    )

    # ── Build feature dataset (shared) ────────────────────────────────────────
    @st.cache_data(show_spinner="Preparing features…")
    def build_features(daily_acct):
        feat = daily_acct.copy().sort_values(["Account", "date"])
        feat["next_pnl"] = feat.groupby("Account")["daily_pnl"].shift(-1)
        feat["target"]   = (feat["next_pnl"] > 0).astype(int)
        feat = feat.dropna(subset=["next_pnl"])
        feature_cols = ["sentiment_score", "trade_count", "avg_size_usd",
                        "ls_ratio", "win_rate", "daily_pnl"]
        feat = feat.dropna(subset=feature_cols)
        X = feat[feature_cols].values
        y = feat["target"].values
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X_sc, y, test_size=0.25, random_state=42, stratify=y)
        return X_sc, y, X_train, X_test, y_train, y_test, scaler, feature_cols

    X_sc, y, X_train, X_test, y_train, y_test, scaler, feature_cols = build_features(daily_acct)

    # ── Train all four models ──────────────────────────────────────────────────
    @st.cache_data(show_spinner="Training Random Forest, XGBoost & baselines…")
    def train_all_models(X_sc, y, X_train, X_test, y_train, y_test, feature_cols):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        models_map = {
            "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
            "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=8,
                                                          random_state=42, n_jobs=-1),
            "XGBoost":             XGBClassifier(n_estimators=200, max_depth=5,
                                                 learning_rate=0.05, subsample=0.8,
                                                 colsample_bytree=0.8, use_label_encoder=False,
                                                 eval_metric="logloss", random_state=42,
                                                 verbosity=0),
            "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
        }

        cv_results = {}
        trained    = {}
        for name, model in models_map.items():
            scores = cross_val_score(model, X_sc, y, cv=cv, scoring="roc_auc")
            cv_results[name] = {"mean": float(scores.mean()), "std": float(scores.std())}
            model.fit(X_train, y_train)
            trained[name] = model

        # Per-model test metrics
        test_results = {}
        for name, model in trained.items():
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            cm = confusion_matrix(y_test, y_pred)
            report = classification_report(
                y_test, y_pred,
                target_names=["Not Profitable", "Profitable"],
                output_dict=True,
            )
            imp = getattr(model, "feature_importances_", None)
            if imp is None:
                imp = np.abs(model.coef_[0])
            test_results[name] = {
                "fpr": fpr, "tpr": tpr,
                "auc": float(roc_auc_score(y_test, y_prob)),
                "y_prob": y_prob,
                "cm": cm,
                "report": report,
                "imp": imp,
            }

        return cv_results, test_results, trained

    cv_results, test_results, trained = train_all_models(
        X_sc, y, X_train, X_test, y_train, y_test, feature_cols)

    # ── Section 1: Model Comparison ───────────────────────────────────────────
    st.subheader("1. Model Comparison — 5-Fold CV AUC")
    c1, c2, c3, c4 = st.columns(4)
    colors_metric = {
        "Logistic Regression": "normal",
        "Random Forest":       "off",
        "XGBoost":             "off",
        "Gradient Boosting":   "normal",
    }
    for col, (name, res) in zip([c1, c2, c3, c4], cv_results.items()):
        delta_str = f"±{res['std']:.3f}"
        col.metric(name, f"AUC {res['mean']:.3f}", delta_str)

    # Highlight best
    best_cv_name = max(cv_results, key=lambda n: cv_results[n]["mean"])
    st.success(f"Best CV model: **{best_cv_name}** — AUC {cv_results[best_cv_name]['mean']:.4f}")

    # Bar chart comparison
    comp_df = pd.DataFrame([
        {"Model": n, "CV AUC": v["mean"], "Std": v["std"]}
        for n, v in cv_results.items()
    ])
    fig = px.bar(comp_df, x="Model", y="CV AUC", error_y="Std",
                 color="CV AUC", color_continuous_scale="Blues",
                 text_auto=".3f", title="5-Fold Cross-Validation AUC Comparison",
                 range_y=[0, 1])
    fig.update_traces(textposition="outside")
    fig.add_hline(y=0.5, line_dash="dash", line_color="red",
                  annotation_text="Random baseline (0.5)")
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Section 2: Random Forest Deep-Dive ────────────────────────────────────
    st.subheader("2. Random Forest — Detailed Analysis")
    rf_res = test_results["Random Forest"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test AUC",   f"{rf_res['auc']:.4f}")
    m2.metric("Precision",  f"{rf_res['report']['Profitable']['precision']:.3f}")
    m3.metric("Recall",     f"{rf_res['report']['Profitable']['recall']:.3f}")
    m4.metric("F1-Score",   f"{rf_res['report']['Profitable']['f1-score']:.3f}")

    col1, col2, col3 = st.columns(3)

    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=rf_res["fpr"], y=rf_res["tpr"], mode="lines",
            name=f"RF  AUC={rf_res['auc']:.3f}",
            line=dict(color="#27ae60", width=2.5)))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random", line=dict(color="grey", dash="dash")))
        fig.update_layout(title="ROC Curve",
                          xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate",
                          legend=dict(x=0.55, y=0.1))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        imp_df = pd.DataFrame({"Feature": feature_cols,
                                "Importance": rf_res["imp"]}).sort_values("Importance")
        fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Greens",
                     title="Feature Importance")
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        cm = rf_res["cm"]
        cm_df = pd.DataFrame(cm,
                              index=["Actual: Not Profitable", "Actual: Profitable"],
                              columns=["Pred: Not Profitable", "Pred: Profitable"])
        fig = px.imshow(cm_df, text_auto=True, color_continuous_scale="Greens",
                        title="Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Random Forest — Full Classification Report"):
        report_df = pd.DataFrame(rf_res["report"]).T.drop("accuracy", errors="ignore")
        st.dataframe(report_df.round(3), use_container_width=True)

    st.divider()

    # ── Section 3: XGBoost Deep-Dive ──────────────────────────────────────────
    st.subheader("3. XGBoost — Detailed Analysis")
    xgb_res = test_results["XGBoost"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test AUC",   f"{xgb_res['auc']:.4f}")
    m2.metric("Precision",  f"{xgb_res['report']['Profitable']['precision']:.3f}")
    m3.metric("Recall",     f"{xgb_res['report']['Profitable']['recall']:.3f}")
    m4.metric("F1-Score",   f"{xgb_res['report']['Profitable']['f1-score']:.3f}")

    col1, col2, col3 = st.columns(3)

    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=xgb_res["fpr"], y=xgb_res["tpr"], mode="lines",
            name=f"XGB  AUC={xgb_res['auc']:.3f}",
            line=dict(color="#e67e22", width=2.5)))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random", line=dict(color="grey", dash="dash")))
        fig.update_layout(title="ROC Curve",
                          xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate",
                          legend=dict(x=0.55, y=0.1))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        imp_df = pd.DataFrame({"Feature": feature_cols,
                                "Importance": xgb_res["imp"]}).sort_values("Importance")
        fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Oranges",
                     title="Feature Importance")
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        cm = xgb_res["cm"]
        cm_df = pd.DataFrame(cm,
                              index=["Actual: Not Profitable", "Actual: Profitable"],
                              columns=["Pred: Not Profitable", "Pred: Profitable"])
        fig = px.imshow(cm_df, text_auto=True, color_continuous_scale="Oranges",
                        title="Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("XGBoost — Full Classification Report"):
        report_df = pd.DataFrame(xgb_res["report"]).T.drop("accuracy", errors="ignore")
        st.dataframe(report_df.round(3), use_container_width=True)

    st.divider()

    # ── Section 4: Head-to-Head ROC overlay ───────────────────────────────────
    st.subheader("4. RF vs XGBoost — Head-to-Head ROC")
    fig = go.Figure()
    palette = {
        "Random Forest":       ("#27ae60", "solid"),
        "XGBoost":             ("#e67e22", "solid"),
        "Gradient Boosting":   ("#3498db", "dash"),
        "Logistic Regression": ("#9b59b6", "dot"),
    }
    for name, (color, dash) in palette.items():
        r = test_results[name]
        fig.add_trace(go.Scatter(
            x=r["fpr"], y=r["tpr"], mode="lines",
            name=f"{name}  AUC={r['auc']:.3f}",
            line=dict(color=color, width=2.5 if name in ("Random Forest", "XGBoost") else 1.5,
                      dash=dash)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             name="Random", line=dict(color="grey", dash="dash", width=1)))
    fig.update_layout(
        title="All Models ROC Curve Comparison (Test Set)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(x=0.55, y=0.1),
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Feature importance side-by-side
    st.subheader("5. Feature Importance: RF vs XGBoost")
    col1, col2 = st.columns(2)
    for col, (name, color_scale) in zip([col1, col2],
                                         [("Random Forest", "Greens"), ("XGBoost", "Oranges")]):
        with col:
            r = test_results[name]
            imp_df = pd.DataFrame({"Feature": feature_cols,
                                    "Importance": r["imp"]}).sort_values("Importance")
            fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale=color_scale,
                         title=f"{name} Feature Importance")
            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Section 5: Live Prediction Widget ─────────────────────────────────────
    st.subheader("6. Live Prediction — Try RF & XGBoost")
    st.markdown("Enter today's values to get a next-day profitability prediction from both models.")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        sent_score  = c1.slider("Sentiment Score (F&G)",   0,   100,  50)
        trade_cnt   = c2.number_input("Trade Count Today",  1,  500,  10)
        avg_size    = c3.number_input("Avg Position Size (USD)", 100, 500000, 5000)
        c4, c5, c6 = st.columns(3)
        ls_ratio    = c4.number_input("Long/Short Ratio",   0.0, 20.0,  1.0, step=0.1)
        win_r       = c5.slider("Today's Win Rate",        0.0,  1.0,  0.5, step=0.01)
        d_pnl       = c6.number_input("Today's PnL (USD)", -50000, 200000, 0)
        submitted   = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        raw_input = np.array([[sent_score, trade_cnt, avg_size, ls_ratio, win_r, d_pnl]], dtype=float)
        X_input   = scaler.transform(raw_input)

        col1, col2 = st.columns(2)
        for col, model_name, color in [
            (col1, "Random Forest", "#27ae60"),
            (col2, "XGBoost",       "#e67e22"),
        ]:
            with col:
                model  = trained[model_name]
                prob   = model.predict_proba(X_input)[0][1]
                pred   = "✅ Profitable" if prob >= 0.5 else "❌ Not Profitable"
                st.markdown(f"### {model_name}")
                st.markdown(
                    f"<div style='padding:16px; border-radius:8px; "
                    f"background:{color}22; border:2px solid {color};'>"
                    f"<h3 style='color:{color}; margin:0;'>{pred}</h3>"
                    f"<p style='margin:6px 0 0 0;'>Confidence: <b>{prob:.2%}</b></p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                # Probability gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 1),
                    title={"text": "Profitability Probability (%)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": color},
                        "steps": [
                            {"range": [0, 40],   "color": "#fde8e8"},
                            {"range": [40, 60],  "color": "#fef9e7"},
                            {"range": [60, 100], "color": "#e8f8f0"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "thickness": 0.75,
                            "value": 50,
                        },
                    },
                ))
                fig.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
                st.plotly_chart(fig, use_container_width=True)

    # ── Clustering ─────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Trader Clustering — Behavioural Archetypes")

    @st.cache_data(show_spinner="Clustering traders…")
    def cluster_traders(trader_stats):
        cluster_features = ["avg_daily_trades", "avg_size_usd", "win_rate", "total_pnl"]
        cdf = trader_stats[cluster_features + ["Account"]].dropna().copy()
        Xc  = StandardScaler().fit_transform(cdf[cluster_features])

        inertias = []
        for k in range(2, 8):
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(Xc)
            inertias.append((k, km.inertia_))

        km4 = KMeans(n_clusters=4, random_state=42, n_init=10)
        cdf["cluster"] = km4.fit_predict(Xc)

        centroids = pd.DataFrame(km4.cluster_centers_, columns=cluster_features)
        archetype_map = {}
        for i, row in centroids.iterrows():
            if row["total_pnl"] > 0 and row["avg_daily_trades"] > 0:
                archetype_map[i] = "Active Winner"
            elif row["total_pnl"] < 0 and row["avg_daily_trades"] > 0:
                archetype_map[i] = "Active Loser"
            elif row["avg_size_usd"] > 0:
                archetype_map[i] = "High-Stakes Player"
            else:
                archetype_map[i] = "Passive Trader"
        seen = {}
        for k_id, name in archetype_map.items():
            if name in seen:
                seen[name] += 1
                archetype_map[k_id] = f"{name} {seen[name]}"
            else:
                seen[name] = 0

        cdf["archetype"] = cdf["cluster"].map(archetype_map)
        pca = PCA(n_components=2)
        pca_c = pca.fit_transform(Xc)
        cdf["pca1"] = pca_c[:, 0]
        cdf["pca2"] = pca_c[:, 1]
        return cdf, inertias, cluster_features

    cdf, inertias, cluster_features = cluster_traders(trader_stats)

    col1, col2 = st.columns(2)
    with col1:
        elbow_df = pd.DataFrame(inertias, columns=["K", "Inertia"])
        fig = px.line(elbow_df, x="K", y="Inertia", markers=True,
                      title="Elbow Method — Optimal K")
        fig.add_vline(x=4, line_dash="dash", line_color="red", annotation_text="K=4")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(cdf, x="pca1", y="pca2", color="archetype",
                         title="PCA Projection of Trader Clusters",
                         labels={"pca1": "PCA 1", "pca2": "PCA 2"},
                         color_discrete_sequence=px.colors.qualitative.Set1,
                         hover_data=["Account"])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Profiles")
    profile = cdf.groupby("archetype")[cluster_features].mean().round(2).reset_index()
    profile.columns = ["Archetype", "Avg Daily Trades", "Avg Size (USD)", "Win Rate", "Total PnL"]
    st.dataframe(profile, use_container_width=True)

    st.subheader("Strategy Recommendations")
    st.markdown("""
| Rule | Condition | Action |
|------|-----------|--------|
| **Rule 1** | Fear days | Reduce position size ≥ 30%. Avg per-account PnL drops sharply. |
| **Rule 2** | Frequent traders on Fear days | Reduce trade count or sit out. Frequent traders lose disproportionately during Fear. |
| **Rule 3** | Greed days | Bias toward long positions — higher win rates + momentum aligned. |
""")
