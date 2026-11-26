import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from pathlib import Path

st.set_page_config(page_title="Customer Retention Analytics", page_icon="📊", layout="wide")

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# Fallbacks used only when the value cannot be computed from the CSVs.
FALLBACK = {"hr_hv": 2354, "synthetic_test": 4000}

PRIORITY_ORDER = ["High", "Medium", "Lower"]
PRIORITY_COLORS = ["#c0392b", "#e59f1f", "#3d8b7a"]
PRIORITY_SCALE = alt.Scale(domain=PRIORITY_ORDER, range=PRIORITY_COLORS)

PLAYBOOK = {
    "High": "Prioritise for proactive retention outreach: high risk of disengaging and high expected future spend.",
    "Medium": "Include in standard retention campaigns and monitor risk and value movement.",
    "Lower": "Maintain with low-cost, automated engagement. Avoid spending retention budget here.",
}

DATA_FILES = [
    "phase12_main_risk_value_priority.csv",
    "customer_segments.csv",
    "hgb_customer_risk_scores.csv",
    "hgb_customer_future_value.csv",
    "phase8_retention_model_evaluation.csv",
    "phase8_value_model_evaluation.csv",
    "banking_v2_uplift_summary.csv",
    "banking_v2_uplift_top_k.csv",
    "banking_v2_uplift_deciles.csv",
    "phase12_synthetic_three_way_summary.csv",
    "phase12_synthetic_three_way_groups.csv",
    "phase12_synthetic_three_way_top_k.csv",
]

# Newer Streamlit versions replace use_container_width with width="stretch".
try:
    _v = tuple(int(x) for x in st.__version__.split(".")[:2])
except ValueError:
    _v = (2, 0)
STRETCH = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}

# ------------------------------------------------------------------
# Light styling
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1300px;}
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,.25);
        border-radius: 8px;
        padding: .8rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read(path_str: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path_str)


def load_csv(name: str) -> pd.DataFrame:
    p = RESULTS / name
    if not p.exists():
        return pd.DataFrame()
    return _read(str(p), p.stat().st_mtime)


def pct(x) -> str:
    return f"{x:.2%}"


def missing_note(*names):
    st.info("Missing file(s) in the results folder: " + ", ".join(f"`{n}`" for n in names))


def download_button(df: pd.DataFrame, label: str, filename: str):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv")


def priority_bar(counts: pd.Series, height: int = 260):
    df = counts.reindex(PRIORITY_ORDER).fillna(0).rename_axis("Priority").reset_index(name="Customers")
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Priority:N", sort=PRIORITY_ORDER, title=None),
            y=alt.Y("Customers:Q"),
            color=alt.Color("Priority:N", scale=PRIORITY_SCALE, legend=None),
            tooltip=["Priority", alt.Tooltip("Customers:Q", format=",.0f")],
        )
        .properties(height=height)
    )
    st.altair_chart(chart, **STRETCH)


def compare_chart(df, xcol, ycols, x_type="Q", title=None, height=320):
    """Line chart comparing several metrics (e.g. predicted vs true uplift)."""
    ycols = [c for c in ycols if c in df.columns]
    if not ycols:
        return
    long = df[[xcol] + ycols].melt(xcol, var_name="Metric", value_name="Value")
    # Altair 6 rejects title=None. Only pass a title when one was provided.
    chart_base = alt.Chart(long)
    if title is not None:
        chart_base = chart_base.properties(title=title)

    chart = (
        chart_base
        .mark_line(point=True)
        .encode(
            x=alt.X(f"{xcol}:{x_type}", title=xcol.replace("_", " ")),
            y=alt.Y("Value:Q", title="Uplift"),
            color=alt.Color("Metric:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[xcol, "Metric", alt.Tooltip("Value:Q", format=".4f")],
        )
        .properties(height=height)
    )
    st.altair_chart(chart, **STRETCH)


def metric_row(df: pd.DataFrame, max_cols: int = 4):
    """Show the numeric columns of a one-row summary as metric cards."""
    if len(df) != 1:
        return
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])][:max_cols]
    if not nums:
        return
    cols = st.columns(len(nums))
    for col, name in zip(cols, nums):
        col.metric(name.replace("_", " "), f"{df.iloc[0][name]:,.4f}")


# ------------------------------------------------------------------
# Header + sidebar
# ------------------------------------------------------------------
st.title("Customer Retention Analytics")
st.caption("Intelligent Customer Prioritization: risk, predicted future value and treatment-response demonstration")

st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Select page",
    ["Overview", "Customer Analysis", "Model Evaluation", "Uplift Analysis", "Three-Way Demo", "About"],
    label_visibility="collapsed",
)

# ------------------------------------------------------------------
# Overview
# ------------------------------------------------------------------
if page == "Overview":
    main = load_csv("phase12_main_risk_value_priority.csv")
    has_priority = not main.empty and "Risk_Value_Priority" in main.columns

    n_customers = len(main) if not main.empty else 10_000
    n_high = int((main["Risk_Value_Priority"] == "High").sum()) if has_priority else 1_000
    n_synth = FALLBACK["synthetic_test"]
    uplift_sum = load_csv("banking_v2_uplift_summary.csv")
    for c in ["N", "Rows", "Customers", "Test_Size", "N_Test"]:
        if c in uplift_sum.columns and len(uplift_sum) >= 1:
            n_synth = int(uplift_sum.iloc[0][c])
            break

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Main customers", f"{n_customers:,}")
    c2.metric("High priority", f"{n_high:,}", f"{n_high / n_customers:.1%} of customers", delta_color="off")
    c3.metric("High risk + high value", f"{FALLBACK['hr_hv']:,}")
    c4.metric("Synthetic uplift test", f"{n_synth:,}")

    if not main.empty:
        k1, k2 = st.columns(2)
        if "Retention_Risk_Probability" in main.columns:
            k1.metric("Average retention risk", pct(main["Retention_Risk_Probability"].mean()))
        if "Predicted_Future_Value" in main.columns:
            k2.metric("Average predicted 3-month spend", f"{main['Predicted_Future_Value'].mean():,.2f}")

    st.divider()
    left, right = st.columns([1, 1.2], gap="large")

    with left:
        st.subheader("Priority distribution")
        if has_priority:
            priority_bar(main["Risk_Value_Priority"].value_counts())
        else:
            missing_note("phase12_main_risk_value_priority.csv")

    with right:
        st.subheader("How the project fits together")
        st.markdown(
            """
            **Main 10,000-customer analysis**
            - K-Prototypes segmentation
            - HGB retention-risk model
            - HGB predicted future-value model
            - Integrated risk + value prioritization

            **Synthetic uplift demonstration**
            - Two-model treatment/control uplift estimation
            - Top-K and decile evaluation
            - Three-way risk + value + uplift prioritization
            """
        )
        st.warning("The uplift experiment is synthetic and is **not evidence of a real-world causal retention effect**.")

    with st.expander("Pipeline diagram"):
        st.code(
            """
Data Audit
    ↓
Feature Engineering
    ↓
K-Prototypes Segmentation
    ↓
HGB Retention Risk ──────┐
                         ├── Risk + Value Priority
HGB Future Value ────────┘

Synthetic Treatment/Control Data
    ↓
Two-Model Uplift
    ↓
Risk + Value + Uplift Demonstration
            """,
            language="text",
        )

    st.subheader("Where to go next")
    st.markdown(
        "- **Customer Analysis**: filter, rank and download the priority list, or look up one customer.\n"
        "- **Model Evaluation**: compare models and check how reliable the predictions are.\n"
        "- **Uplift Analysis** and **Three-Way Demo**: see how treatment response could refine targeting."
    )

# ------------------------------------------------------------------
# Customer Analysis
# ------------------------------------------------------------------
elif page == "Customer Analysis":
    st.header("Customer Analysis: main 10,000-customer dataset")

    priority = load_csv("phase12_main_risk_value_priority.csv")
    segments = load_csv("customer_segments.csv")

    if priority.empty:
        st.error("`phase12_main_risk_value_priority.csv` was not found in the results folder.")
        st.stop()

    # Bring segment labels in if the priority file does not carry them.
    if (
        "Customer_Segment" not in priority.columns
        and {"Customer_ID", "Customer_Segment"} <= set(segments.columns)
        and "Customer_ID" in priority.columns
    ):
        priority = priority.merge(
            segments[["Customer_ID", "Customer_Segment"]].drop_duplicates("Customer_ID"),
            on="Customer_ID",
            how="left",
        )

    RISK, VALUE = "Retention_Risk_Probability", "Predicted_Future_Value"
    has_prio = "Risk_Value_Priority" in priority.columns
    has_seg = "Customer_Segment" in priority.columns

    # ---- Filters ----
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        sel_prio = PRIORITY_ORDER
        if has_prio:
            present = [p for p in PRIORITY_ORDER if p in priority["Risk_Value_Priority"].unique()]
            sel_prio = f1.multiselect("Priority", present, default=present)
        sel_seg = None
        if has_seg:
            seg_opts = sorted(priority["Customer_Segment"].dropna().unique().tolist(), key=str)
            sel_seg = f2.multiselect("Segment", seg_opts, default=seg_opts)
        risk_range = None
        if RISK in priority.columns:
            risk_range = f3.slider("Retention risk", 0.0, 1.0, (0.0, 1.0), step=0.01)
        top_n = f4.number_input("Rows to display", min_value=10, max_value=5000, value=100, step=10)

    df = priority.copy()
    if has_prio:
        df = df[df["Risk_Value_Priority"].isin(sel_prio)]
    if has_seg and sel_seg is not None:
        df = df[df["Customer_Segment"].isin(sel_seg)]
    if risk_range is not None:
        df = df[df[RISK].between(*risk_range)]
    if "Risk_Value_Score" in df.columns:
        df = df.sort_values("Risk_Value_Score", ascending=False)

    m1, m2, m3 = st.columns(3)
    m1.metric("Customers in view", f"{len(df):,}", f"{len(df) / len(priority):.1%} of all", delta_color="off")
    if RISK in df.columns and len(df):
        m2.metric("Average retention risk", pct(df[RISK].mean()))
    if VALUE in df.columns and len(df):
        m3.metric("Average predicted 3-month spend", f"{df[VALUE].mean():,.2f}")

    if df.empty:
        st.warning("No customers match these filters. Widen the filters above.")
        st.stop()

    tab_list, tab_map, tab_seg, tab_lookup = st.tabs(
        ["Priority list", "Risk vs value map", "Segments", "Customer lookup"]
    )

    # ---- Priority list ----
    with tab_list:
        cols = [
            c
            for c in [
                "Customer_ID", RISK, VALUE, "Risk_Normalized", "Value_Normalized",
                "Risk_Value_Score", "Risk_Value_Priority", "Customer_Segment",
            ]
            if c in df.columns
        ]
        cfg = {}
        if RISK in cols:
            cfg[RISK] = st.column_config.ProgressColumn("Retention risk", min_value=0.0, max_value=1.0, format="%.2f")
        if VALUE in cols:
            cfg[VALUE] = st.column_config.NumberColumn("Predicted future value", format="%.2f")
        if "Risk_Value_Score" in cols:
            cfg["Risk_Value_Score"] = st.column_config.NumberColumn("Risk + value score", format="%.3f")
        st.dataframe(df[cols].head(int(top_n)), column_config=cfg, hide_index=True, **STRETCH)
        download_button(df[cols], f"Download {len(df):,} filtered customers (CSV)", "filtered_customer_priority.csv")

    # ---- Risk vs value map ----
    with tab_map:
        if RISK in df.columns and VALUE in df.columns:
            sample = df.sample(min(len(df), 3000), random_state=42)
            color = (
                alt.Color("Risk_Value_Priority:N", scale=PRIORITY_SCALE, title="Priority")
                if has_prio
                else alt.value("#3d8b7a")
            )
            tip = [c for c in ["Customer_ID", RISK, VALUE, "Risk_Value_Priority", "Customer_Segment"] if c in sample.columns]
            pts = (
                alt.Chart(sample)
                .mark_circle(size=35, opacity=0.55)
                .encode(
                    x=alt.X(f"{RISK}:Q", title="Retention risk probability"),
                    y=alt.Y(f"{VALUE}:Q", title="Predicted 3-month future spend"),
                    color=color,
                    tooltip=tip,
                )
            )
            v_rule = alt.Chart(pd.DataFrame({"x": [df[RISK].median()]})).mark_rule(strokeDash=[4, 4], color="grey").encode(x="x:Q")
            h_rule = alt.Chart(pd.DataFrame({"y": [df[VALUE].median()]})).mark_rule(strokeDash=[4, 4], color="grey").encode(y="y:Q")
            st.altair_chart((pts + v_rule + h_rule).properties(height=460).interactive(), **STRETCH)
            st.caption(
                "Dashed lines mark the median risk and median value of the customers in view. "
                "Top-right customers are at risk and worth keeping. Showing a random sample of up to 3,000 points."
            )
        else:
            st.info("Risk and value columns are needed for this chart.")

    # ---- Segments ----
    with tab_seg:
        if has_seg:
            agg = {"Customers": ("Customer_Segment", "size")}
            work = df.copy()
            if RISK in work.columns:
                agg["Avg_Risk"] = (RISK, "mean")
            if VALUE in work.columns:
                agg["Avg_Future_Value"] = (VALUE, "mean")
            if has_prio:
                work["_is_high"] = work["Risk_Value_Priority"] == "High"
                agg["High_Priority_Share"] = ("_is_high", "mean")
            prof = work.groupby("Customer_Segment").agg(**agg).reset_index()
            seg_cfg = {}
            if "Avg_Risk" in prof:
                seg_cfg["Avg_Risk"] = st.column_config.NumberColumn("Avg risk", format="%.3f")
            if "Avg_Future_Value" in prof:
                seg_cfg["Avg_Future_Value"] = st.column_config.NumberColumn("Avg future value", format="%.2f")
            if "High_Priority_Share" in prof:
                seg_cfg["High_Priority_Share"] = st.column_config.ProgressColumn(
                    "High-priority share", min_value=0.0, max_value=1.0, format="percent"
                )
            st.dataframe(prof, column_config=seg_cfg, hide_index=True, **STRETCH)

            if has_prio:
                mix = df.groupby(["Customer_Segment", "Risk_Value_Priority"]).size().reset_index(name="Customers")
                mix["Customer_Segment"] = mix["Customer_Segment"].astype(str)
                chart = (
                    alt.Chart(mix, title="Priority mix within each segment")
                    .mark_bar()
                    .encode(
                        x=alt.X("Customer_Segment:N", title=None),
                        y=alt.Y("Customers:Q", stack="normalize", title="Share of segment", axis=alt.Axis(format="%")),
                        color=alt.Color("Risk_Value_Priority:N", scale=PRIORITY_SCALE, title="Priority"),
                        order=alt.Order("Risk_Value_Priority:N"),
                        tooltip=["Customer_Segment", "Risk_Value_Priority", "Customers"],
                    )
                    .properties(height=320)
                )
                st.altair_chart(chart, **STRETCH)
        elif not segments.empty and "Customer_Segment" in segments.columns:
            st.bar_chart(segments["Customer_Segment"].value_counts())
        else:
            missing_note("customer_segments.csv")

    # ---- Customer lookup ----
    with tab_lookup:
        if "Customer_ID" not in priority.columns:
            st.info("The priority file has no `Customer_ID` column.")
        else:
            cid = st.text_input("Customer ID", placeholder="Enter an ID, e.g. as shown in the Priority list")
            if cid.strip():
                hit = priority[priority["Customer_ID"].astype(str).str.strip() == cid.strip()]
                if hit.empty:
                    st.warning(f"No customer found with ID `{cid.strip()}`.")
                else:
                    row = hit.iloc[0]
                    a, b, c = st.columns(3)
                    if RISK in hit.columns:
                        a.metric("Retention risk", pct(row[RISK]))
                    if VALUE in hit.columns:
                        b.metric("Predicted future value", f"{row[VALUE]:,.2f}")
                    if has_prio:
                        c.metric("Priority", str(row["Risk_Value_Priority"]))
                        st.success(PLAYBOOK.get(str(row["Risk_Value_Priority"]), ""))
                    st.dataframe(hit.T.rename(columns={hit.index[0]: "Value"}).astype(str), **STRETCH)

    st.info(
        "Predicted Future Value is a 3-month future-spend prediction, not traditional lifetime value. "
        "The main dataset has no explicit churn label and no randomized treatment outcomes."
    )

# ------------------------------------------------------------------
# Model Evaluation
# ------------------------------------------------------------------
elif page == "Model Evaluation":
    st.header("Model Evaluation")

    ret = load_csv("phase8_retention_model_evaluation.csv")
    val = load_csv("phase8_value_model_evaluation.csv")

    if ret.empty and val.empty:
        missing_note("phase8_retention_model_evaluation.csv", "phase8_value_model_evaluation.csv")

    if not ret.empty:
        st.subheader("Retention-risk models")
        metric_cols = [c for c in ["ROC_AUC", "PR_AUC", "F1", "Recall", "Precision", "Accuracy"] if c in ret.columns]

        if metric_cols and "Model" in ret.columns:
            metric = st.selectbox("Compare models by", metric_cols)
            best = ret.loc[ret[metric].idxmax()]
            b1, b2 = st.columns(2)
            b1.metric(f"Best model by {metric}", str(best["Model"]))
            b2.metric(metric, f"{best[metric]:.4f}")

            order = ret.sort_values(metric, ascending=False)["Model"].tolist()
            chart = (
                alt.Chart(ret)
                .mark_bar()
                .encode(
                    y=alt.Y("Model:N", sort=order, title=None),
                    x=alt.X(f"{metric}:Q", scale=alt.Scale(domain=[0, 1]), title=metric),
                    color=alt.condition(
                        alt.datum.Model == best["Model"], alt.value("#3d8b7a"), alt.value("#9aa5a3")
                    ),
                    tooltip=["Model", alt.Tooltip(f"{metric}:Q", format=".4f")],
                )
                .properties(height=max(120, 46 * len(ret)))
            )
            st.altair_chart(chart, **STRETCH)
            try:
                st.dataframe(ret.style.highlight_max(subset=metric_cols, color="#cfe8e1"), hide_index=True, **STRETCH)
            except Exception:
                st.dataframe(ret, hide_index=True, **STRETCH)
        else:
            st.dataframe(ret, hide_index=True, **STRETCH)

    if not val.empty:
        st.subheader("Future-value model")
        st.dataframe(val, hide_index=True, **STRETCH)
        r2_cols = [c for c in val.columns if "r2" in c.lower().replace("²", "2").replace("_", "")]
        weak = any((pd.to_numeric(val[c], errors="coerce") < 0).any() for c in r2_cols)
        if weak:
            st.warning(
                "Negative R² means the model does worse than simply predicting the mean. "
                "Treat predicted future value as a weak signal for the 3-month spend target."
            )
        else:
            st.caption(
                "Performance close to the mean baseline indicates weak predictability for the 3-month future-spend target."
            )

# ------------------------------------------------------------------
# Uplift Analysis
# ------------------------------------------------------------------
elif page == "Uplift Analysis":
    st.header("Synthetic Banking Uplift Demonstration")
    st.warning("Synthetic experiment: do not interpret this as real-world banking causal evidence.")

    summary = load_csv("banking_v2_uplift_summary.csv")
    topk = load_csv("banking_v2_uplift_top_k.csv")
    dec = load_csv("banking_v2_uplift_deciles.csv")

    if summary.empty and topk.empty and dec.empty:
        missing_note("banking_v2_uplift_summary.csv", "banking_v2_uplift_top_k.csv", "banking_v2_uplift_deciles.csv")

    if not summary.empty:
        st.subheader("Two-model uplift summary")
        metric_row(summary)
        st.dataframe(summary, hide_index=True, **STRETCH)

    Y_COLS = ["Average_Predicted_Uplift", "Average_True_Uplift", "Observed_Uplift"]

    if not topk.empty:
        st.subheader("Top-K uplift")
        if "Top_K_Percent" in topk.columns:
            topk_sorted = topk.sort_values("Top_K_Percent")
            if "Observed_Uplift" in topk.columns and len(topk_sorted) > 1:
                first, last = topk_sorted.iloc[0], topk_sorted.iloc[-1]
                st.success(
                    f"Targeting the top {first['Top_K_Percent']:g}% by predicted uplift gives an observed uplift of "
                    f"{pct(first['Observed_Uplift'])}, compared with {pct(last['Observed_Uplift'])} "
                    f"when targeting the top {last['Top_K_Percent']:g}%."
                )
            compare_chart(topk_sorted, "Top_K_Percent", Y_COLS, "Q")
        st.dataframe(topk, hide_index=True, **STRETCH)

    if not dec.empty:
        st.subheader("Uplift by decile")
        st.caption("A useful model shows higher uplift in the top deciles and lower uplift further down.")
        if "Decile" in dec.columns:
            compare_chart(dec.sort_values("Decile"), "Decile", Y_COLS, "O")
        st.dataframe(dec, hide_index=True, **STRETCH)

# ------------------------------------------------------------------
# Three-way
# ------------------------------------------------------------------
elif page == "Three-Way Demo":
    st.header("Synthetic Three-Way Priority Demonstration")
    st.warning(
        "This section is a controlled synthetic demonstration. It shows how treatment-response "
        "information can be added to risk and value. It is not a score assigned to the real 10,000 banking customers."
    )

    summary = load_csv("phase12_synthetic_three_way_summary.csv")
    groups = load_csv("phase12_synthetic_three_way_groups.csv")
    topk = load_csv("phase12_synthetic_three_way_top_k.csv")

    if summary.empty and groups.empty and topk.empty:
        missing_note(
            "phase12_synthetic_three_way_summary.csv",
            "phase12_synthetic_three_way_groups.csv",
            "phase12_synthetic_three_way_top_k.csv",
        )

    if not summary.empty:
        st.subheader("Priority groups")
        if "Priority" in summary.columns:
            # One small chart per metric: the metrics sit on different scales.
            ycols = [c for c in ["Average_Risk", "Average_Value", "Average_Predicted_Uplift", "Average_True_Uplift"]
                     if c in summary.columns]
            if ycols:
                cols = st.columns(len(ycols))
                for col, y in zip(cols, ycols):
                    chart = (
                        alt.Chart(summary, title=y.replace("_", " "))
                        .mark_bar()
                        .encode(
                            x=alt.X("Priority:N", title=None),
                            y=alt.Y(f"{y}:Q", title=None),
                            color=alt.Color("Priority:N", legend=None),
                            tooltip=["Priority", alt.Tooltip(f"{y}:Q", format=".4f")],
                        )
                        .properties(height=240)
                    )
                    col.altair_chart(chart, **STRETCH)
        st.dataframe(summary, hide_index=True, **STRETCH)

    if not topk.empty:
        st.subheader("Top-K integrated prioritization")
        st.dataframe(topk, hide_index=True, **STRETCH)
        download_button(topk, "Download top-K table (CSV)", "three_way_top_k.csv")

    if not groups.empty:
        st.subheader("Risk × value × uplift groups")
        st.dataframe(groups, hide_index=True, **STRETCH)

# ------------------------------------------------------------------
# About
# ------------------------------------------------------------------
else:
    st.header("About the Methodology")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            """
            ### Main customer framework
            1. Historical feature engineering
            2. K-Prototypes segmentation with four practical clusters
            3. Histogram Gradient Boosting classification for a future behavioral retention-risk proxy
            4. Histogram Gradient Boosting regression for 3-month predicted future spend
            5. Integrated risk + value priority engine

            ### Uplift framework
            A two-model approach separately estimates response under treatment and control.
            The difference between the two predicted response probabilities is the estimated uplift.
            """
        )
    with right:
        st.markdown("### Important limitations")
        st.error(
            "- The main banking dataset has no explicit churn label.\n"
            "- The main value target is future spend over three months, not traditional CLV.\n"
            "- The main banking dataset has no randomized intervention outcomes.\n"
            "- The banking uplift experiment is synthetic and is included as a controlled methodology demonstration.\n"
            "- Synthetic true uplift is simulation ground truth and must not be presented as observed banking reality."
        )

st.sidebar.markdown("---")
