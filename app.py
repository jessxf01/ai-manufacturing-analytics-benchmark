import io
import math
import re
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="InsightLab — Data Analysis Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {font-size: 2.4rem; font-weight: 750; margin-bottom: .15rem;}
    .sub-header {color: #667085; margin-bottom: 1.5rem;}
    .insight-card {
        padding: 1rem 1.1rem; border: 1px solid #E4E7EC;
        border-radius: 12px; background: #FFFFFF; margin-bottom: .7rem;
    }
    .insight-title {font-weight: 700; margin-bottom: .35rem;}
    .small-muted {color: #667085; font-size: .88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-header">📊 InsightLab</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Upload your Excel/CSV data and generate deep, interactive analytical insights.</div>',
    unsafe_allow_html=True,
)

# -----------------------------
# Helpers
# -----------------------------
def human_number(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    if abs(value) >= 1_000_000_000:
        return f"{value/1_000_000_000:.2f}B"
    if abs(value) >= 1_000_000:
        return f"{value/1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"{value/1_000:.2f}K"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


def clean_column_names(df):
    df = df.copy()
    original = list(df.columns)
    cleaned = []
    seen = {}
    for col in original:
        name = re.sub(r"\s+", " ", str(col)).strip()
        if not name:
            name = "Unnamed"
        base = name
        count = seen.get(base, 0)
        if count:
            name = f"{base}_{count+1}"
        seen[base] = count + 1
        cleaned.append(name)
    df.columns = cleaned
    return df


def detect_date_columns(df):
    candidates = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            candidates.append(col)
            continue
        if df[col].dtype == "object":
            sample = df[col].dropna().astype(str).head(300)
            if len(sample) >= 5:
                parsed = pd.to_datetime(sample, errors="coerce")
                if parsed.notna().mean() >= 0.75:
                    candidates.append(col)
    return candidates


def prepare_dates(df):
    df = df.copy()
    date_cols = detect_date_columns(df)
    for col in date_cols:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df, date_cols


def numeric_columns(df):
    return list(df.select_dtypes(include=np.number).columns)


def categorical_columns(df):
    return list(df.select_dtypes(include=["object", "category", "bool"]).columns)


def insight_card(title, body, level="Insight"):
    icon = {"Critical": "🔴", "Warning": "🟠", "Positive": "🟢", "Insight": "💡"}.get(level, "💡")
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">{icon} {title}</div>
            <div>{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_insights(df, date_cols):
    insights = []

    rows, cols = df.shape
    missing = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    total_cells = max(rows * cols, 1)
    missing_pct = missing / total_cells * 100

    if missing_pct >= 20:
        insights.append(
            ("Data quality risk",
             f"{missing_pct:.1f}% of all cells are missing. This is high enough to materially affect aggregation, modeling, and visualization. Investigate whether missingness is systematic rather than random.",
             "Critical")
        )
    elif missing_pct >= 5:
        insights.append(
            ("Missing-data signal",
             f"{missing_pct:.1f}% of cells are missing. Consider imputation, exclusion rules, or source-system validation before using the affected fields for decision-making.",
             "Warning")
        )
    else:
        insights.append(
            ("Data completeness",
             f"Overall missingness is {missing_pct:.1f}%, which is relatively low. Continue checking high-missing individual columns because aggregate completeness can hide localized problems.",
             "Positive")
        )

    if duplicate_rows > 0:
        pct = duplicate_rows / max(rows, 1) * 100
        insights.append(
            ("Duplicate records",
             f"{duplicate_rows:,} duplicate rows were detected ({pct:.1f}% of records). If each row should represent a unique event/entity, duplicates may inflate totals and distort trend analysis.",
             "Warning")
        )

    nums = numeric_columns(df)
    cats = categorical_columns(df)

    if nums:
        for col in nums[:8]:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) < 10:
                continue
            mean, median = s.mean(), s.median()
            std = s.std()
            if mean != 0 and abs(mean - median) / abs(mean) > 0.25:
                direction = "above" if mean > median else "below"
                insights.append(
                    ("Distribution asymmetry",
                     f"'{col}' has a mean of {human_number(mean)} versus a median of {human_number(median)}. The mean is materially {direction} the median, suggesting skewness and/or influential observations.",
                     "Insight")
                )

            q1, q3 = s.quantile(.25), s.quantile(.75)
            iqr = q3 - q1
            if iqr > 0:
                outliers = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
                out_pct = outliers / len(s) * 100
                if out_pct >= 5:
                    insights.append(
                        ("Outlier concentration",
                         f"'{col}' contains approximately {out_pct:.1f}% IQR-based outliers. Review extreme records before interpreting averages or building predictive models.",
                         "Warning")
                    )

    if len(nums) >= 2:
        corr = df[nums].corr(numeric_only=True)
        pairs = []
        for i, a in enumerate(nums):
            for b in nums[i+1:]:
                value = corr.loc[a, b]
                if pd.notna(value):
                    pairs.append((abs(value), value, a, b))
        pairs.sort(reverse=True)
        if pairs:
            _, value, a, b = pairs[0]
            strength = "strong" if abs(value) >= .7 else "moderate" if abs(value) >= .4 else "weak"
            direction = "positive" if value > 0 else "negative"
            insights.append(
                ("Relationship between variables",
                 f"The strongest observed numeric relationship is between '{a}' and '{b}' with a {strength} {direction} correlation (r={value:.2f}). Correlation is not causation, but this pair is a useful candidate for deeper investigation.",
                 "Insight")
            )

    if cats and nums:
        for cat in cats[:5]:
            nunique = df[cat].nunique(dropna=True)
            if 2 <= nunique <= 100:
                value_col = nums[0]
                grouped = df.groupby(cat, dropna=False)[value_col].agg(["sum", "count"]).sort_values("sum", ascending=False)
                if len(grouped) >= 2:
                    top_name = str(grouped.index[0])
                    top_val = grouped.iloc[0]["sum"]
                    total = grouped["sum"].sum()
                    share = (top_val / total * 100) if total else 0
                    if share >= 50:
                        insights.append(
                            ("Category concentration",
                             f"'{top_name}' contributes about {share:.1f}% of total '{value_col}' across '{cat}'. The distribution is highly concentrated, so changes in this segment may disproportionately affect overall results.",
                             "Warning")
                        )

    if date_cols and nums:
        dcol = date_cols[0]
        vcol = nums[0]
        temp = df[[dcol, vcol]].dropna().sort_values(dcol)
        if len(temp) >= 10:
            freq = "M"
            ts = temp.set_index(dcol)[vcol].resample(freq).sum()
            ts = ts.dropna()
            if len(ts) >= 4:
                first = ts.iloc[:max(1, len(ts)//3)].mean()
                last = ts.iloc[-max(1, len(ts)//3):].mean()
                if first != 0:
                    change = (last - first) / abs(first) * 100
                    if change >= 10:
                        insights.append(
                            ("Positive trend",
                             f"'{vcol}' shows an estimated {change:.1f}% increase between the early and recent periods based on monthly aggregated values. Validate whether the movement reflects sustained growth, seasonality, or a change in data volume.",
                             "Positive")
                        )
                    elif change <= -10:
                        insights.append(
                            ("Declining trend",
                             f"'{vcol}' shows an estimated {abs(change):.1f}% decline between the early and recent periods. Investigate operational, commercial, seasonal, or data-capture drivers behind the movement.",
                             "Warning")
                        )

    if not insights:
        insights.append(
            ("Initial assessment",
             "No high-confidence automated signal crossed the current thresholds. Use the interactive charts and filters below to explore the dataset in more detail.",
             "Insight")
        )

    return insights


# -----------------------------
# Sidebar upload
# -----------------------------
with st.sidebar:
    st.header("📁 Data Source")
    uploaded = st.file_uploader(
        "Upload Excel or CSV",
        type=["xlsx", "xls", "csv"],
        help="Upload a structured dataset with headers in the first row.",
    )

    st.divider()
    st.caption("Supported analysis")
    st.caption("✓ Data profiling")
    st.caption("✓ Trend analysis")
    st.caption("✓ Bubble chart")
    st.caption("✓ Box plot & outliers")
    st.caption("✓ Correlation")
    st.caption("✓ Segmentation")
    st.caption("✓ Automated deep insights")

if uploaded is None:
    st.info("Upload an Excel or CSV file from the sidebar to start the analysis.")
    st.markdown(
        """
        ### What this platform does
        1. Profiles the uploaded dataset.
        2. Detects numerical, categorical, and date fields.
        3. Builds interactive advanced visualizations.
        4. Detects trends, outliers, concentration, correlations, and data-quality risks.
        5. Generates an automated analytical narrative that can be used as a starting point for business decisions.
        """
    )
    st.stop()

# -----------------------------
# Read data
# -----------------------------
try:
    raw = uploaded.getvalue()
    if uploaded.name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
    else:
        excel = pd.ExcelFile(io.BytesIO(raw))
        if len(excel.sheet_names) > 1:
            selected_sheet = st.sidebar.selectbox("Excel sheet", excel.sheet_names)
            df = pd.read_excel(io.BytesIO(raw), sheet_name=selected_sheet)
        else:
            df = pd.read_excel(io.BytesIO(raw))
except Exception as exc:
    st.error(f"Could not read the uploaded file: {exc}")
    st.stop()

df = clean_column_names(df)
df, date_cols = prepare_dates(df)
nums = numeric_columns(df)
cats = categorical_columns(df)

# -----------------------------
# Dataset controls
# -----------------------------
with st.sidebar:
    st.divider()
    st.header("⚙️ Analysis Controls")
    max_categories = st.slider("Max categories in categorical charts", 5, 30, 12)
    show_raw = st.checkbox("Show raw data preview", value=False)

if show_raw:
    st.subheader("Raw Data Preview")
    st.dataframe(df.head(100), use_container_width=True)

# -----------------------------
# Overview
# -----------------------------
st.header("1. Executive Overview")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", f"{len(df.columns):,}")
c3.metric("Numeric Fields", f"{len(nums):,}")
c4.metric("Categorical Fields", f"{len(cats):,}")
c5.metric("Date Fields", f"{len(date_cols):,}")

st.markdown("### Automated Deep Insights")
insights = build_insights(df, date_cols)
for title, body, level in insights:
    insight_card(title, body, level)

# -----------------------------
# Data Quality
# -----------------------------
st.header("2. Data Quality & Profiling")
q1, q2 = st.columns(2)

with q1:
    missing_df = (
        df.isna().sum()
        .rename("missing")
        .to_frame()
        .assign(
            missing_pct=lambda x: x["missing"] / max(len(df), 1) * 100
        )
        .sort_values("missing", ascending=False)
    )
    st.subheader("Missing Values by Column")
    st.dataframe(
        missing_df.style.format({"missing_pct": "{:.2f}%"}),
        use_container_width=True,
    )

with q2:
    st.subheader("Column Data Types")
    dtype_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(df[c].dtype) for c in df.columns],
            "Unique Values": [df[c].nunique(dropna=True) for c in df.columns],
            "Missing": [df[c].isna().sum() for c in df.columns],
        }
    )
    st.dataframe(dtype_df, use_container_width=True)

st.subheader("Descriptive Statistics")
if nums:
    st.dataframe(df[nums].describe().T, use_container_width=True)
else:
    st.info("No numeric columns detected.")

# -----------------------------
# Trend Analysis
# -----------------------------
st.header("3. Trend & Time-Series Analysis")
if date_cols and nums:
    dcol = st.selectbox("Date field", date_cols)
    trend_metric = st.selectbox("Metric", nums)

    trend_df = df[[dcol, trend_metric]].dropna().copy().sort_values(dcol)
    trend_df["Month"] = trend_df[dcol].dt.to_period("M").dt.to_timestamp()
    monthly = trend_df.groupby("Month", as_index=False)[trend_metric].agg(["sum", "mean", "count"]).reset_index()

    metric_mode = st.radio(
        "Aggregation",
        ["sum", "mean", "count"],
        horizontal=True,
    )
    fig = px.line(
        monthly,
        x="Month",
        y=metric_mode,
        markers=True,
        title=f"{metric_mode.title()} of {trend_metric} over time",
    )
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    if len(monthly) >= 2:
        recent = monthly[metric_mode].iloc[-1]
        previous = monthly[metric_mode].iloc[-2]
        if previous != 0:
            pct = (recent - previous) / abs(previous) * 100
            st.info(
                f"Latest period changed by **{pct:+.2f}%** versus the previous period "
                f"({human_number(previous)} → {human_number(recent)})."
            )
else:
    st.info("Trend analysis requires at least one detected date field and one numeric field.")

# -----------------------------
# Distribution & Box Plot
# -----------------------------
st.header("4. Distribution, Box Plot & Outlier Analysis")
if nums:
    selected_num = st.selectbox("Numeric field", nums, key="box_numeric")

    b1, b2 = st.columns(2)
    with b1:
        fig_box = px.box(
            df,
            y=selected_num,
            points="outliers",
            title=f"Box Plot — {selected_num}",
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with b2:
        fig_hist = px.histogram(
            df,
            x=selected_num,
            nbins=40,
            marginal="box",
            title=f"Distribution — {selected_num}",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    s = df[selected_num].dropna()
    if len(s):
        q1, q3 = s.quantile(.25), s.quantile(.75)
        iqr = q3 - q1
        outlier_mask = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
        st.write(
            f"**IQR outliers:** {int(outlier_mask.sum()):,} "
            f"({outlier_mask.mean()*100:.2f}% of non-null values)."
        )
else:
    st.info("No numeric fields available for distribution analysis.")

# -----------------------------
# Correlation
# -----------------------------
st.header("5. Correlation & Relationship Analysis")
if len(nums) >= 2:
    corr = df[nums].corr()
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="Numeric Correlation Matrix",
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    scatter_cols = st.columns(2)
    with scatter_cols[0]:
        x_col = st.selectbox("X-axis", nums, index=0)
    with scatter_cols[1]:
        y_index = 1 if len(nums) > 1 else 0
        y_col = st.selectbox("Y-axis", nums, index=y_index)

    fig_scatter = px.scatter(
        df,
        x=x_col,
        y=y_col,
        trendline="ols",
        opacity=.65,
        title=f"{x_col} vs {y_col}",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
else:
    st.info("At least two numeric fields are required for correlation analysis.")

# -----------------------------
# Bubble Chart
# -----------------------------
st.header("6. Advanced Visualization — Bubble Chart")
if len(nums) >= 3:
    bx, by, bs = st.columns(3)
    bubble_x = bx.selectbox("Bubble X", nums, index=0, key="bubble_x")
    bubble_y = by.selectbox("Bubble Y", nums, index=min(1, len(nums)-1), key="bubble_y")
    bubble_size = bs.selectbox("Bubble Size", nums, index=min(2, len(nums)-1), key="bubble_size")

    color_col = None
    if cats:
        color_col = st.selectbox("Bubble Color / Segment", ["None"] + cats, key="bubble_color")
        if color_col == "None":
            color_col = None

    bubble_df = df[[c for c in [bubble_x, bubble_y, bubble_size, color_col] if c]].dropna()
    if len(bubble_df) > 2000:
        bubble_df = bubble_df.sample(2000, random_state=42)

    fig_bubble = px.scatter(
        bubble_df,
        x=bubble_x,
        y=bubble_y,
        size=bubble_size,
        color=color_col,
        hover_data=bubble_df.columns,
        size_max=55,
        title=f"Bubble Analysis: {bubble_x} × {bubble_y} × {bubble_size}",
    )
    st.plotly_chart(fig_bubble, use_container_width=True)
else:
    st.info("At least three numeric fields are required for a meaningful bubble chart.")

# -----------------------------
# Category / Segment Analysis
# -----------------------------
st.header("7. Category & Segment Analysis")
if cats and nums:
    sc1, sc2 = st.columns(2)
    segment_col = sc1.selectbox("Segment / Category", cats, key="segment")
    segment_metric = sc2.selectbox("Metric", nums, key="segment_metric")

    grouped = (
        df.groupby(segment_col, dropna=False)[segment_metric]
        .agg(["sum", "mean", "count"])
        .reset_index()
        .sort_values("sum", ascending=False)
        .head(max_categories)
    )

    fig_bar = px.bar(
        grouped,
        x=segment_col,
        y="sum",
        hover_data=["mean", "count"],
        title=f"Top {max_categories} {segment_col} segments by total {segment_metric}",
    )
    fig_bar.update_xaxes(categoryorder="total descending")
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Segment Performance Table")
    display_grouped = grouped.rename(
        columns={"sum": "Total", "mean": "Average", "count": "Records"}
    )
    st.dataframe(display_grouped, use_container_width=True)
else:
    st.info("Category analysis requires at least one categorical and one numeric field.")

# -----------------------------
# Pareto / concentration
# -----------------------------
st.header("8. Concentration & Pareto Analysis")
if cats and nums:
    p1, p2 = st.columns(2)
    pareto_cat = p1.selectbox("Category", cats, key="pareto_cat")
    pareto_metric = p2.selectbox("Value", nums, key="pareto_metric")

    pareto = (
        df.groupby(pareto_cat, dropna=False)[pareto_metric]
        .sum()
        .sort_values(ascending=False)
        .head(max_categories)
        .reset_index()
    )
    pareto["cumulative_pct"] = pareto[pareto_metric].cumsum() / pareto[pareto_metric].sum() * 100

    fig_pareto = go.Figure()
    fig_pareto.add_trace(
        go.Bar(
            x=pareto[pareto_cat].astype(str),
            y=pareto[pareto_metric],
            name="Value",
        )
    )
    fig_pareto.add_trace(
        go.Scatter(
            x=pareto[pareto_cat].astype(str),
            y=pareto["cumulative_pct"],
            name="Cumulative %",
            yaxis="y2",
            mode="lines+markers",
        )
    )
    fig_pareto.update_layout(
        title=f"Pareto Concentration — {pareto_metric} by {pareto_cat}",
        yaxis=dict(title=pareto_metric),
        yaxis2=dict(title="Cumulative %", overlaying="y", side="right", range=[0, 105]),
        xaxis_tickangle=-45,
    )
    st.plotly_chart(fig_pareto, use_container_width=True)

# -----------------------------
# Numeric relationship matrix
# -----------------------------
st.header("9. Advanced Metric Explorer")
if nums:
    metric_a = st.selectbox("Metric A", nums, key="metric_a")
    metric_b = st.selectbox("Metric B", nums, index=min(1, len(nums)-1), key="metric_b")

    summary = {
        "Metric A": metric_a,
        "Metric B": metric_b,
        "A Mean": df[metric_a].mean(),
        "A Median": df[metric_a].median(),
        "B Mean": df[metric_b].mean(),
        "B Median": df[metric_b].median(),
        "A Std Dev": df[metric_a].std(),
        "B Std Dev": df[metric_b].std(),
        "Correlation": df[[metric_a, metric_b]].corr().iloc[0, 1],
    }
    st.dataframe(pd.DataFrame([summary]).T.rename(columns={0: "Value"}), use_container_width=True)

# -----------------------------
# Download
# -----------------------------
st.header("10. Export")
insight_export = pd.DataFrame(
    [{"Type": level, "Insight": f"{title}: {body}"} for title, body, level in insights]
)

csv_bytes = insight_export.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download Generated Insights (CSV)",
    data=csv_bytes,
    file_name="generated_insights.csv",
    mime="text/csv",
)

profile = pd.DataFrame(
    {
        "Column": df.columns,
        "Data Type": [str(df[c].dtype) for c in df.columns],
        "Non-Null": [df[c].notna().sum() for c in df.columns],
        "Missing": [df[c].isna().sum() for c in df.columns],
        "Unique": [df[c].nunique(dropna=True) for c in df.columns],
    }
)
profile_bytes = profile.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download Data Profile (CSV)",
    data=profile_bytes,
    file_name="data_profile.csv",
    mime="text/csv",
)

st.divider()
st.caption(
    f"InsightLab • Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} • "
    "Automated insights are analytical signals and should be validated against business context."
)
