# ==========================================================
# Machine Learning Based Buyer Segmentation
# & Investment Profiling for Real Estate Market Intelligence
# ==========================================================

# ===========================
# Import Libraries
# ===========================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# ===========================
# Page Configuration
# ===========================

st.set_page_config(
    page_title="Buyer Segmentation Dashboard",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===========================
# Dashboard Title
# ===========================

st.title("🏠 Buyer Segmentation & Investment Profiling Dashboard")

st.markdown("""
### Machine Learning Based Buyer Segmentation for Real Estate Market Intelligence
""")

st.markdown("---")

# ===========================
# Load Dataset
# ===========================

@st.cache_data
def load_data():
    df = pd.read_csv("Buyer_Segmentation_Final.csv")
    return df

df = load_data()

# ===========================
# Load Trained Model
# ===========================

@st.cache_resource
def load_model():
    model = joblib.load("buyer_segmentation_model.pkl")
    return model

model = load_model()

# ===========================
# Dataset Preview
# ===========================

st.subheader("📋 Buyer Dataset Preview")

st.dataframe(df.head())

st.markdown("---")

# ==========================================================
# PART 2 : KPI Dashboard
# ==========================================================

st.subheader("📊 Dashboard Overview")

# ===========================
# Calculate KPIs
# ===========================

total_buyers = len(df)

total_segments = df["Buyer_Segment"].nunique()

average_sale_price = round(df["sale_price"].mean(), 2)

average_satisfaction = round(df["satisfaction_score"].mean(), 2)

average_age = round(df["Age"].mean(), 1)

investment_buyers = len(df[df["acquisition_purpose_Investment"] == 1])

loan_buyers = len(df[df["loan_applied"] == 1])

# ===========================
# KPI Cards - Row 1
# ===========================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="👥 Total Buyers",
        value=f"{total_buyers:,}"
    )

with col2:
    st.metric(
        label="🏷 Buyer Segments",
        value=total_segments
    )

with col3:
    st.metric(
        label="💰 Avg Sale Price",
        value=f"${average_sale_price:,.0f}"
    )

with col4:
    st.metric(
        label="⭐ Avg Satisfaction",
        value=average_satisfaction
    )

# ===========================
# KPI Cards - Row 2
# ===========================

col5, col6, col7 = st.columns(3)

with col5:
    st.metric(
        label="🎯 Investment Buyers",
        value=investment_buyers
    )

with col6:
    st.metric(
        label="🏦 Loan Applicants",
        value=loan_buyers
    )

with col7:
    st.metric(
        label="🎂 Average Age",
        value=average_age
    )

st.markdown("---")

# ==========================================================
# PART 3 : Interactive Charts
# ==========================================================

st.header("📊 Buyer Segmentation Analytics")

# -----------------------------
# Row 1
# -----------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("Buyer Segment Distribution")

    fig = px.histogram(
        df,
        x="Buyer_Segment",
        color="Buyer_Segment",
        title="Buyer Segments"
    )

    st.plotly_chart(fig, use_container_width=True)


with col2:

    st.subheader("Cluster Distribution")

    fig = px.histogram(
        df,
        x="Cluster",
        color="Cluster",
        title="Machine Learning Clusters"
    )

    st.plotly_chart(fig, use_container_width=True)


# -----------------------------
# Row 2
# -----------------------------

col3, col4 = st.columns(2)

with col3:

    st.subheader("Sale Price by Buyer Segment")

    fig = px.box(
        df,
        x="Buyer_Segment",
        y="sale_price",
        color="Buyer_Segment"
    )

    st.plotly_chart(fig, use_container_width=True)


with col4:

    st.subheader("Satisfaction Score")

    fig = px.box(
        df,
        x="Buyer_Segment",
        y="satisfaction_score",
        color="Buyer_Segment"
    )

    st.plotly_chart(fig, use_container_width=True)


# -----------------------------
# Row 3
# -----------------------------

col5, col6 = st.columns(2)

with col5:

    st.subheader("Loan Applied")

    loan = df["loan_applied"].value_counts().reset_index()

    loan.columns = ["Loan", "Count"]

    fig = px.pie(
        loan,
        names="Loan",
        values="Count",
        hole=0.5
    )

    st.plotly_chart(fig, use_container_width=True)


with col6:

    st.subheader("Age Group Distribution")

    age = px.histogram(
        df,
        x="Age",
        nbins=20,
        color="Buyer_Segment"
    )

    st.plotly_chart(age, use_container_width=True)

st.markdown("---")

# ==========================================================
# PART 4 : Buyer Segment Analysis
# ==========================================================

st.header("👥 Buyer Segment Analysis")

# ----------------------------------------------------------
# Buyer Segment Count
# ----------------------------------------------------------

st.subheader("Buyer Segment Count")

segment_count = (
    df["Buyer_Segment"]
    .value_counts()
    .reset_index()
)

segment_count.columns = ["Buyer Segment", "Count"]

fig = px.bar(
    segment_count,
    x="Buyer Segment",
    y="Count",
    color="Buyer Segment",
    text="Count",
    title="Number of Buyers in Each Segment"
)

st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# Average Sale Price by Segment
# ----------------------------------------------------------

st.subheader("Average Sale Price by Buyer Segment")

avg_price = (
    df.groupby("Buyer_Segment")["sale_price"]
    .mean()
    .reset_index()
)

fig = px.bar(
    avg_price,
    x="Buyer_Segment",
    y="sale_price",
    color="Buyer_Segment",
    text_auto=".2s",
    title="Average Sale Price"
)

st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# Average Satisfaction by Segment
# ----------------------------------------------------------

st.subheader("Average Satisfaction Score")

avg_sat = (
    df.groupby("Buyer_Segment")["satisfaction_score"]
    .mean()
    .reset_index()
)

fig = px.bar(
    avg_sat,
    x="Buyer_Segment",
    y="satisfaction_score",
    color="Buyer_Segment",
    text_auto=".2f",
    title="Average Satisfaction Score"
)

st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# Investment Buyers
# ----------------------------------------------------------

st.subheader("Investment Buyers")

investment = (
    df.groupby("Buyer_Segment")["acquisition_purpose_Investment"]
    .sum()
    .reset_index()
)

fig = px.bar(
    investment,
    x="Buyer_Segment",
    y="acquisition_purpose_Investment",
    color="Buyer_Segment",
    title="Investment Buyers by Segment"
)

st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# Individual Buyers
# ----------------------------------------------------------

st.subheader("Individual Buyers")

individual = (
    df.groupby("Buyer_Segment")["client_type_Individual"]
    .sum()
    .reset_index()
)

fig = px.bar(
    individual,
    x="Buyer_Segment",
    y="client_type_Individual",
    color="Buyer_Segment",
    title="Individual Buyers by Segment"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ==========================================================
# PART 5 : PCA & Cluster Insights
# ==========================================================

st.header("📌 PCA Visualization & Cluster Insights")

# ----------------------------------------------------------
# PCA Scatter Plot
# ----------------------------------------------------------

st.subheader("PCA Visualization of Buyer Clusters")

fig = px.scatter(
    df,
    x="PCA1",
    y="PCA2",
    color=df["Cluster"].astype(str),
    hover_data=["Buyer_Segment"],
    title="Buyer Segments using PCA"
)

st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# Hierarchical Cluster Distribution
# ----------------------------------------------------------

st.subheader("Hierarchical Cluster Distribution")

hierarchical = (
    df["Hierarchical_Cluster"]
    .value_counts()
    .reset_index()
)

hierarchical.columns = ["Cluster", "Count"]

fig = px.bar(
    hierarchical,
    x="Cluster",
    y="Count",
    color="Cluster",
    text="Count",
    title="Hierarchical Cluster Distribution"
)

st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------
# Cluster Summary
# ----------------------------------------------------------

st.subheader("Cluster Summary")

cluster_summary = df.groupby("Cluster").agg({

    "sale_price":"mean",

    "Age":"mean",

    "satisfaction_score":"mean"

}).round(2)

st.dataframe(cluster_summary)

# ----------------------------------------------------------
# Buyer Segment Summary
# ----------------------------------------------------------

st.subheader("Buyer Segment Summary")

segment_summary = df.groupby("Buyer_Segment").agg({

    "sale_price":"mean",

    "Age":"mean",

    "satisfaction_score":"mean"

}).round(2)

st.dataframe(segment_summary)

# ----------------------------------------------------------
# Cluster Insights
# ----------------------------------------------------------

st.subheader("Business Insights")

for segment in sorted(df["Buyer_Segment"].dropna().astype(str).unique()):
    
    temp = df[df["Buyer_Segment"] == segment]

    avg_price = temp["sale_price"].mean()

    avg_age = temp["Age"].mean()

    avg_sat = temp["satisfaction_score"].mean()

    st.success(f"""
### {segment}

• Average Sale Price : ${avg_price:,.2f}

• Average Age : {avg_age:.1f} Years

• Average Satisfaction : {avg_sat:.2f}

""")

st.markdown("---")

# ==========================================================
# PART 6 : Recommendations, Footer & Final Dashboard
# ==========================================================

st.header("🎯 Business Recommendations")

st.info("""
### Recommendation 1
Focus marketing campaigns on high-value buyer segments identified by the clustering model.
""")

st.info("""
### Recommendation 2
Provide personalized property recommendations based on Buyer Segment and investment behavior.
""")

st.info("""
### Recommendation 3
Offer customized financing plans for buyers with higher loan application rates.
""")

st.info("""
### Recommendation 4
Develop premium investment packages for high-value investors and luxury buyers.
""")

st.info("""
### Recommendation 5
Expand marketing campaigns in regions with high-performing buyer segments.
""")

st.markdown("---")

# ==========================================================
# Project Conclusion
# ==========================================================

st.header("📌 Project Conclusion")

st.success("""
This Machine Learning-based Buyer Segmentation system successfully identifies hidden buyer groups using clustering algorithms.

The dashboard enables:

✔ Buyer Segmentation

✔ Investment Profiling

✔ Cluster Analysis

✔ Customer Satisfaction Analysis

✔ Sale Price Analysis

✔ PCA Visualization

✔ Interactive Business Intelligence Dashboard

The project helps real estate companies improve marketing strategy, customer targeting, and investment decision-making.
""")

st.markdown("---")

# ==========================================================
# Project Information
# ==========================================================

st.header("📖 Project Information")

st.write("**Project Title:** Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence")

st.write("**Organization:** Unified Mentor")

st.write("**Domain:** Machine Learning | Data Analytics | Business Intelligence")

st.write("**Algorithms Used:**")
st.write("- K-Means Clustering")
st.write("- Hierarchical Clustering")
st.write("- Principal Component Analysis (PCA)")

st.write("**Tools & Technologies:**")
st.write("- Python")
st.write("- Pandas")
st.write("- Scikit-learn")
st.write("- Plotly")
st.write("- Streamlit")

st.markdown("---")

# ==========================================================
# Footer
# ==========================================================

st.markdown(
"""
---
<center>

### 🏠 Buyer Segmentation Dashboard

Developed using **Python**, **Machine Learning**, **Streamlit**, and **Plotly**

© 2026 All Rights Reserved

</center>
""",
unsafe_allow_html=True
)