import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Reinsurance Risk Dashboard",
    page_icon="🌪️",
    layout="wide"
)

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #fafafa; }
    .stMetric { background-color: #262730; padding: 10px; border-radius: 5px; }
    h1, h2, h3 { color: #4facfe; }
    </style>
    """, unsafe_allow_html=True)

# --- 1. DATA GENERATION ENGINE (SIMULATION) ---
# We simulate 20 years of data to show the correlation between Disasters and Financials
@st.cache_data
def generate_data():
    years = np.arange(2003, 2024)
    
    # Simulate Global Catastrophe Data (Random spikes for major events like Katrina, Ian, etc.)
    # Base baseline + random noise + occasional massive spikes
    cat_activity = np.random.normal(50, 10, len(years)) 
    # Add spikes for specific "bad years" (e.g., 2005 Katrina, 2011 Japan/Thai, 2017 HIM)
    cat_activity[2] += 60  # 2005
    cat_activity[8] += 50  # 2011
    cat_activity[14] += 80 # 2017
    
    global_insured_losses = cat_activity # In Billions USD

    # Simulate Reinsurer Financials (Correlated to Catastrophe Data)
    # If Cat Losses are high -> Combined Ratio goes UP (Bad), Net Income goes DOWN
    base_combined_ratio = 90.0 # Profitable baseline
    
    # Sensitivity: How much the company bleeds when disaster strikes
    sensitivity = 0.4 
    
    combined_ratio = base_combined_ratio + (global_insured_losses - 50) * sensitivity + np.random.normal(0, 2, len(years))
    
    # Net Income (Inverted relationship to Combined Ratio)
    net_income = 2000 - (combined_ratio - 90) * 150 + np.random.normal(0, 100, len(years))

    df = pd.DataFrame({
        "Year": years,
        "Global Insured Losses ($B)": global_insured_losses.round(1),
        "Combined Ratio (%)": combined_ratio.round(1),
        "Net Income ($M)": net_income.round(0),
        "ROE (%)": (net_income / 15000 * 100).round(1) # Assumed Equity base
    })
    return df

df = generate_data()

# --- 2. AI ANALYSIS ENGINE ---
def run_ai_analysis(df):
    # Prepare data for regression
    X = df[["Global Insured Losses ($B)"]]
    y = df["Combined Ratio (%)"]
    
    model = LinearRegression()
    model.fit(X, y)
    
    sensitivity_score = model.coef_[0]
    r_squared = model.score(X, y)
    
    return sensitivity_score, r_squared, model

sensitivity, r2, model = run_ai_analysis(df)

# --- 3. DASHBOARD LAYOUT ---
st.title("🌪️ Catastrophe-to-Capital Dashboard")
st.markdown("### AI-Enabled Analysis of Natural Disaster Impact on Reinsurance Profitability")

# Sidebar for Inputs
with st.sidebar:
    st.header("⚙️ Simulation Settings")
    st.info("This dashboard simulates a mid-sized global reinsurer.")
    
    display_mode = st.radio("Display Metric:", ["Combined Ratio (%)", "Net Income ($M)", "ROE (%)"])
    
    st.markdown("---")
    st.write("### AI Model Stats")
    st.write(f"**Correlation Strength (R²):** {r2:.2f}")
    if r2 > 0.5:
        st.success("High Correlation Detected")
    else:
        st.warning("Low Correlation Detected")

# Top KPI Row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg Global Cat Loss ($B)", f"${df['Global Insured Losses ($B)'].mean():.1f}B")
col2.metric("Avg Combined Ratio", f"{df['Combined Ratio (%)'].mean():.1f}%", delta_color="inverse")
col3.metric("Avg ROE", f"{df['ROE (%)'].mean():.1f}%")
col4.metric("Worst Year (Financial)", int(df.loc[df['Combined Ratio (%)'].idxmax()]['Year']))

# --- MAIN VISUALIZATION: The "Jaws" Chart ---
# Comparing Disaster Spikes vs. Financial Health
st.subheader("📉 The Impact of Catastrophes on Underwriting Performance")

fig = go.Figure()

# Bar Chart: Global Cat Losses
fig.add_trace(go.Bar(
    x=df['Year'], 
    y=df['Global Insured Losses ($B)'],
    name='Global Cat Losses ($B)',
    marker_color='rgba(255, 99, 71, 0.6)'
))

# Line Chart: Financial Metric
fig.add_trace(go.Scatter(
    x=df['Year'], 
    y=df[display_mode],
    name=display_mode,
    yaxis='y2',
    line=dict(color='#4facfe', width=3)
))

# Dual Axis Layout
fig.update_layout(
    title=f"Global Disasters vs. {display_mode}",
    yaxis=dict(title="Catastrophe Losses ($B)"),
    yaxis2=dict(title=display_mode, overlaying='y', side='right'),
    legend=dict(x=0.01, y=0.99),
    template="plotly_dark",
    height=500
)

st.plotly_chart(fig, use_container_width=True)

# --- AI INSIGHTS SECTION ---
st.markdown("---")
c1, c2 = st.columns([1, 2])

with c1:
    st.subheader("🤖 AI Risk Assessment")
    st.write("The AI regression model analyzes the sensitivity of this company's financials to natural disasters.")
    
    st.markdown(f"""
    > **AI Insight:** > For every **$10 Billion** increase in global disaster losses, 
    > this company's Combined Ratio deteriorates by **{sensitivity * 10:.1f} percentage points**.
    """)
    
    if sensitivity * 10 > 5:
        st.error("⚠️ **High Risk Exposure:** This company is heavily exposed to volatility.")
    else:
        st.success("✅ **Resilient:** This company has effective hedging/retrocession.")

with c2:
    st.subheader("Correlation Scatter Plot")
    # Interactive Scatter with Trendline
    fig_scatter = px.scatter(
        df, 
        x="Global Insured Losses ($B)", 
        y="Combined Ratio (%)",
        trendline="ols", # This draws the AI regression line
        hover_data=["Year"],
        title="AI Regression Analysis: Sensitivity Check",
        template="plotly_dark"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# Data Table
with st.expander("📂 View Underlying Financial & Catastrophe Data"):
    st.dataframe(df.style.highlight_max(axis=0, color="#5f2c2c"), use_container_width=True)