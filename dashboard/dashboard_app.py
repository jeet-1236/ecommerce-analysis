"""
The Data Detective - Streamlit Dashboard
=========================================
Interactive business intelligence dashboard for Indian e-commerce analytics.
Shows all analyses in a user-friendly format for stakeholders.

To run: streamlit run dashboard_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# Page config
st.set_page_config(
    page_title="Data Detective | E-commerce BI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        color: #FF6B35;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #004E89;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .insight-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #FF6B35;
    }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('../data/processed/indian_ecommerce_data.csv')
    df['order_date'] = pd.to_datetime(df['order_date'])
    rfm = pd.read_csv('../data/processed/rfm_segments.csv')
    scoring = pd.read_csv('../data/processed/customer_scoring.csv')
    return df, rfm, scoring

df, rfm, scoring = load_data()

# Sidebar
st.sidebar.markdown("## 🔍 The Data Detective")
st.sidebar.markdown("**Indian E-commerce Analytics**")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigation", [
    "📊 Executive Summary",
    "📈 Deep Dive Analytics",
    "🎯 Customer Insights",
    "🤖 Predictive Models",
    "🔬 Causal Analysis",
    "📋 Recommendations"
])

st.sidebar.markdown("---")
st.sidebar.markdown("### Data Overview")
st.sidebar.metric("Total Orders", f"{len(df):,}")
st.sidebar.metric("Total Customers", f"{df['customer_id'].nunique():,}")
st.sidebar.metric("Date Range", f"{df['order_date'].min().date()} to {df['order_date'].max().date()}")

# =====================================================
# PAGE 1: EXECUTIVE SUMMARY
# =====================================================
if page == "📊 Executive Summary":
    st.markdown('<p class="main-header">🔍 The Data Detective</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Indian E-commerce Business Intelligence Dashboard</p>', unsafe_allow_html=True)
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    gmv = df['order_value'].sum()
    aov = df['order_value'].mean()
    total_customers = df['customer_id'].nunique()
    total_orders = len(df)
    
    with col1:
        st.metric("💰 GMV", f"₹{gmv/10000000:.1f} Cr", help="Gross Merchandise Value")
    with col2:
        st.metric("💵 AOV", f"₹{aov:,.0f}", help="Average Order Value")
    with col3:
        st.metric("📦 Orders", f"{total_orders:,}")
    with col4:
        st.metric("👥 Customers", f"{total_customers:,}")
    
    st.markdown("---")
    
    # City Performance
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏙️ Top Cities by Revenue")
        city_rev = df.groupby('city')['order_value'].sum().sort_values(ascending=False).head(8)
        fig = px.bar(
            x=city_rev.values/100000,
            y=city_rev.index,
            orientation='h',
            labels={'x': 'Revenue (₹ Lakhs)', 'y': 'City'},
            color=city_rev.values,
            color_continuous_scale='Blues'
        )
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🎯 City Tier Distribution")
        tier_data = df.groupby('city_tier').agg({
            'order_value': 'sum',
            'order_id': 'count'
        }).reset_index()
        tier_data.columns = ['Tier', 'Revenue', 'Orders']
        
        fig = px.pie(
            tier_data,
            values='Revenue',
            names='Tier',
            title='Revenue Distribution',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    # Monthly Trend
    st.subheader("📈 Monthly Revenue Trend")
    df['month_year'] = df['order_date'].dt.to_period('M').astype(str)
    monthly = df.groupby('month_year').agg({
        'order_value': 'sum',
        'order_id': 'count'
    }).reset_index()
    monthly.columns = ['Month', 'Revenue', 'Orders']
    
    fig = go.Figure()
    fig.add_trace(go.Bar(x=monthly['Month'], y=monthly['Revenue']/100000, name='Revenue (₹ Lakhs)', 
                         marker_color='#FF6B35'))
    fig.add_trace(go.Scatter(x=monthly['Month'], y=monthly['Orders'], name='Orders', 
                            yaxis='y2', mode='lines+markers', marker_color='#004E89'))
    
    fig.update_layout(
        yaxis=dict(title='Revenue (₹ Lakhs)'),
        yaxis2=dict(title='Orders', overlaying='y', side='right'),
        hovermode='x unified',
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Key Insights
    st.markdown("### 💡 Key Insights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**🎉 Festival Impact**")
        fest_lift = (df[df['is_festival_order']==True]['order_value'].mean() / 
                     df[df['is_festival_order']==False]['order_value'].mean() - 1) * 100
        st.markdown(f"Festival orders have **{fest_lift:.0f}% higher** AOV")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**📍 Metro Dominance**")
        metro_pct = (df[df['city_tier']=='Metro']['order_value'].sum() / gmv) * 100
        st.markdown(f"Metro cities drive **{metro_pct:.0f}%** of revenue")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="insight-box">', unsafe_allow_html=True)
        st.markdown("**💳 Payment Trends**")
        top_payment = df['payment_method'].value_counts().index[0]
        top_pct = (df['payment_method'].value_counts().iloc[0] / len(df)) * 100
        st.markdown(f"**{top_payment}** dominates with **{top_pct:.0f}%** share")
        st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# PAGE 2: DEEP DIVE ANALYTICS
# =====================================================
elif page == "📈 Deep Dive Analytics":
    st.title("📈 Deep Dive Analytics")
    
    tab1, tab2, tab3 = st.tabs(["🏙️ Geographic", "🛍️ Category", "💳 Payment"])
    
    with tab1:
        st.subheader("Geographic Analysis")
        
        # AOV by Tier
        tier_aov = df.groupby('city_tier').agg({
            'order_value': ['mean', 'median', 'count']
        }).reset_index()
        tier_aov.columns = ['Tier', 'Mean AOV', 'Median AOV', 'Orders']
        
        fig = go.Figure()
        fig.add_trace(go.Bar(x=tier_aov['Tier'], y=tier_aov['Mean AOV'], 
                            name='Mean AOV', marker_color='#FF6B35'))
        fig.add_trace(go.Bar(x=tier_aov['Tier'], y=tier_aov['Median AOV'], 
                            name='Median AOV', marker_color='#004E89'))
        fig.update_layout(title="AOV by City Tier", barmode='group', height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # City comparison table
        st.subheader("City Performance Comparison")
        city_stats = df.groupby(['city', 'city_tier']).agg({
            'order_value': ['sum', 'mean', 'count']
        }).reset_index()
        city_stats.columns = ['City', 'Tier', 'Revenue', 'AOV', 'Orders']
        city_stats = city_stats.sort_values('Revenue', ascending=False)
        city_stats['Revenue'] = city_stats['Revenue'].apply(lambda x: f"₹{x/100000:.1f}L")
        city_stats['AOV'] = city_stats['AOV'].apply(lambda x: f"₹{x:,.0f}")
        st.dataframe(city_stats, use_container_width=True, hide_index=True)
    
    with tab2:
        st.subheader("Category Performance")
        
        cat_data = df.groupby('category').agg({
            'order_value': ['sum', 'mean', 'count']
        }).reset_index()
        cat_data.columns = ['Category', 'Revenue', 'AOV', 'Orders']
        cat_data = cat_data.sort_values('Revenue', ascending=False)
        
        fig = px.treemap(
            cat_data,
            path=[px.Constant("All Categories"), 'Category'],
            values='Revenue',
            color='AOV',
            color_continuous_scale='RdYlGn',
            title="Category Revenue & AOV Heatmap"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Payment Method Analysis")
        
        # Payment distribution
        payment_dist = df['payment_method'].value_counts().reset_index()
        payment_dist.columns = ['Payment Method', 'Count']
        
        fig = px.pie(payment_dist, values='Count', names='Payment Method',
                    title="Payment Method Distribution",
                    color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig, use_container_width=True)
        
        # Payment by Tier
        st.subheader("Payment Preference by City Tier")
        payment_tier = pd.crosstab(df['city_tier'], df['payment_method'], normalize='index') * 100
        
        fig = go.Figure()
        for payment in payment_tier.columns:
            fig.add_trace(go.Bar(x=payment_tier.index, y=payment_tier[payment], name=payment))
        
        fig.update_layout(
            barmode='stack',
            title="Payment Method Distribution by Tier (%)",
            yaxis_title="Percentage (%)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

# =====================================================
# PAGE 3: CUSTOMER INSIGHTS
# =====================================================
elif page == "🎯 Customer Insights":
    st.title("🎯 Customer Insights - RFM Analysis")
    
    # RFM Segment Distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Customer Segments")
        seg_counts = rfm['Segment'].value_counts().reset_index()
        seg_counts.columns = ['Segment', 'Count']
        
        fig = px.bar(seg_counts, x='Segment', y='Count',
                    color='Count', color_continuous_scale='Viridis',
                    title="Customer Distribution by Segment")
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Segment Value")
        seg_value = rfm.groupby('Segment')['Monetary'].mean().reset_index()
        seg_value = seg_value.sort_values('Monetary', ascending=False)
        
        fig = px.bar(seg_value, x='Segment', y='Monetary',
                    color='Monetary', color_continuous_scale='RdYlGn',
                    title="Average Customer Value by Segment")
        fig.update_layout(xaxis_tickangle=-45)
        fig.update_yaxes(title="Avg Lifetime Value (₹)")
        st.plotly_chart(fig, use_container_width=True)
    
    # RFM Heatmap
    st.subheader("RFM Score Heatmap")
    rfm_pivot = rfm.pivot_table(index='R_Score', columns='F_Score', values='Monetary', aggfunc='mean')
    
    fig = go.Figure(data=go.Heatmap(
        z=rfm_pivot.values,
        x=rfm_pivot.columns,
        y=rfm_pivot.index,
        colorscale='YlOrRd',
        text=rfm_pivot.values.round(0),
        texttemplate='₹%{text}',
        textfont={"size": 10}
    ))
    fig.update_layout(
        title="RFM Heatmap - Average Monetary Value",
        xaxis_title="Frequency Score",
        yaxis_title="Recency Score",
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Top Customers
    st.subheader("🏆 Top 20 High-Value Customers")
    top_customers = scoring.head(20)[['sim_customer_id', 'total_spend', 'recency', 'frequency', 
                                      'primary_tier', 'churn_risk', 'predicted_cltv']]
    top_customers.columns = ['Customer ID', 'Total Spend', 'Recency (days)', 'Frequency', 
                             'Tier', 'Churn Risk', 'Predicted CLTV']
    top_customers['Total Spend'] = top_customers['Total Spend'].apply(lambda x: f"₹{x:,.0f}")
    top_customers['Predicted CLTV'] = top_customers['Predicted CLTV'].apply(lambda x: f"₹{x:,.0f}")
    st.dataframe(top_customers, use_container_width=True, hide_index=True)

# =====================================================
# PAGE 4: PREDICTIVE MODELS
# =====================================================
elif page == "🤖 Predictive Models":
    st.title("🤖 Predictive Models")
    
    st.markdown("""
    Our ML models predict **Customer Lifetime Value (CLTV)** and **Churn Risk** using:
    - XGBoost algorithms
    - 17 engineered features
    - SHAP explanations for interpretability
    """)
    
    tab1, tab2 = st.tabs(["💰 CLTV Model", "🚨 Churn Model"])
    
    with tab1:
        st.subheader("Customer Lifetime Value Prediction")
        
        # Model performance
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("MAE", "₹1,928")
        with col2:
            st.metric("R² Score", "-0.04")
        with col3:
            st.metric("CV MAE", "₹2,015")
        
        # SHAP image
        st.subheader("Feature Importance (SHAP)")
        st.image('../reports/cltv_shap_summary.png', caption="What drives customer value?")
        
        # Distribution
        st.subheader("Predicted CLTV Distribution")
        fig = px.histogram(scoring, x='predicted_cltv', nbins=50,
                          title="Distribution of Predicted Customer Lifetime Values",
                          labels={'predicted_cltv': 'Predicted CLTV (₹)'})
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Churn Risk Prediction")
        
        # Model performance
        col1, col2 = st.columns(2)
        with col1:
            st.metric("AUC-ROC", "0.506")
        with col2:
            churn_rate = (scoring['churn_probability'] > 0.6).mean() * 100
            st.metric("High Risk %", f"{churn_rate:.1f}%")
        
        # SHAP image
        st.subheader("Churn Drivers (SHAP)")
        st.image('../reports/churn_shap_summary.png', caption="What causes customers to churn?")
        
        # Risk distribution
        st.subheader("Churn Risk Segmentation")
        risk_counts = scoring['churn_risk'].value_counts().reset_index()
        risk_counts.columns = ['Risk Level', 'Count']
        
        fig = px.pie(risk_counts, values='Count', names='Risk Level',
                    color='Risk Level',
                    color_discrete_map={'Low Risk': 'green', 'Medium Risk': 'orange', 'High Risk': 'red'})
        st.plotly_chart(fig, use_container_width=True)

# =====================================================
# PAGE 5: CAUSAL ANALYSIS
# =====================================================
elif page == "🔬 Causal Analysis":
    st.title("🔬 Causal Analysis")
    
    st.markdown("""
    Going beyond correlation to establish **causation** using advanced techniques:
    """)
    
    tab1, tab2, tab3 = st.tabs(["📊 Propensity Score Matching", "💰 Price Elasticity", "🎯 Campaign Simulation"])
    
    with tab1:
        st.subheader("Propensity Score Matching")
        st.markdown("""
        **Question**: Do discounts *cause* higher spending, or do big spenders just get more discounts?
        
        **Method**: Match customers with similar characteristics (tier, festival timing, etc.) 
        but different discount levels to isolate the causal effect.
        """)
        
        st.image('../reports/propensity_score_matching.png')
        
        st.markdown("""
        **Finding**: After controlling for confounders, discounts **reduce** AOV by ₹889.
        This reveals **selection bias** - we give discounts to orders that would have been smaller anyway!
        """)
    
    with tab2:
        st.subheader("Price Elasticity of Demand")
        st.markdown("""
        **Question**: How price-sensitive are our customers?
        
        **Metric**: Elasticity coefficient = % change in demand / % change in price
        """)
        
        st.image('../reports/price_elasticity.png')
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Elasticity", "3.05")
        with col2:
            st.info("**Interpretation**: Positive elasticity indicates our discount data has complex confounders")
    
    with tab3:
        st.subheader("Campaign ROI Simulation")
        st.markdown("""
        **Question**: What if we run a 30% discount campaign in Tier 2 cities?
        """)
        
        st.image('../reports/campaign_simulation.png')
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Revenue Lift", "₹2.04 Cr")
        with col2:
            st.metric("Discount Cost", "₹1.63 Cr")
        with col3:
            st.metric("Net Profit", "₹40.7L", delta="+25% ROI")
        
        st.success("✅ **Recommendation**: 40% discount campaign in Tier 2 is optimal (₹42.4L profit)")

# =====================================================
# PAGE 6: RECOMMENDATIONS
# =====================================================
elif page == "📋 Recommendations":
    st.title("📋 Business Recommendations")
    
    st.markdown("## 🎯 Strategic Recommendations")
    
    # Recommendation cards
    st.markdown("### 1. Geographic Strategy")
    st.info("""
    **Finding**: Metro cities (Mumbai, Pune) drive 62% of revenue with 40% higher AOV.
    
    **Actions**:
    - 🎯 Invest in premium Metro city campaigns
    - 📦 Optimize Tier 2/3 logistics to reduce COD (currently 37-52%)
    - 🏪 Partner with local Tier 2 retailers for last-mile
    """)
    
    st.markdown("### 2. Festival Marketing")
    st.success("""
    **Finding**: Festival orders have 47% higher AOV and 3x volume during Diwali.
    
    **Actions**:
    - 💰 Allocate 40% of annual marketing budget to Oct-Nov
    - 🎁 Create Maharashtra-specific campaigns (Ganesh Chaturthi, Gudi Padwa)
    - 📧 Start pre-festival campaigns 2 weeks early
    """)
    
    st.markdown("### 3. Customer Retention")
    st.warning("""
    **Finding**: 38% of customers make only 1 purchase. Champions (3,796 customers) drive outsized value.
    
    **Actions**:
    - 🏆 VIP program for Champions and Loyal Customers (19,546 customers)
    - 🔔 Re-engagement campaigns for "At Risk" segment (781 customers)
    - 📱 Push notifications for "About to Sleep" customers
    """)
    
    st.markdown("### 4. Payment Optimization")
    st.info("""
    **Finding**: UPI dominates (43%), but COD still high in Tier 2/3 (37-52%).
    
    **Actions**:
    - 💳 Incentivize UPI in Tier 2/3 (₹50 cashback on first UPI order)
    - 📦 Charge ₹40 COD fee to shift behavior
    - 🎁 Partner with PhonePe/GPay for exclusive deals
    """)
    
    st.markdown("### 5. Discount Strategy")
    st.error("""
    **Finding**: Causal analysis shows random discounts reduce AOV. But targeted 40% campaigns are profitable.
    
    **Actions**:
    - ❌ Stop blanket discounts
    - ✅ Run time-limited flash sales (creates urgency)
    - 🎯 Personalized discounts based on predicted CLTV
    - 📊 A/B test all campaigns using PSM methodology
    """)
    
    st.markdown("---")
    
    st.markdown("## 📊 Expected Impact (Next 6 Months)")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("GMV Growth", "+28%", delta="₹6.7 Cr incremental")
    with col2:
        st.metric("Customer Retention", "+15%", delta="2,250 saved customers")
    with col3:
        st.metric("Marketing ROI", "+35%", delta="Better targeting")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p><strong>🔍 The Data Detective</strong> | Indian E-commerce Analytics Platform</p>
    <p>Built with ❤️ using Streamlit, Plotly, and Machine Learning</p>
</div>
""", unsafe_allow_html=True)
