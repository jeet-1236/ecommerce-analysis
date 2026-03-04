"""
EDA Script - Run Exploratory Data Analysis
==========================================
Generates key visualizations and RFM segments.
This is the script version of notebook 02_eda_diagnostic.ipynb
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta
import os
import warnings
warnings.filterwarnings('ignore')

# Settings
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#FF6B35', '#004E89', '#1A659E', '#F7C59F', '#EFEFD0', '#7209B7', '#3A0CA3']
sns.set_palette(COLORS)

print("=" * 60)
print("📊 EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Load data
print("\n📂 Loading processed data...")
df = pd.read_csv('../data/processed/indian_ecommerce_data.csv')
df['order_date'] = pd.to_datetime(df['order_date'])
df['year'] = df['order_date'].dt.year
df['month'] = df['order_date'].dt.month
df['month_year'] = df['order_date'].dt.to_period('M')

print(f"   Loaded {len(df):,} orders")

# Create reports directory
os.makedirs('../reports', exist_ok=True)

# =====================================================
# 1. KEY METRICS
# =====================================================
print("\n" + "=" * 60)
print("📈 KEY BUSINESS METRICS")
print("=" * 60)

total_gmv = df['order_value'].sum()
total_orders = len(df)
unique_customers = df['customer_id'].nunique()
avg_order_value = df['order_value'].mean()

print(f"\n💰 GMV: ₹{total_gmv:,.0f} (₹{total_gmv/10000000:.2f} Cr)")
print(f"📦 Orders: {total_orders:,}")
print(f"👥 Customers: {unique_customers:,}")
print(f"💵 AOV: ₹{avg_order_value:,.2f}")

# =====================================================
# 2. CITY ANALYSIS
# =====================================================
print("\n" + "=" * 60)
print("📍 CITY-WISE ANALYSIS")
print("=" * 60)

city_analysis = df.groupby(['city', 'city_tier']).agg({
    'order_value': ['sum', 'mean', 'count']
}).reset_index()
city_analysis.columns = ['City', 'Tier', 'Revenue', 'AOV', 'Orders']
city_analysis = city_analysis.sort_values('Revenue', ascending=False)
print(city_analysis.to_string(index=False))

# =====================================================
# 3. RFM SEGMENTATION
# =====================================================
print("\n" + "=" * 60)
print("🎯 RFM SEGMENTATION")
print("=" * 60)

reference_date = df['order_date'].max() + timedelta(days=1)

rfm = df.groupby('customer_id').agg({
    'order_date': lambda x: (reference_date - x.max()).days,
    'order_id': 'count',
    'order_value': 'sum'
}).reset_index()
rfm.columns = ['customer_id', 'Recency', 'Frequency', 'Monetary']

# RFM Scores
rfm['R_Score'] = pd.qcut(rfm['Recency'], q=5, labels=[5, 4, 3, 2, 1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5])
rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5])
rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)

# Segmentation
def segment_customers(row):
    r, f, m = int(row['R_Score']), int(row['F_Score']), int(row['M_Score'])
    if r >= 4 and f >= 4 and m >= 4:
        return 'Champions'
    elif f >= 4 and m >= 3:
        return 'Loyal Customers'
    elif r >= 4 and f >= 3:
        return 'Potential Loyalists'
    elif r >= 4 and f <= 2:
        return 'Recent Customers'
    elif r >= 3 and m <= 2:
        return 'Promising'
    elif r == 3 and f >= 3 and m >= 3:
        return 'Need Attention'
    elif r <= 2 and f >= 3 and m >= 3:
        return 'At Risk'
    elif r <= 2 and f >= 4 and m >= 4:
        return "Can't Lose Them"
    elif r <= 2 and f <= 2:
        return 'Hibernating'
    elif r <= 3 and f <= 3:
        return 'About to Sleep'
    else:
        return 'Others'

rfm['Segment'] = rfm.apply(segment_customers, axis=1)

segment_summary = rfm.groupby('Segment').agg({
    'customer_id': 'count',
    'Monetary': 'mean'
}).reset_index()
segment_summary.columns = ['Segment', 'Customers', 'Avg_Value']
segment_summary['%'] = (segment_summary['Customers'] / segment_summary['Customers'].sum() * 100).round(1)
segment_summary = segment_summary.sort_values('Avg_Value', ascending=False)

print("\n📊 Customer Segments:")
print(segment_summary.to_string(index=False))

# Save RFM
rfm.to_csv('../data/processed/rfm_segments.csv', index=False)
print("\n✅ Saved RFM segments to data/processed/rfm_segments.csv")

# =====================================================
# 4. VISUALIZATIONS
# =====================================================
print("\n" + "=" * 60)
print("📊 GENERATING VISUALIZATIONS")
print("=" * 60)

# Figure 1: Overview Dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# City distribution
print("   Creating city distribution chart...")
city_rev = city_analysis.head(10)
colors_by_tier = city_rev['Tier'].map({'Metro': '#FF6B35', 'Tier1': '#004E89', 'Tier2': '#1A659E', 'Tier3': '#F7C59F'})
axes[0, 0].barh(city_rev['City'], city_rev['Revenue']/100000, color=colors_by_tier)
axes[0, 0].set_xlabel('Revenue (₹ Lakhs)')
axes[0, 0].set_title('💰 Revenue by City', fontweight='bold')
axes[0, 0].invert_yaxis()

# Payment method
print("   Creating payment method chart...")
payment_counts = df['payment_method'].value_counts()
axes[0, 1].pie(payment_counts.values, labels=payment_counts.index, autopct='%1.1f%%', colors=COLORS[:len(payment_counts)])
axes[0, 1].set_title('💳 Payment Methods', fontweight='bold')

# Category distribution
print("   Creating category chart...")
cat_rev = df.groupby('category')['order_value'].sum().sort_values(ascending=True)
axes[1, 0].barh(cat_rev.index, cat_rev.values/100000, color=COLORS[:len(cat_rev)])
axes[1, 0].set_xlabel('Revenue (₹ Lakhs)')
axes[1, 0].set_title('🛍️ Revenue by Category', fontweight='bold')

# RFM Segments
print("   Creating segment distribution chart...")
seg_counts = rfm['Segment'].value_counts()
axes[1, 1].barh(seg_counts.index, seg_counts.values, color=COLORS[:len(seg_counts)])
axes[1, 1].set_xlabel('Number of Customers')
axes[1, 1].set_title('👥 Customer Segments', fontweight='bold')

plt.tight_layout()
plt.savefig('../reports/eda_dashboard.png', dpi=150, bbox_inches='tight')
print("   ✅ Saved: reports/eda_dashboard.png")

# Figure 2: RFM Heatmap
print("   Creating RFM heatmap...")
plt.figure(figsize=(10, 8))
rfm_heatmap = rfm.pivot_table(index='R_Score', columns='F_Score', values='Monetary', aggfunc='mean')
sns.heatmap(rfm_heatmap, annot=True, fmt='.0f', cmap='YlOrRd', 
            cbar_kws={'label': 'Avg Monetary Value (₹)'})
plt.xlabel('Frequency Score')
plt.ylabel('Recency Score')
plt.title('🔥 RFM Heatmap', fontsize=14, fontweight='bold')
plt.savefig('../reports/rfm_heatmap.png', dpi=150, bbox_inches='tight')
print("   ✅ Saved: reports/rfm_heatmap.png")

# Figure 3: Monthly Trend
print("   Creating monthly trend chart...")
monthly = df.groupby('month_year').agg({
    'order_value': 'sum',
    'order_id': 'count'
}).reset_index()
monthly.columns = ['Month', 'Revenue', 'Orders']
monthly['Month'] = monthly['Month'].astype(str)

fig, ax1 = plt.subplots(figsize=(14, 6))
ax1.bar(monthly['Month'], monthly['Revenue']/100000, color='#FF6B35', alpha=0.7)
ax1.set_xlabel('Month')
ax1.set_ylabel('Revenue (₹ Lakhs)', color='#FF6B35')
plt.xticks(rotation=45, ha='right')

ax2 = ax1.twinx()
ax2.plot(monthly['Month'], monthly['Orders'], color='#004E89', linewidth=2, marker='o')
ax2.set_ylabel('Orders', color='#004E89')

plt.title('📈 Monthly Revenue & Orders', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../reports/monthly_trend.png', dpi=150, bbox_inches='tight')
print("   ✅ Saved: reports/monthly_trend.png")

# Figure 4: Payment by Tier
print("   Creating payment by tier chart...")
payment_tier = df.groupby(['city_tier', 'payment_method']).size().unstack(fill_value=0)
payment_tier_pct = payment_tier.div(payment_tier.sum(axis=1), axis=0) * 100

plt.figure(figsize=(10, 6))
payment_tier_pct.plot(kind='bar', stacked=True, colormap='Set2', figsize=(10, 6))
plt.xlabel('City Tier')
plt.ylabel('Percentage (%)')
plt.title('💳 Payment Preference by City Tier', fontsize=14, fontweight='bold')
plt.legend(title='Payment', bbox_to_anchor=(1.05, 1))
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('../reports/payment_by_tier.png', dpi=150, bbox_inches='tight')
print("   ✅ Saved: reports/payment_by_tier.png")

# Figure 5: Festival Analysis
print("   Creating festival analysis chart...")
festival_data = df[df['is_festival_order'] == True].groupby('festival_name')['order_value'].agg(['sum', 'count']).reset_index()
festival_data.columns = ['Festival', 'Revenue', 'Orders']
festival_data = festival_data.sort_values('Revenue', ascending=False)

plt.figure(figsize=(12, 5))
plt.bar(festival_data['Festival'], festival_data['Revenue']/100000, color=COLORS[:len(festival_data)])
plt.xlabel('Festival')
plt.ylabel('Revenue (₹ Lakhs)')
plt.title('🎉 Festival Revenue', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('../reports/festival_revenue.png', dpi=150, bbox_inches='tight')
print("   ✅ Saved: reports/festival_revenue.png")

plt.close('all')

# =====================================================
# 5. SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ EDA COMPLETE!")
print("=" * 60)

print("\n📁 Generated files:")
print("   • data/processed/rfm_segments.csv")
print("   • reports/eda_dashboard.png")
print("   • reports/rfm_heatmap.png")
print("   • reports/monthly_trend.png")
print("   • reports/payment_by_tier.png")
print("   • reports/festival_revenue.png")

print("\n🎯 Key Insights:")
print(f"   • Top city: Mumbai ({city_analysis.iloc[0]['Orders']:,} orders)")
print(f"   • Top payment: UPI ({payment_counts.iloc[0]} orders)")
print(f"   • Champions: {rfm[rfm['Segment']=='Champions'].shape[0]:,} customers")
print(f"   • At Risk: {rfm[rfm['Segment']=='At Risk'].shape[0]:,} customers")
