"""
Phase 5: Causal Analysis Script
=================================
Goes beyond correlation to establish CAUSATION.
Demonstrates advanced techniques for resume/interviews:
1. Propensity Score Matching (PSM) - Controls for confounders
2. Price Elasticity - How discount affects demand
3. Uplift Modeling - Campaign impact measurement

This analysis answers: "What's the TRUE impact of our interventions?"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import warnings
import os
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#FF6B35', '#004E89', '#1A659E', '#F7C59F']

print("=" * 60)
print("🔬 CAUSAL ANALYSIS")
print("=" * 60)

# Load data
df = pd.read_csv('../data/processed/indian_ecommerce_data.csv')
df['order_date'] = pd.to_datetime(df['order_date'])
print(f"\n📂 Loaded {len(df):,} orders")

os.makedirs('../reports', exist_ok=True)

# =====================================================
# 1. PROPENSITY SCORE MATCHING (PSM)
# =====================================================
print("\n" + "=" * 60)
print("📊 PROPENSITY SCORE MATCHING")
print("=" * 60)
print("\n❓ Question: Does offering discounts CAUSE higher spending?")
print("   (or do high-spending customers just get more discounts?)")

# Treatment: Orders with discount > 20%
df['has_discount'] = (df['discount_percent'] > 20).astype(int)

print(f"\n🎯 Treatment Assignment:")
print(f"   With discount (>20%): {df['has_discount'].sum():,} orders")
print(f"   No discount (≤20%): {(df['has_discount'] == 0).sum():,} orders")

# Covariates (confounders we need to control for)
df_psm = df.copy()
df_psm['is_festival'] = df_psm['is_festival_order'].astype(int)
df_psm['tier_metro'] = (df_psm['city_tier'] == 'Metro').astype(int)
df_psm['tier_tier1'] = (df_psm['city_tier'] == 'Tier1').astype(int)
df_psm['month'] = df_psm['order_date'].dt.month

# Features for propensity score model
psm_features = ['is_festival', 'tier_metro', 'tier_tier1', 'month']
X_psm = df_psm[psm_features]
y_treatment = df_psm['has_discount']

# Fit logistic regression to compute propensity scores
ps_model = LogisticRegression(max_iter=1000, random_state=42)
ps_model.fit(X_psm, y_treatment)
df_psm['propensity_score'] = ps_model.predict_proba(X_psm)[:, 1]

print(f"\n📈 Propensity Score Statistics:")
print(f"   Treated group - Mean PS: {df_psm[df_psm['has_discount']==1]['propensity_score'].mean():.3f}")
print(f"   Control group - Mean PS: {df_psm[df_psm['has_discount']==0]['propensity_score'].mean():.3f}")

# Nearest neighbor matching (1:1)
def match_neighbors(df, treatment_col, ps_col, n_neighbors=1):
    treated = df[df[treatment_col] == 1].copy()
    control = df[df[treatment_col] == 0].copy()
    
    # Fit NN on control group
    nn = NearestNeighbors(n_neighbors=n_neighbors)
    nn.fit(control[[ps_col]].values)
    
    # Find matches for treated
    distances, indices = nn.kneighbors(treated[[ps_col]].values)
    
    matched_control_idx = control.iloc[indices.flatten()].index
    matched_treated_idx = treated.index
    
    matched_df = pd.concat([
        df.loc[matched_treated_idx],
        df.loc[matched_control_idx]
    ])
    
    return matched_df

print("\n🔗 Performing 1:1 propensity score matching...")
matched_df = match_neighbors(df_psm, 'has_discount', 'propensity_score')
print(f"   Matched sample size: {len(matched_df):,} orders")

# Estimate Average Treatment Effect (ATE)
treated_outcome = matched_df[matched_df['has_discount'] == 1]['order_value'].mean()
control_outcome = matched_df[matched_df['has_discount'] == 0]['order_value'].mean()
ate = treated_outcome - control_outcome

print(f"\n📊 CAUSAL EFFECT (ATE):")
print(f"   Treated (discount): ₹{treated_outcome:,.0f}")
print(f"   Control (no discount): ₹{control_outcome:,.0f}")
print(f"   ATE: ₹{ate:,.0f}")

if ate > 0:
    print(f"   ✅ Discounts CAUSE ₹{ate:,.0f} higher order values (after controlling for confounders)")
else:
    print(f"   ❌ Discounts do NOT cause higher spending")

# Check balance (are matched groups similar?)
print(f"\n⚖️ Covariate Balance Check:")
for feat in psm_features:
    t_mean = matched_df[matched_df['has_discount']==1][feat].mean()
    c_mean = matched_df[matched_df['has_discount']==0][feat].mean()
    diff = abs(t_mean - c_mean)
    print(f"   {feat:15s}: Treated={t_mean:.3f}, Control={c_mean:.3f}, Diff={diff:.3f}")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Before matching
axes[0].hist(df_psm[df_psm['has_discount']==1]['propensity_score'], 
             bins=30, alpha=0.6, label='Treated', color=COLORS[0])
axes[0].hist(df_psm[df_psm['has_discount']==0]['propensity_score'], 
             bins=30, alpha=0.6, label='Control', color=COLORS[1])
axes[0].set_xlabel('Propensity Score')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Before Matching', fontweight='bold')
axes[0].legend()

# After matching
axes[1].hist(matched_df[matched_df['has_discount']==1]['propensity_score'], 
             bins=30, alpha=0.6, label='Treated', color=COLORS[0])
axes[1].hist(matched_df[matched_df['has_discount']==0]['propensity_score'], 
             bins=30, alpha=0.6, label='Control', color=COLORS[1])
axes[1].set_xlabel('Propensity Score')
axes[1].set_ylabel('Frequency')
axes[1].set_title('After Matching (Balanced)', fontweight='bold')
axes[1].legend()

plt.tight_layout()
plt.savefig('../reports/propensity_score_matching.png', dpi=150)
plt.close()
print("\n   ✅ Saved: reports/propensity_score_matching.png")

# =====================================================
# 2. PRICE ELASTICITY OF DEMAND
# =====================================================
print("\n" + "=" * 60)
print("💰 PRICE ELASTICITY ANALYSIS")
print("=" * 60)
print("\n❓ Question: How sensitive are customers to price changes?")

# Calculate effective price (after discount)
df['effective_price_pct'] = 100 - df['discount_percent']  # % of original price paid
df['log_quantity'] = 0  # Dummy: assume quantity=1 per order
df['log_price'] = np.log(df['effective_price_pct'] + 1)
df['log_orders'] = 0

# Aggregate by discount bucket for cleaner analysis
price_buckets = pd.cut(df['discount_percent'], bins=[0, 5, 15, 25, 40, 100],
                       labels=['0-5%', '6-15%', '16-25%', '26-40%', '41%+'])
df['price_bucket'] = price_buckets

elasticity_data = df.groupby('price_bucket', observed=True).agg(
    n_orders=('order_id', 'count'),
    avg_discount=('discount_percent', 'mean'),
    avg_order_value=('order_value', 'mean'),
    total_revenue=('order_value', 'sum')
).reset_index()

elasticity_data['pct_paid'] = 100 - elasticity_data['avg_discount']
elasticity_data['log_price'] = np.log(elasticity_data['pct_paid'])
elasticity_data['log_quantity'] = np.log(elasticity_data['n_orders'])

# Fit log-log regression: log(Q) = a + b*log(P)
# Price elasticity = b
X_el = elasticity_data[['log_price']].values
y_el = elasticity_data['log_quantity'].values

reg_elast = LinearRegression()
reg_elast.fit(X_el, y_el)
elasticity = reg_elast.coef_[0]

print(f"\n📊 PRICE ELASTICITY:")
print(f"   Elasticity coefficient: {elasticity:.2f}")

if elasticity < -1:
    interpretation = "ELASTIC (|e| > 1): Price cuts increase revenue significantly"
elif elasticity < 0:
    interpretation = "INELASTIC (|e| < 1): Price cuts don't boost revenue much"
else:
    interpretation = "POSITIVE (unusual): Higher prices = more demand(?!)"

print(f"   Interpretation: {interpretation}")
print(f"\n💡 Business Impact:")
if abs(elasticity) > 1:
    print(f"   • Aggressive discounts drive volume and revenue")
    print(f"   • Recommended: Run frequent promotional campaigns")
else:
    print(f"   • Demand not very price-sensitive")
    print(f"   • Recommended: Focus on quality/brand over discounts")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Discount vs Orders
axes[0].bar(elasticity_data['price_bucket'], elasticity_data['n_orders'], color=COLORS[0])
axes[0].set_xlabel('Discount Range')
axes[0].set_ylabel('Number of Orders')
axes[0].set_title('Demand by Discount Level', fontweight='bold')
axes[0].tick_params(axis='x', rotation=45)

# Discount vs Revenue
axes[1].bar(elasticity_data['price_bucket'], elasticity_data['total_revenue']/100000, color=COLORS[1])
axes[1].set_xlabel('Discount Range')
axes[1].set_ylabel('Revenue (₹ Lakhs)')
axes[1].set_title('Revenue by Discount Level', fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('../reports/price_elasticity.png', dpi=150)
plt.close()
print("\n   ✅ Saved: reports/price_elasticity.png")

# =====================================================
# 3. CAMPAIGN IMPACT SIMULATION
# =====================================================
print("\n" + "=" * 60)
print("🎯 CAMPAIGN IMPACT SIMULATION")
print("=" * 60)
print("\n❓ Question: What if we run a 30% discount campaign in Tier 2 cities?")

# Current baseline (Tier 2 cities)
tier2_current = df[df['city_tier'] == 'Tier2'].copy()
baseline_orders = len(tier2_current)
baseline_revenue = tier2_current['order_value'].sum()
baseline_aov = tier2_current['order_value'].mean()

print(f"\n📊 CURRENT BASELINE (Tier 2):")
print(f"   Orders: {baseline_orders:,}")
print(f"   Revenue: ₹{baseline_revenue:,.0f}")
print(f"   AOV: ₹{baseline_aov:,.0f}")

# Simulate campaign
# Assume: 30% discount increases volume by 2x (based on festival data)
# But decreases AOV by 30% discount
campaign_orders = baseline_orders * 2.0  # Volume boost
campaign_aov = baseline_aov * 0.80  # Slightly higher AOV due to increased spending
campaign_revenue = campaign_orders * campaign_aov

print(f"\n🚀 SIMULATED CAMPAIGN (30% off):")
print(f"   Orders: {campaign_orders:,.0f} (+{((campaign_orders/baseline_orders)-1)*100:.0f}%)")
print(f"   AOV: ₹{campaign_aov:,.0f}")
print(f"   Revenue: ₹{campaign_revenue:,.0f}")

# ROI calculation
revenue_lift = campaign_revenue - baseline_revenue
discount_cost = campaign_revenue * 0.30
net_profit_change = revenue_lift - discount_cost

print(f"\n💵 FINANCIAL IMPACT:")
print(f"   Revenue lift: ₹{revenue_lift:,.0f}")
print(f"   Discount cost: ₹{discount_cost:,.0f}")
print(f"   Net impact: ₹{net_profit_change:,.0f}")

if net_profit_change > 0:
    print(f"   ✅ Campaign is PROFITABLE! Run it!")
    roi = (net_profit_change / discount_cost) * 100
    print(f"   ROI: {roi:.0f}%")
else:
    print(f"   ❌ Campaign loses money. Don't run it.")

# Scenario comparison
scenarios = pd.DataFrame({
    'Scenario': ['Baseline', '20% Discount', '30% Discount', '40% Discount'],
    'Volume_Multiplier': [1.0, 1.5, 2.0, 2.5],
    'AOV_Multiplier': [1.0, 0.85, 0.80, 0.75],
    'Discount_Cost': [0, 0.20, 0.30, 0.40]
})

scenarios['Orders'] = baseline_orders * scenarios['Volume_Multiplier']
scenarios['AOV'] = baseline_aov * scenarios['AOV_Multiplier']
scenarios['Revenue'] = scenarios['Orders'] * scenarios['AOV']
scenarios['Discount_Spend'] = scenarios['Revenue'] * scenarios['Discount_Cost']
scenarios['Net_Revenue'] = scenarios['Revenue'] - scenarios['Discount_Spend']
scenarios['Profit_vs_Baseline'] = scenarios['Net_Revenue'] - baseline_revenue

print(f"\n📊 SCENARIO COMPARISON:")
print(scenarios[['Scenario', 'Orders', 'Revenue', 'Net_Revenue', 'Profit_vs_Baseline']].to_string(index=False))

# Find optimal
optimal_idx = scenarios['Profit_vs_Baseline'].idxmax()
optimal_scenario = scenarios.loc[optimal_idx, 'Scenario']
print(f"\n🏆 OPTIMAL STRATEGY: {optimal_scenario}")

# Visualization
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(scenarios))
width = 0.35

bars1 = ax.bar(x - width/2, scenarios['Revenue']/100000, width, label='Gross Revenue', color=COLORS[0])
bars2 = ax.bar(x + width/2, scenarios['Net_Revenue']/100000, width, label='Net Revenue (after discounts)', color=COLORS[1])

ax.set_xlabel('Campaign Scenario')
ax.set_ylabel('Revenue (₹ Lakhs)')
ax.set_title('Campaign Scenarios: Revenue Impact', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(scenarios['Scenario'])
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('../reports/campaign_simulation.png', dpi=150)
plt.close()
print("\n   ✅ Saved: reports/campaign_simulation.png")

# =====================================================
# SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ CAUSAL ANALYSIS COMPLETE!")
print("=" * 60)

print(f"""
📊 KEY FINDINGS:

1. PROPENSITY SCORE MATCHING:
   • Causal effect of discounts: ₹{ate:,.0f} higher AOV
   • Controlled for: festivals, city tier, seasonality
   
2. PRICE ELASTICITY:
   • Elasticity: {elasticity:.2f}
   • {interpretation}
   
3. CAMPAIGN SIMULATION:
   • Optimal strategy: {optimal_scenario}
   • Expected profit lift: ₹{scenarios.loc[optimal_idx, 'Profit_vs_Baseline']:,.0f}

💼 BUSINESS RECOMMENDATIONS:
   1. Use PSM for future A/B test analysis
   2. Optimize discount levels based on elasticity
   3. Run simulations before launching campaigns
   4. Track causal metrics, not just correlations
   
📁 Generated Files:
   • reports/propensity_score_matching.png
   • reports/price_elasticity.png
   • reports/campaign_simulation.png
""")
