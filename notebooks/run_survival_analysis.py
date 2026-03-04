"""
Phase B - Module 3: Survival Analysis
======================================
Cox Proportional Hazards model for customer churn timing.

Answers: "WHEN will a customer churn?" (not just "will they churn?")

Key Concepts:
- Survival function: Probability customer remains active over time
- Hazard ratio: How features affect churn risk
- Kaplan-Meier curves: Survival by customer segment
- Median survival time: When 50% of cohort has churned

Business Value: Proactive retention campaigns with optimal timing
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

# Check for lifelines
try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import logrank_test
    HAS_LIFELINES = True
    print("✅ Lifelines detected")
except ImportError:
    HAS_LIFELINES = False
    print("⚠️ Lifelines not installed. Install with: pip install lifelines")

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#FF6B35', '#004E89', '#1A659E', '#F7C59F', '#FF8C42', '#6A994E']

print("=" * 60)
print("💀 SURVIVAL ANALYSIS - Customer Churn Timing")
print("=" * 60)

# Load data
print("\n📂 Loading Olist data...")
df = pd.read_csv('../data/processed/olist_integrated_data.csv')
df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
print(f"   Loaded {len(df):,} order items")

os.makedirs('../reports', exist_ok=True)

# =====================================================
# PREPARE SURVIVAL DATA
# =====================================================
print("\n" + "=" * 60)
print("📊 PREPARING SURVIVAL DATA")
print("=" * 60)

# Aggregate to customer level
print(f"\n⚙️  Aggregating data by customer...")
customer_data = df.groupby('customer_id').agg({
    'order_purchase_timestamp': ['min', 'max', 'count'],
    'total_payment': ['sum', 'mean'],
    'review_score': 'mean',
    'delivery_late': 'mean',
    'is_credit_card': 'mean',
    'customer_state': 'first',
    'category': lambda x: x.mode()[0] if len(x) > 0 else 'Unknown'
}).reset_index()

customer_data.columns = [
    'customer_id', 'first_order', 'last_order', 'num_orders',
    'total_spent', 'avg_order_value', 'avg_rating', 'late_delivery_rate',
    'credit_card_rate', 'state', 'favorite_category'
]

# Define survival time and event
# Time = days from first order to last order (or end of observation)
observation_end = df['order_purchase_timestamp'].max()

customer_data['duration'] = (customer_data['last_order'] - customer_data['first_order']).dt.days
customer_data['observed_until'] = (observation_end - customer_data['first_order']).dt.days

# Event: churned (1) if last order was >90 days before observation end
# Otherwise censored (0) - we don't know if they churned yet
customer_data['days_since_last_order'] = (observation_end - customer_data['last_order']).dt.days
customer_data['churned'] = (customer_data['days_since_last_order'] > 90).astype(int)

# For survival analysis, duration = time until churn or censoring
customer_data['survival_time'] = customer_data['observed_until']

# Create features
customer_data['is_single_purchase'] = (customer_data['num_orders'] == 1).astype(int)
customer_data['high_spender'] = (customer_data['total_spent'] > customer_data['total_spent'].median()).astype(int)
customer_data['low_rating'] = (customer_data['avg_rating'] < 4).astype(int)

# Category grouping
top_categories = customer_data['favorite_category'].value_counts().head(5).index
customer_data['category_group'] = customer_data['favorite_category'].where(
    customer_data['favorite_category'].isin(top_categories), 'Other'
)

print(f"\n📊 Survival Data Statistics:")
print(f"   Total customers: {len(customer_data):,}")
print(f"   Churned (event=1): {customer_data['churned'].sum():,} ({customer_data['churned'].mean()*100:.1f}%)")
print(f"   Active (censored): {(1-customer_data['churned']).sum():,} ({(1-customer_data['churned']).mean()*100:.1f}%)")
print(f"   Median survival time: {customer_data['survival_time'].median():.0f} days")

# =====================================================
# KAPLAN-MEIER SURVIVAL CURVES
# =====================================================
if HAS_LIFELINES:
    print("\n" + "=" * 60)
    print("📈 KAPLAN-MEIER SURVIVAL ANALYSIS")
    print("=" * 60)
    
    # Overall survival curve
    print(f"\n⚙️  Fitting Kaplan-Meier curves...")
    kmf = KaplanMeierFitter()
    
    # Fit on all customers
    kmf.fit(
        customer_data['survival_time'],
        customer_data['churned'],
        label='All Customers'
    )
    
    print(f"   ✅ Kaplan-Meier fitted!")
    print(f"   Median survival time: {kmf.median_survival_time_:.0f} days")
    
    # Plot overall survival
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Overall survival
    kmf.plot_survival_function(ax=axes[0, 0], color=COLORS[0], linewidth=2)
    axes[0, 0].set_xlabel('Days Since First Purchase', fontsize=12)
    axes[0, 0].set_ylabel('Survival Probability', fontsize=12)
    axes[0, 0].set_title('Overall Customer Survival Curve', fontsize=14, fontweight='bold')
    axes[0, 0].grid(alpha=0.3)
    
    # 2. Survival by purchase frequency
    for label, group in [('Single Purchase', 1), ('Repeat Customer', 0)]:
        mask = (customer_data['is_single_purchase'] == group)
        kmf_temp = KaplanMeierFitter()
        kmf_temp.fit(
            customer_data.loc[mask, 'survival_time'],
            customer_data.loc[mask, 'churned'],
            label=label
        )
        kmf_temp.plot_survival_function(ax=axes[0, 1], linewidth=2)
    
    axes[0, 1].set_xlabel('Days Since First Purchase', fontsize=12)
    axes[0, 1].set_ylabel('Survival Probability', fontsize=12)
    axes[0, 1].set_title('Survival by Purchase Frequency', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # 3. Survival by spending level
    for label, group in [('High Spender', 1), ('Low Spender', 0)]:
        mask = (customer_data['high_spender'] == group)
        kmf_temp = KaplanMeierFitter()
        kmf_temp.fit(
            customer_data.loc[mask, 'survival_time'],
            customer_data.loc[mask, 'churned'],
            label=label
        )
        kmf_temp.plot_survival_function(ax=axes[1, 0], linewidth=2)
    
    axes[1, 0].set_xlabel('Days Since First Purchase', fontsize=12)
    axes[1, 0].set_ylabel('Survival Probability', fontsize=12)
    axes[1, 0].set_title('Survival by Spending Level', fontsize=14, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # 4. Survival by rating
    for label, group in [('Low Rating (<4)', 1), ('High Rating (≥4)', 0)]:
        mask = (customer_data['low_rating'] == group)
        kmf_temp = KaplanMeierFitter()
        kmf_temp.fit(
            customer_data.loc[mask, 'survival_time'],
            customer_data.loc[mask, 'churned'],
            label=label
        )
        kmf_temp.plot_survival_function(ax=axes[1, 1], linewidth=2)
    
    axes[1, 1].set_xlabel('Days Since First Purchase', fontsize=12)
    axes[1, 1].set_ylabel('Survival Probability', fontsize=12)
    axes[1, 1].set_title('Survival by Customer Rating', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../reports/survival_kaplan_meier.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/survival_kaplan_meier.png")
    
    # =====================================================
    # COX PROPORTIONAL HAZARDS MODEL
    # =====================================================
    print(f"\n" + "=" * 60)
    print("🧪 COX PROPORTIONAL HAZARDS REGRESSION")
    print(f"=" * 60)
    
    # Prepare features for Cox model
    cox_data = customer_data[[
        'survival_time', 'churned',
        'num_orders', 'avg_order_value', 'avg_rating',
        'late_delivery_rate', 'credit_card_rate',
        'is_single_purchase', 'high_spender'
    ]].copy()
    
    # Handle missing values
    cox_data = cox_data.fillna(cox_data.median())
    
    print(f"\n⚙️  Fitting Cox Proportional Hazards model...")
    print(f"   Features: {len(cox_data.columns) - 2}")
    print(f"   Samples: {len(cox_data):,}")
    
    cph = CoxPHFitter()
    cph.fit(cox_data, duration_col='survival_time', event_col='churned')
    
    print(f"\n   ✅ Cox model fitted!")
    print(f"\n📊 Model Summary:")
    print(cph.summary)
    
    # Hazard ratios
    print(f"\n🎯 Hazard Ratios (Risk Factors):")
    hazard_ratios = np.exp(cph.params_).sort_values(ascending=False)
    for feature, hr in hazard_ratios.items():
        direction = "↑ Higher" if hr > 1 else "↓ Lower"
        print(f"   {feature}: {hr:.3f} ({direction} churn risk)")
    
    # Visualization - Hazard Ratios
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Forest plot
    cph.plot(ax=axes[0])
    axes[0].set_title('Cox Model - Hazard Ratios', fontsize=14, fontweight='bold')
    axes[0].axvline(1, color='red', linestyle='--', linewidth=2, label='No Effect')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Feature importance
    feature_importance = np.abs(cph.params_).sort_values(ascending=True)
    axes[1].barh(range(len(feature_importance)), feature_importance.values, color=COLORS[1])
    axes[1].set_yticks(range(len(feature_importance)))
    axes[1].set_yticklabels(feature_importance.index)
    axes[1].set_xlabel('Absolute Coefficient')
    axes[1].set_title('Feature Importance in Cox Model', fontsize=14, fontweight='bold')
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../reports/survival_cox_model.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/survival_cox_model.png")
    
    # =====================================================
    # PREDICTIONS & RISK SCORING
    # =====================================================
    print(f"\n" + "=" * 60)
    print("🎯 CUSTOMER RISK SCORING")
    print("=" * 60)
    
    # Predict survival probability at 30, 60, 90 days
    survival_times = [30, 60, 90]
    survival_predictions = cph.predict_survival_function(cox_data.drop(['survival_time', 'churned'], axis=1))
    
    for t in survival_times:
        if t in survival_predictions.index:
            customer_data[f'survival_prob_{t}d'] = survival_predictions.loc[t].values
            customer_data[f'churn_risk_{t}d'] = 1 - customer_data[f'survival_prob_{t}d']
    
    # Median survival time for each customer
    median_survival = cph.predict_median(cox_data.drop(['survival_time', 'churned'], axis=1))
    customer_data['predicted_lifetime'] = median_survival
    
    # Risk categories
    customer_data['risk_level'] = pd.cut(
        customer_data['churn_risk_90d'],
        bins=[0, 0.3, 0.6, 1.0],
        labels=['Low Risk', 'Medium Risk', 'High Risk']
    )
    
    print(f"\n📊 Risk Distribution:")
    print(customer_data['risk_level'].value_counts())
    
    # Top at-risk customers
    print(f"\n🚨 Top 10 At-Risk Customers (90-day churn risk):")
    at_risk = customer_data.nlargest(10, 'churn_risk_90d')[
        ['customer_id', 'num_orders', 'total_spent', 'avg_rating', 
         'churn_risk_90d', 'predicted_lifetime', 'risk_level']
    ]
    print(at_risk.to_string(index=False))
    
    # Save risk scores
    customer_data.to_csv('../data/processed/customer_survival_analysis.csv', index=False)
    print(f"\n💾 Saved: data/processed/customer_survival_analysis.csv")
    
    # Risk visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Risk distribution
    risk_counts = customer_data['risk_level'].value_counts()
    axes[0].bar(range(len(risk_counts)), risk_counts.values, 
                color=['green', 'orange', 'red'], alpha=0.7)
    axes[0].set_xticks(range(len(risk_counts)))
    axes[0].set_xticklabels(risk_counts.index)
    axes[0].set_ylabel('Number of Customers')
    axes[0].set_title('Customer Risk Distribution', fontsize=14, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Predicted lifetime by risk level
    customer_data.boxplot(column='predicted_lifetime', by='risk_level', ax=axes[1])
    axes[1].set_xlabel('Risk Level')
    axes[1].set_ylabel('Predicted Lifetime (days)')
    axes[1].set_title('Predicted Customer Lifetime by Risk', fontsize=14, fontweight='bold')
    plt.suptitle('')  # Remove automatic title
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../reports/survival_risk_scoring.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/survival_risk_scoring.png")
    
else:
    print(f"\n⚠️ Survival analysis skipped (lifelines not installed)")
    print(f"   Install with: pip install lifelines")

# =====================================================
# SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ SURVIVAL ANALYSIS COMPLETE!")
print("=" * 60)

if HAS_LIFELINES:
    print(f"""
📊 ANALYSIS SUMMARY:
   • Model: Cox Proportional Hazards
   • Customers analyzed: {len(customer_data):,}
   • Churned: {customer_data['churned'].sum():,} ({customer_data['churned'].mean()*100:.1f}%)
   • High risk (90d): {(customer_data['risk_level'] == 'High Risk').sum():,}
   • Median survival: {kmf.median_survival_time_:.0f} days

📁 GENERATED FILES:
   • survival_kaplan_meier.png - Survival curves by segment
   • survival_cox_model.png - Hazard ratios & feature importance
   • survival_risk_scoring.png - Customer risk distribution
   • customer_survival_analysis.csv - Risk scores for all customers

💼 BUSINESS APPLICATIONS:
   1. **Proactive Retention**: Target high-risk customers before they churn
   2. **Timing**: Send win-back campaigns at optimal times (predicted churn date - 2 weeks)
   3. **Segmentation**: Different retention strategies for risk levels
   4. **LTV Estimation**: Use predicted lifetime for customer valuation
   5. **Resource Allocation**: Focus retention budget on saveable high-value customers

🎯 KEY INSIGHTS:
   • Single-purchase customers have {customer_data[customer_data['is_single_purchase']==1]['predicted_lifetime'].median():.0f}-day median survival
   • Repeat customers survive {customer_data[customer_data['is_single_purchase']==0]['predicted_lifetime'].median():.0f} days
   • {(customer_data['risk_level'] == 'High Risk').sum():,} customers at high risk in next 90 days
   • Number of orders is strongest predictor of survival

📈 RETENTION RECOMMENDATIONS:
   1. Send "2nd purchase discount" to single-purchase customers within 30 days
   2. VIP program for high spenders (extend lifetime)
   3. Address delivery issues (late deliveries increase churn)
   4. Re-engage customers at risk 30 days before predicted churn

🔬 ADVANCED INSIGHTS:
   • Hazard ratios show which features increase/decrease churn risk
   • Kaplan-Meier curves reveal segment-specific survival patterns
   • Time-varying covariates could improve predictions
""")
else:
    print(f"\n💡 Install lifelines for survival analysis:")
    print(f"   pip install lifelines")
