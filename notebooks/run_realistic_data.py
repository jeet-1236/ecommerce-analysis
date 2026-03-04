"""
Realistic Data Enhancement Script
===================================
Fixes the synthetic data to have realistic patterns:
1. Log-normal spending distribution (few big spenders, many small)
2. Real festival order value boosts (30-100% higher during Diwali)
3. Meaningful city-tier AOV differences
4. Repeat customer behavior (power-law: most buy once, some buy a lot)
5. Seasonal trends (more orders during festive quarter)

This makes our statistical tests and ML models actually find patterns!
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

print("=" * 60)
print("🔧 REGENERATING REALISTIC DATA")
print("=" * 60)

# =====================================================
# CONFIGURATION - The "real" patterns we want to simulate
# =====================================================

# Maharashtra cities with tiers
CITIES = {
    'Mumbai':      {'tier': 'Metro', 'weight': 0.35, 'aov_mult': 1.40},
    'Pune':        {'tier': 'Metro', 'weight': 0.20, 'aov_mult': 1.30},
    'Nagpur':      {'tier': 'Tier1', 'weight': 0.10, 'aov_mult': 1.10},
    'Nashik':      {'tier': 'Tier1', 'weight': 0.08, 'aov_mult': 1.05},
    'Thane':       {'tier': 'Tier1', 'weight': 0.07, 'aov_mult': 1.15},
    'Aurangabad':  {'tier': 'Tier2', 'weight': 0.05, 'aov_mult': 0.90},
    'Solapur':     {'tier': 'Tier2', 'weight': 0.04, 'aov_mult': 0.85},
    'Kolhapur':    {'tier': 'Tier2', 'weight': 0.04, 'aov_mult': 0.88},
    'Navi Mumbai': {'tier': 'Tier2', 'weight': 0.04, 'aov_mult': 1.20},
    'Latur':       {'tier': 'Tier3', 'weight': 0.01, 'aov_mult': 0.70},
    'Sangli':      {'tier': 'Tier3', 'weight': 0.01, 'aov_mult': 0.68},
    'Ahmednagar':  {'tier': 'Tier3', 'weight': 0.01, 'aov_mult': 0.72},
}

# Category configs with log-normal parameters
CATEGORIES = {
    'Electronics':             {'weight': 0.20, 'mean_log': 7.5, 'std_log': 1.0},   # ₹500-₹50000
    'Fashion':                 {'weight': 0.25, 'mean_log': 6.5, 'std_log': 0.8},   # ₹300-₹5000
    'Beauty & Personal Care':  {'weight': 0.15, 'mean_log': 6.0, 'std_log': 0.7},   # ₹200-₹3000
    'Home & Kitchen':          {'weight': 0.15, 'mean_log': 7.0, 'std_log': 0.9},   # ₹500-₹15000
    'Groceries':               {'weight': 0.10, 'mean_log': 5.8, 'std_log': 0.6},   # ₹200-₹1500
    'Baby & Kids':             {'weight': 0.08, 'mean_log': 6.8, 'std_log': 0.8},   # ₹400-₹8000
    'Sports & Fitness':        {'weight': 0.04, 'mean_log': 6.9, 'std_log': 0.9},   # ₹400-₹10000
    'Books & Stationery':      {'weight': 0.03, 'mean_log': 5.3, 'std_log': 0.5},   # ₹100-₹500
}

# Payment methods by tier (more realistic skew)
PAYMENT_METRO = {'UPI': 0.48, 'Credit Card': 0.18, 'Debit Card': 0.14, 'COD': 0.12, 'Net Banking': 0.05, 'Wallet': 0.03}
PAYMENT_TIER1 = {'UPI': 0.42, 'COD': 0.22, 'Debit Card': 0.15, 'Credit Card': 0.10, 'Net Banking': 0.06, 'Wallet': 0.05}
PAYMENT_TIER2 = {'COD': 0.38, 'UPI': 0.30, 'Debit Card': 0.15, 'Credit Card': 0.07, 'Net Banking': 0.05, 'Wallet': 0.05}
PAYMENT_TIER3 = {'COD': 0.50, 'UPI': 0.22, 'Debit Card': 0.13, 'Credit Card': 0.05, 'Net Banking': 0.05, 'Wallet': 0.05}

# Festivals with REAL boosts on volume AND value
FESTIVALS = [
    {'name': 'Republic Day Sale',  'start': '2024-01-20', 'end': '2024-01-26', 'vol_boost': 1.5, 'val_boost': 1.25},
    {'name': 'Holi',               'start': '2024-03-20', 'end': '2024-03-25', 'vol_boost': 1.6, 'val_boost': 1.35},
    {'name': 'Gudi Padwa',         'start': '2024-04-09', 'end': '2024-04-11', 'vol_boost': 1.8, 'val_boost': 1.50},
    {'name': 'Independence Day',   'start': '2024-08-10', 'end': '2024-08-15', 'vol_boost': 1.7, 'val_boost': 1.30},
    {'name': 'Ganesh Chaturthi',   'start': '2024-09-07', 'end': '2024-09-17', 'vol_boost': 2.0, 'val_boost': 1.60},
    {'name': 'Navratri',           'start': '2024-10-03', 'end': '2024-10-12', 'vol_boost': 1.8, 'val_boost': 1.45},
    {'name': 'Diwali',             'start': '2024-10-29', 'end': '2024-11-05', 'vol_boost': 3.0, 'val_boost': 2.00},
    {'name': 'Black Friday',       'start': '2024-11-29', 'end': '2024-12-02', 'vol_boost': 1.4, 'val_boost': 1.20},
    {'name': 'Christmas',          'start': '2024-12-20', 'end': '2025-01-02', 'vol_boost': 1.5, 'val_boost': 1.25},
    {'name': 'Republic Day Sale',  'start': '2025-01-20', 'end': '2025-01-26', 'vol_boost': 1.5, 'val_boost': 1.25},
    {'name': 'Holi',               'start': '2025-03-14', 'end': '2025-03-18', 'vol_boost': 1.6, 'val_boost': 1.35},
    {'name': 'Gudi Padwa',         'start': '2025-03-30', 'end': '2025-04-01', 'vol_boost': 1.8, 'val_boost': 1.50},
    {'name': 'Independence Day',   'start': '2025-08-10', 'end': '2025-08-15', 'vol_boost': 1.7, 'val_boost': 1.30},
]

# =====================================================
# STEP 1: Generate repeat customer pool
# =====================================================
print("\n👥 Creating customer pool with repeat behavior...")

# Power-law distribution for customer purchases
# Most customers buy 1-2 times, some buy 20+ times
n_customers = 15000
# Zipf distribution gives us power-law behavior
purchase_counts = np.random.zipf(1.5, n_customers)
purchase_counts = np.clip(purchase_counts, 1, 30)  # cap at 30 orders

# Assign each customer a "home" city
city_names = list(CITIES.keys())
city_weights = [CITIES[c]['weight'] for c in city_names]
customer_cities = np.random.choice(city_names, size=n_customers, p=city_weights)

# Assign each customer a "spending level" (lognormal - some are big spenders)
customer_spending_multiplier = np.random.lognormal(mean=0, sigma=0.5, size=n_customers)

# Assign primary category interest (customers tend to shop in 1-2 categories)
cat_names = list(CATEGORIES.keys())
cat_weights = [CATEGORIES[c]['weight'] for c in cat_names]
customer_primary_cat = np.random.choice(cat_names, size=n_customers, p=cat_weights)

total_orders = int(purchase_counts.sum())
print(f"   Total customers: {n_customers:,}")
print(f"   Total orders: {total_orders:,}")
print(f"   Avg orders/customer: {purchase_counts.mean():.1f}")
print(f"   1-order customers: {(purchase_counts == 1).sum():,} ({(purchase_counts == 1).mean()*100:.0f}%)")
print(f"   5+ order customers: {(purchase_counts >= 5).sum():,} ({(purchase_counts >= 5).mean()*100:.0f}%)")

# =====================================================
# STEP 2: Generate orders with realistic patterns
# =====================================================
print("\n📦 Generating orders with realistic patterns...")

start_date = pd.Timestamp('2023-09-01')
end_date = pd.Timestamp('2025-09-01')
total_days = (end_date - start_date).days

# Precompute festival lookup
def get_festival(date):
    for f in FESTIVALS:
        s, e = pd.Timestamp(f['start']), pd.Timestamp(f['end'])
        if s <= date <= e:
            return f['name'], f['vol_boost'], f['val_boost']
    return None, 1.0, 1.0

# Generate daily weights (seasonality)
# More orders in Oct-Nov (festive season), fewer in Jan-Mar
dates = pd.date_range(start_date, end_date, freq='D')
daily_weights = np.ones(len(dates))
for i, d in enumerate(dates):
    month = d.month
    # Seasonal pattern
    if month in [10, 11]:        # Festive season
        daily_weights[i] = 1.8
    elif month in [9, 12]:       # Pre/post festive
        daily_weights[i] = 1.3
    elif month in [1, 2, 3]:     # Slow period
        daily_weights[i] = 0.7
    elif month in [6, 7]:        # Monsoon slowdown
        daily_weights[i] = 0.8
    
    # Weekend boost
    if d.dayofweek >= 5:
        daily_weights[i] *= 1.15
    
    # Festival boost on volume
    _, vol_boost, _ = get_festival(d)
    daily_weights[i] *= vol_boost

daily_weights /= daily_weights.sum()  # normalize

orders = []
order_counter = 0

for cust_idx in range(n_customers):
    n_orders = int(purchase_counts[cust_idx])
    city = customer_cities[cust_idx]
    tier = CITIES[city]['tier']
    spend_mult = customer_spending_multiplier[cust_idx]
    primary_cat = customer_primary_cat[cust_idx]
    
    cust_id = f"CUST_{str(cust_idx + 1).zfill(5)}"
    
    # Generate order dates (clustered for repeat customers - they shop in bursts)
    if n_orders == 1:
        order_dates = [pd.Timestamp(np.random.choice(dates, p=daily_weights))]
    else:
        # First order is random, subsequent orders tend to cluster
        first_date = pd.Timestamp(np.random.choice(dates, p=daily_weights))
        order_dates = [first_date]
        for _ in range(n_orders - 1):
            # 60% chance to buy within 60 days of last purchase, 40% random
            if np.random.random() < 0.6:
                days_gap = int(np.random.exponential(30)) + 1
                next_date = order_dates[-1] + timedelta(days=days_gap)
                if next_date > end_date:
                    next_date = pd.Timestamp(np.random.choice(dates, p=daily_weights))
            else:
                next_date = pd.Timestamp(np.random.choice(dates, p=daily_weights))
            order_dates.append(next_date)
        order_dates.sort()
    
    for order_date in order_dates:
        order_counter += 1
        
        # Category: 70% primary, 30% random
        if np.random.random() < 0.7:
            category = primary_cat
        else:
            category = np.random.choice(cat_names, p=cat_weights)
        
        # Check festival
        fest_name, _, val_boost = get_festival(order_date)
        is_festival = fest_name is not None
        
        # Generate order value using LOG-NORMAL distribution
        cat_cfg = CATEGORIES[category]
        base_value = np.random.lognormal(mean=cat_cfg['mean_log'], sigma=cat_cfg['std_log'])
        
        # Apply multipliers
        aov_mult = CITIES[city]['aov_mult']
        value = base_value * aov_mult * spend_mult
        
        # Festival boost on VALUE
        if is_festival:
            value *= val_boost
        
        # Clip to realistic range
        value = np.clip(value, 50, 150000)
        value = round(value, 2)
        
        # Payment method by tier
        if tier == 'Metro':
            pay_dict = PAYMENT_METRO
        elif tier == 'Tier1':
            pay_dict = PAYMENT_TIER1
        elif tier == 'Tier2':
            pay_dict = PAYMENT_TIER2
        else:
            pay_dict = PAYMENT_TIER3
        
        # High-value orders less likely to be COD
        if value > 5000:
            # Shift away from COD for expensive orders
            adjusted_pay = dict(pay_dict)
            cod_reduction = adjusted_pay.get('COD', 0) * 0.4
            adjusted_pay['COD'] = adjusted_pay.get('COD', 0) - cod_reduction
            adjusted_pay['Credit Card'] = adjusted_pay.get('Credit Card', 0) + cod_reduction * 0.5
            adjusted_pay['UPI'] = adjusted_pay.get('UPI', 0) + cod_reduction * 0.5
            total = sum(adjusted_pay.values())
            pay_methods = list(adjusted_pay.keys())
            pay_probs = [v/total for v in adjusted_pay.values()]
        else:
            pay_methods = list(pay_dict.keys())
            pay_probs = list(pay_dict.values())
        
        payment = np.random.choice(pay_methods, p=pay_probs)
        
        # Discount
        if is_festival:
            discount_pct = np.random.choice([10, 15, 20, 25, 30, 40, 50, 60], 
                                              p=[0.05, 0.10, 0.15, 0.20, 0.20, 0.15, 0.10, 0.05])
        else:
            discount_pct = np.random.choice([0, 0, 5, 5, 10, 10, 15, 20],
                                              p=[0.25, 0.15, 0.15, 0.10, 0.15, 0.10, 0.05, 0.05])
        
        discount_amt = round(value * discount_pct / 100, 2)
        final_amt = round(value - discount_amt, 2)
        
        orders.append({
            'order_id': f"ORD_{str(order_counter).zfill(6)}",
            'customer_id': cust_id,
            'order_date': order_date,
            'city': city,
            'city_tier': tier,
            'state': 'Maharashtra',
            'category': category,
            'order_value': value,
            'discount_percent': discount_pct,
            'discount_amount': discount_amt,
            'final_amount': final_amt,
            'payment_method': payment,
            'is_festival_order': is_festival,
            'festival_name': fest_name if fest_name else 'None',
        })
    
    if (cust_idx + 1) % 3000 == 0:
        print(f"   ✓ Processed {cust_idx + 1}/{n_customers} customers...")

df = pd.DataFrame(orders)
df = df.sort_values('order_date').reset_index(drop=True)

print(f"\n✅ Generated {len(df):,} orders")

# =====================================================
# STEP 3: Verify realistic patterns
# =====================================================
print("\n" + "=" * 60)
print("📊 DATA QUALITY CHECK - Is it realistic now?")
print("=" * 60)

# Check 1: AOV by tier
print("\n📍 AOV by City Tier:")
tier_aov = df.groupby('city_tier')['order_value'].agg(['mean', 'median', 'count'])
for tier in ['Metro', 'Tier1', 'Tier2', 'Tier3']:
    if tier in tier_aov.index:
        row = tier_aov.loc[tier]
        print(f"   {tier:6s}: Mean=₹{row['mean']:,.0f}, Median=₹{row['median']:,.0f}, Orders={int(row['count']):,}")

# Check 2: Festival vs Regular
print("\n🎉 Festival vs Regular:")
fest_aov = df.groupby('is_festival_order')['order_value'].mean()
print(f"   Regular: ₹{fest_aov[False]:,.0f}")
print(f"   Festival: ₹{fest_aov[True]:,.0f}")
print(f"   Festival lift: {((fest_aov[True] / fest_aov[False]) - 1) * 100:.1f}%")

# Check 3: Payment by tier
print("\n💳 COD % by Tier:")
for tier in ['Metro', 'Tier1', 'Tier2', 'Tier3']:
    tier_df = df[df['city_tier'] == tier]
    cod_pct = (tier_df['payment_method'] == 'COD').mean() * 100
    print(f"   {tier:6s}: {cod_pct:.1f}% COD")

# Check 4: Customer frequency distribution
print("\n👥 Customer purchase frequency:")
cust_freq = df.groupby('customer_id').size()
print(f"   1 order: {(cust_freq == 1).sum():,} ({(cust_freq == 1).mean()*100:.0f}%)")
print(f"   2-3 orders: {((cust_freq >= 2) & (cust_freq <= 3)).sum():,}")
print(f"   4-10 orders: {((cust_freq >= 4) & (cust_freq <= 10)).sum():,}")
print(f"   10+ orders: {(cust_freq > 10).sum():,}")

# Check 5: Order value distribution (should be right-skewed)
print(f"\n📊 Order Value Distribution:")
print(f"   Mean: ₹{df['order_value'].mean():,.0f}")
print(f"   Median: ₹{df['order_value'].median():,.0f}")
print(f"   Skewness: {df['order_value'].skew():.2f} (should be > 1 for right-skew)")
print(f"   Min: ₹{df['order_value'].min():,.0f}, Max: ₹{df['order_value'].max():,.0f}")

# =====================================================
# STEP 4: Save
# =====================================================
print("\n" + "=" * 60)
print("💾 SAVING DATA")
print("=" * 60)

os.makedirs('../data/processed', exist_ok=True)
df.to_csv('../data/processed/indian_ecommerce_data.csv', index=False)
print(f"   ✅ Saved to data/processed/indian_ecommerce_data.csv")
print(f"   Shape: {df.shape}")

# Also save customer summary for quick access
cust_summary = df.groupby('customer_id').agg(
    n_orders=('order_id', 'count'),
    total_spend=('order_value', 'sum'),
    avg_order_value=('order_value', 'mean'),
    first_order=('order_date', 'min'),
    last_order=('order_date', 'max'),
    city=('city', 'first'),
    tier=('city_tier', 'first'),
).reset_index()
cust_summary.to_csv('../data/processed/customer_summary.csv', index=False)
print(f"   ✅ Saved customer summary ({len(cust_summary):,} customers)")

print("\n" + "=" * 60)
print("✅ REALISTIC DATA GENERATION COMPLETE!")
print("=" * 60)
print("\n💡 Key improvements over v1:")
print("   • Log-normal order values (right-skewed like real data)")
print("   • 30-100% higher AOV during festivals (real festival effect)")
print("   • 40% higher AOV in Metro vs Tier 3 (real tier differences)")
print("   • Power-law customer frequency (most buy once, few are loyal)")
print("   • Seasonal order volume patterns (festive season spike)")
print("   • COD preference inversely correlates with city tier")
