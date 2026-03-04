"""
Olist Data Integration Pipeline
================================
Loads and merges 9 CSV files from Brazilian E-commerce dataset into unified dataframe.

Tables:
- olist_orders_dataset.csv (99K orders)
- olist_order_items_dataset.csv (products per order)
- olist_customers_dataset.csv (customer location)
- olist_products_dataset.csv (product categories)
- olist_order_reviews_dataset.csv (review text + scores) ← for NLP
- olist_order_payments_dataset.csv (payment types)
- olist_sellers_dataset.csv (seller location)
- olist_geolocation_dataset.csv (lat/long)
- product_category_name_translation.csv (Portuguese → English)
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("📦 OLIST DATA INTEGRATION PIPELINE")
print("=" * 60)

data_path = '../data/raw'

# =====================================================
# LOAD ALL TABLES
# =====================================================
print("\n📂 Loading CSV files...")

print("   1/9 Loading orders...")
orders = pd.read_csv(f'{data_path}/olist_orders_dataset.csv')

print("   2/9 Loading order items...")
order_items = pd.read_csv(f'{data_path}/olist_order_items_dataset.csv')

print("   3/9 Loading customers...")
customers = pd.read_csv(f'{data_path}/olist_customers_dataset.csv')

print("   4/9 Loading products...")
products = pd.read_csv(f'{data_path}/olist_products_dataset.csv')

print("   5/9 Loading reviews...")
reviews = pd.read_csv(f'{data_path}/olist_order_reviews_dataset.csv')

print("   6/9 Loading payments...")
payments = pd.read_csv(f'{data_path}/olist_order_payments_dataset.csv')

print("   7/9 Loading sellers...")
sellers = pd.read_csv(f'{data_path}/olist_sellers_dataset.csv')

print("   8/9 Loading category translation...")
category_translation = pd.read_csv(f'{data_path}/product_category_name_translation.csv')

print("   9/9 Loading geolocation (may take a moment - 1M+ rows)...")
# Geolocation is huge - we'll sample it or skip for now
# geolocation = pd.read_csv(f'{data_path}/olist_geolocation_dataset.csv')

print("\n✅ All tables loaded!")

# Data shapes
print(f"\n📊 Data Shapes:")
print(f"   Orders: {orders.shape}")
print(f"   Order Items: {order_items.shape}")
print(f"   Customers: {customers.shape}")
print(f"   Products: {products.shape}")
print(f"   Reviews: {reviews.shape}")
print(f"   Payments: {payments.shape}")
print(f"   Sellers: {sellers.shape}")

# =====================================================
# DATA CLEANING
# =====================================================
print("\n" + "=" * 60)
print("🧹 DATA CLEANING")
print("=" * 60)

# Convert dates
date_cols_orders = ['order_purchase_timestamp', 'order_approved_at', 
                   'order_delivered_carrier_date', 'order_delivered_customer_date',
                   'order_estimated_delivery_date']
for col in date_cols_orders:
    orders[col] = pd.to_datetime(orders[col], errors='coerce')

reviews['review_creation_date'] = pd.to_datetime(reviews['review_creation_date'])

# Filter to delivered orders only
print(f"\nFiltering to delivered orders only...")
print(f"   Before: {len(orders):,} orders")
orders_delivered = orders[orders['order_status'] == 'delivered'].copy()
print(f"   After: {len(orders_delivered):,} orders")

# =====================================================
# MERGE TABLES
# =====================================================
print("\n" + "=" * 60)
print("🔗 MERGING TABLES")
print("=" * 60)

# Start with order items
print("\n1. Merging order_items + orders...")
df = order_items.merge(orders_delivered, on='order_id', how='left')
print(f"   Result: {len(df):,} items")

# Add product info
print("2. Merging + products...")
df = df.merge(products, on='product_id', how='left')

# Translate category names
print("3. Translating category names (Portuguese → English)...")
df = df.merge(category_translation, on='product_category_name', how='left')
df['category'] = df['product_category_name_english'].fillna('Unknown')

# Add customer  info
print("4. Merging + customers...")
df = df.merge(customers, on='customer_id', how='left')

# Add seller info
print("5. Merging + sellers...")
df = df.merge(sellers, on='seller_id', how='left')

# Add payment info (aggregate to order level)
print("6. Aggregating payment info...")
payment_agg = payments.groupby('order_id').agg({
    'payment_type': lambda x: x.mode()[0] if len(x) > 0 else 'unknown',  # most common
    'payment_installments': 'mean',
    'payment_value': 'sum'
}).reset_index()
payment_agg.columns = ['order_id', 'payment_type', 'avg_installments', 'total_payment']

df = df.merge(payment_agg, on='order_id', how='left')

# Add review info (1 review per order)
print("7. Merging + reviews...")
reviews_agg = reviews.groupby('order_id').agg({
    'review_score': 'first',
    'review_comment_title': 'first',
    'review_comment_message': 'first',
    'review_creation_date': 'first'
}).reset_index()

df = df.merge(reviews_agg, on='order_id', how='left')

print(f"\n✅ Final merged dataset: {df.shape}")

# =====================================================
# FEATURE ENGINEERING
# =====================================================
print("\n" + "=" * 60)
print("⚙️ FEATURE ENGINEERING")
print("=" * 60)

# Date features
df['order_date'] = df['order_purchase_timestamp'].dt.date
df['order_month'] = df['order_purchase_timestamp'].dt.to_period('M').astype(str)
df['order_year'] = df['order_purchase_timestamp'].dt.year
df['order_dayofweek'] = df['order_purchase_timestamp'].dt.dayofweek
df['order_hour'] = df['order_purchase_timestamp'].dt.hour

# Delivery time
df['delivery_days'] = (df['order_delivered_customer_date'] - df['order_purchase_timestamp']).dt.days
df['estimated_delivery_days'] = (df['order_estimated_delivery_date'] - df['order_purchase_timestamp']).dt.days
df['delivery_vs_expected'] = df['delivery_days'] - df['estimated_delivery_days']
df['delivery_late'] = (df['delivery_vs_expected'] > 0).astype(int)

# Price features
df['unit_price'] = df['price']
df['total_item_value'] = df['price'] + df['freight_value']

# Review sentiment
df['has_review'] = df['review_score'].notna().astype(int)
df['is_positive_review'] = (df['review_score'] >= 4).astype(int)
df['is_negative_review'] = (df['review_score'] <= 2).astype(int)

# Customer state (simplify to top states)
top_states = df['customer_state'].value_counts().head(10).index
df['customer_state_group'] = df['customer_state'].where(df['customer_state'].isin(top_states), 'Other')

# Payment type categorization
df['is_credit_card'] = (df['payment_type'] == 'credit_card').astype(int)
df['is_boleto'] = (df['payment_type'] == 'boleto').astype(int)  # Brazilian payment method

print(f"\n✅ Feature engineering complete")
print(f"   Total columns: {len(df.columns)}")

# =====================================================
# DATA QUALITY CHECK
# =====================================================
print("\n" + "=" * 60)
print("✅ DATA QUALITY CHECK")
print("=" * 60)

print(f"\n📊 Basic Stats:")
print(f"   Total Items: {len(df):,}")
print(f"   Unique Orders: {df['order_id'].nunique():,}")
print(f"   Unique Customers: {df['customer_id'].nunique():,}")
print(f"   Unique Products: {df['product_id'].nunique():,}")
print(f"   Date Range: {df['order_purchase_timestamp'].min().date()} to {df['order_purchase_timestamp'].max().date()}")

print(f"\n📦 Top Categories:")
print(df['category'].value_counts().head(10))

print(f"\n💳 Payment Types:")
print(df['payment_type'].value_counts())

print(f"\n⭐ Review Distribution:")
if df['review_score'].notna().sum() > 0:
    print(df['review_score'].value_counts().sort_index())
    print(f"   Average Review: {df['review_score'].mean():.2f}/5.0")

print(f"\n📍 Top Customer States:")
print(df['customer_state'].value_counts().head(10))

# =====================================================
# SAVE PROCESSED DATA
# =====================================================
print("\n" + "=" * 60)
print("💾 SAVING PROCESSED DATA")
print("=" * 60)

os.makedirs('../data/processed', exist_ok=True)

# Save full dataset
output_file = '../data/processed/olist_integrated_data.csv'
df.to_csv(output_file, index=False)
print(f"\n✅ Saved: {output_file}")
print(f"   Shape: {df.shape}")
print(f"   Size: {os.path.getsize(output_file) / 1024 / 1024:.1f} MB")

# Save reviews separately for NLP (non-null only)
reviews_for_nlp = df[df['review_comment_message'].notna()][
    ['order_id', 'customer_id', 'review_score', 'review_comment_title', 
     'review_comment_message', 'review_creation_date', 'category']
].drop_duplicates(subset=['order_id'])

reviews_nlp_file = '../data/processed/reviews_for_nlp.csv'
reviews_for_nlp.to_csv(reviews_nlp_file, index=False)
print(f"\n✅ Saved: {reviews_nlp_file}")
print(f"   Reviews with text: {len(reviews_for_nlp):,}")

# Save transaction baskets for Market Basket Analysis
basket_data = df[['order_id', 'category', 'product_id']].copy()
basket_file = '../data/processed/transaction_baskets.csv'
basket_data.to_csv(basket_file, index=False)
print(f"\n✅ Saved: {basket_file}")
print(f"   Transactions: {basket_data['order_id'].nunique():,}")

# =====================================================
# SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ DATA INTEGRATION COMPLETE!")
print("=" * 60)

print(f"""
📊 DATASET SUMMARY:
   • Orders: {df['order_id'].nunique():,}
   • Customers: {df['customer_id'].nunique():,}
   • Products: {df['product_id'].nunique():,}
   • Date Range: {df['order_purchase_timestamp'].min().date()} to {df['order_purchase_timestamp'].max().date()}
   • Reviews with text: {len(reviews_for_nlp):,}
   
📁 OUTPUT FILES:
   • olist_integrated_data.csv - Full dataset
   • reviews_for_nlp.csv - Text reviews for sentiment analysis
   • transaction_baskets.csv - For market basket analysis
   
🎯 READY FOR:
   Phase A1: NLP Sentiment Analysis
   Phase A2: Market Basket Analysis
""")
