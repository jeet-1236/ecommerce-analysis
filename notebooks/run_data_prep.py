"""
Data Preparation Script
=======================
Run this to generate the processed Indian e-commerce dataset.
This is the script version of notebook 01_data_preparation.ipynb
"""

import pandas as pd
import numpy as np
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_generator import IndianEcommerceGenerator

print("=" * 60)
print("📊 DATA PREPARATION SCRIPT")
print("=" * 60)

# Load datasets
print("\n📂 Loading datasets...")

df_orders = pd.read_csv('../data/raw/Ecommerce Order Dataset/train/df_Orders.csv')
df_customers = pd.read_csv('../data/raw/Ecommerce Order Dataset/train/df_Customers.csv')
df_payments = pd.read_csv('../data/raw/Ecommerce Order Dataset/train/df_Payments.csv')

print(f"   Orders: {df_orders.shape}")
print(f"   Customers: {df_customers.shape}")
print(f"   Payments: {df_payments.shape}")

# Merge tables
print("\n🔗 Merging tables...")
df_merged = df_orders.copy()
df_merged = df_merged.merge(df_customers, on='customer_id', how='left')
df_merged = df_merged.merge(df_payments, on='order_id', how='left')
print(f"   Merged shape: {df_merged.shape}")

# Initialize generator
print("\n🎯 Initializing Indian data generator...")
generator = IndianEcommerceGenerator()

n_records = len(df_merged)

# Add Indian cities
print("\n📍 Adding Indian geography...")
indian_cities = generator.generate_city(n_records)
city_tiers = [generator.get_city_tier(city) for city in indian_cities]
pincodes = [generator.generate_pincode(city) for city in indian_cities]

df_merged['city'] = indian_cities
df_merged['city_tier'] = city_tiers
df_merged['state'] = 'Maharashtra'
df_merged['pincode'] = pincodes

# Add Indian payment methods
print("💳 Adding Indian payment methods...")
indian_payments = [generator.generate_payment_method(1, tier)[0] for tier in df_merged['city_tier']]
df_merged['indian_payment_method'] = indian_payments

# Convert dates
print("📅 Processing dates...")
df_merged['order_date'] = pd.to_datetime(df_merged['order_purchase_timestamp'])
df_merged['order_date'] = df_merged['order_date'] + pd.DateOffset(years=7)  # Shift to 2024-25

# Tag festival orders
print("🎉 Tagging festival orders...")
festival_info = [generator.is_festival_period(date) for date in df_merged['order_date']]
df_merged['festival_name'] = [info[0] if info[0] else 'None' for info in festival_info]
df_merged['is_festival_order'] = [info[0] is not None for info in festival_info]

# Add categories
print("🛍️ Adding product categories...")
indian_categories = generator.generate_category(n_records)
df_merged['category'] = indian_categories

# Convert to INR
print("💰 Converting to INR...")
df_merged['amount_inr'] = df_merged['payment_value'] * 17  # BRL to INR

# Select final columns
final_columns = [
    'order_id', 'customer_id', 'order_date', 
    'city', 'city_tier', 'state', 'pincode',
    'category', 'amount_inr',
    'indian_payment_method', 
    'is_festival_order', 'festival_name',
    'order_status'
]

df_final = df_merged[final_columns].copy()
df_final = df_final.rename(columns={
    'indian_payment_method': 'payment_method',
    'amount_inr': 'order_value'
})

# Summary
print("\n" + "=" * 60)
print("📊 FINAL DATASET SUMMARY")
print("=" * 60)
print(f"\n📝 Total Orders: {len(df_final):,}")
print(f"👥 Unique Customers: {df_final['customer_id'].nunique():,}")
print(f"📅 Date Range: {df_final['order_date'].min().date()} to {df_final['order_date'].max().date()}")
print(f"\n📍 Cities Covered: {df_final['city'].nunique()}")
print(f"🛍️ Categories: {df_final['category'].nunique()}")
print(f"💳 Payment Methods: {df_final['payment_method'].nunique()}")
print(f"\n💰 Average Order Value: ₹{df_final['order_value'].mean():,.2f}")
print(f"💰 Total GMV: ₹{df_final['order_value'].sum():,.2f}")
print(f"\n🎉 Festival Orders: {df_final['is_festival_order'].sum():,} ({df_final['is_festival_order'].mean()*100:.1f}%)")

# City distribution
print("\n📍 Top Cities:")
print(df_final['city'].value_counts().head(5))

# Payment distribution
print("\n💳 Payment Methods:")
print(df_final['payment_method'].value_counts())

# Save
output_path = '../data/processed/indian_ecommerce_data.csv'
os.makedirs('../data/processed', exist_ok=True)
df_final.to_csv(output_path, index=False)
print(f"\n✅ Saved to: {output_path}")

# Create data dictionary
data_dict = {
    'Column': df_final.columns.tolist(),
    'Type': df_final.dtypes.astype(str).tolist(),
    'Description': [
        'Unique order identifier',
        'Unique customer identifier', 
        'Date and time of order',
        'City name (Maharashtra)',
        'City tier (Metro/Tier1/Tier2/Tier3)',
        'State (Maharashtra)',
        'Postal code',
        'Product category',
        'Order value in INR',
        'Payment method used',
        'Whether order was during festival',
        'Name of festival (if applicable)',
        'Order status (delivered, etc.)'
    ]
}
pd.DataFrame(data_dict).to_csv('../data/processed/data_dictionary.csv', index=False)
print("📖 Saved data dictionary!")

print("\n" + "=" * 60)
print("✅ DATA PREPARATION COMPLETE!")
print("=" * 60)
