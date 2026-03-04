"""
Indian E-commerce Synthetic Data Generator
==========================================
Generates realistic Indian-specific features to enhance base datasets.
Focused on Maharashtra (Mumbai/Pune region) for targeting local companies.

Author: AI & Data Science Student
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)


class IndianEcommerceGenerator:
    """
    Generates synthetic Indian e-commerce data features.
    
    Why synthetic data?
    - Real datasets lack Indian context (payment methods, festivals, geography)
    - We need to simulate realistic patterns for meaningful analysis
    - Helps demonstrate understanding of Indian market nuances
    """
    
    def __init__(self):
        # Maharashtra cities with their tiers and approximate population weights
        self.maharashtra_cities = {
            # Metro cities
            'Mumbai': {'tier': 'Metro', 'weight': 0.35, 'pin_prefix': '400'},
            'Pune': {'tier': 'Metro', 'weight': 0.20, 'pin_prefix': '411'},
            # Tier 1 cities
            'Nagpur': {'tier': 'Tier1', 'weight': 0.10, 'pin_prefix': '440'},
            'Nashik': {'tier': 'Tier1', 'weight': 0.08, 'pin_prefix': '422'},
            'Thane': {'tier': 'Tier1', 'weight': 0.07, 'pin_prefix': '400'},
            # Tier 2 cities
            'Aurangabad': {'tier': 'Tier2', 'weight': 0.05, 'pin_prefix': '431'},
            'Solapur': {'tier': 'Tier2', 'weight': 0.04, 'pin_prefix': '413'},
            'Kolhapur': {'tier': 'Tier2', 'weight': 0.04, 'pin_prefix': '416'},
            'Navi Mumbai': {'tier': 'Tier2', 'weight': 0.04, 'pin_prefix': '400'},
            # Tier 3 cities
            'Sangli': {'tier': 'Tier3', 'weight': 0.01, 'pin_prefix': '416'},
            'Ahmednagar': {'tier': 'Tier3', 'weight': 0.01, 'pin_prefix': '414'},
            'Latur': {'tier': 'Tier3', 'weight': 0.01, 'pin_prefix': '413'},
        }
        
        # Indian payment methods with realistic distribution
        # UPI has grown massively in India - reflects 2024 trends
        self.payment_methods = {
            'UPI': 0.45,           # PhonePe, GPay, Paytm dominate
            'COD': 0.25,           # Still significant in tier 2/3
            'Credit Card': 0.12,   # Metro users primarily
            'Debit Card': 0.10,    # More common than credit
            'Net Banking': 0.05,   # Decreasing usage
            'Wallet': 0.03,        # Paytm, Amazon Pay
        }
        
        # Festival calendar for 2024-2025 (financial year perspective)
        # These dates affect buying patterns significantly in India
        self.festivals_2024_25 = [
            {'name': 'Republic Day Sale', 'start': '2024-01-20', 'end': '2024-01-26', 'boost': 1.3},
            {'name': 'Holi', 'start': '2024-03-20', 'end': '2024-03-25', 'boost': 1.4},
            {'name': 'Gudi Padwa', 'start': '2024-04-09', 'end': '2024-04-11', 'boost': 1.5},  # Maharashtra specific!
            {'name': 'Independence Day Sale', 'start': '2024-08-10', 'end': '2024-08-15', 'boost': 1.4},
            {'name': 'Ganesh Chaturthi', 'start': '2024-09-07', 'end': '2024-09-17', 'boost': 1.6},  # Huge in Maharashtra
            {'name': 'Navratri', 'start': '2024-10-03', 'end': '2024-10-12', 'boost': 1.5},
            {'name': 'Dussehra', 'start': '2024-10-12', 'end': '2024-10-13', 'boost': 1.4},
            {'name': 'Diwali', 'start': '2024-10-29', 'end': '2024-11-03', 'boost': 2.0},  # Biggest sale period
            {'name': 'Black Friday', 'start': '2024-11-29', 'end': '2024-12-02', 'boost': 1.3},
            {'name': 'Christmas/New Year', 'start': '2024-12-20', 'end': '2025-01-02', 'boost': 1.3},
            {'name': 'Republic Day Sale', 'start': '2025-01-20', 'end': '2025-01-26', 'boost': 1.3},
        ]
        
        # Product categories relevant to target companies
        self.categories = {
            'Fashion': 0.25,           # Myntra, Nykaa
            'Electronics': 0.20,       # Flipkart, Amazon
            'Beauty & Personal Care': 0.15,  # Nykaa specialty
            'Home & Kitchen': 0.15,    # JioMart
            'Groceries': 0.10,         # JioMart, BigBasket
            'Baby & Kids': 0.08,       # FirstCry specialty
            'Sports & Fitness': 0.04,
            'Books & Stationery': 0.03,
        }
        
        print("✅ IndianEcommerceGenerator initialized!")
        print(f"   📍 Cities loaded: {len(self.maharashtra_cities)}")
        print(f"   💳 Payment methods: {len(self.payment_methods)}")
        print(f"   🎉 Festivals configured: {len(self.festivals_2024_25)}")
    
    
    def generate_city(self, n=1):
        """
        Generate random Indian cities based on population weights.
        Metro cities have higher probability.
        """
        cities = list(self.maharashtra_cities.keys())
        weights = [self.maharashtra_cities[c]['weight'] for c in cities]
        
        return np.random.choice(cities, size=n, p=weights)
    
    
    def get_city_tier(self, city):
        """Get the tier classification for a city."""
        return self.maharashtra_cities.get(city, {}).get('tier', 'Unknown')
    
    
    def generate_pincode(self, city):
        """Generate a realistic pincode for the given city."""
        prefix = self.maharashtra_cities.get(city, {}).get('pin_prefix', '400')
        suffix = str(random.randint(0, 99)).zfill(3)
        return prefix + suffix
    
    
    def generate_payment_method(self, n=1, city_tier=None):
        """
        Generate payment methods with tier-based adjustments.
        
        Insight: Tier 2/3 cities have higher COD preference,
        while Metro cities prefer digital payments.
        """
        methods = list(self.payment_methods.keys())
        probs = list(self.payment_methods.values())
        
        # Adjust probabilities based on city tier
        if city_tier in ['Tier2', 'Tier3']:
            # Increase COD, decrease UPI for smaller cities
            probs = [0.35, 0.40, 0.08, 0.10, 0.04, 0.03]  # UPI, COD, CC, DC, NB, Wallet
        elif city_tier == 'Metro':
            # Metro users prefer digital payments
            probs = [0.50, 0.15, 0.15, 0.12, 0.05, 0.03]
        
        return np.random.choice(methods, size=n, p=probs)
    
    
    def is_festival_period(self, date):
        """
        Check if a date falls within a festival period.
        Returns festival name and revenue boost multiplier.
        """
        if isinstance(date, str):
            date = pd.to_datetime(date)
        
        for festival in self.festivals_2024_25:
            start = pd.to_datetime(festival['start'])
            end = pd.to_datetime(festival['end'])
            
            if start <= date <= end:
                return festival['name'], festival['boost']
        
        return None, 1.0
    
    
    def generate_category(self, n=1):
        """Generate random product categories."""
        categories = list(self.categories.keys())
        weights = list(self.categories.values())
        
        return np.random.choice(categories, size=n, p=weights)
    
    
    def generate_order_value(self, category, city_tier, is_festival=False):
        """
        Generate realistic order values based on:
        - Category (electronics > groceries)
        - City tier (metro has higher AOV)
        - Festival period (increased spending)
        
        These are based on Indian e-commerce averages.
        """
        # Base order values by category (in INR)
        base_values = {
            'Fashion': (500, 3000),
            'Electronics': (2000, 25000),
            'Beauty & Personal Care': (300, 2000),
            'Home & Kitchen': (500, 8000),
            'Groceries': (200, 1500),
            'Baby & Kids': (400, 4000),
            'Sports & Fitness': (500, 5000),
            'Books & Stationery': (100, 800),
        }
        
        min_val, max_val = base_values.get(category, (300, 2000))
        
        # City tier multiplier
        tier_multiplier = {
            'Metro': 1.3,
            'Tier1': 1.1,
            'Tier2': 0.95,
            'Tier3': 0.85,
        }
        multiplier = tier_multiplier.get(city_tier, 1.0)
        
        # Festival boost
        if is_festival:
            multiplier *= 1.25
        
        # Generate value with some randomness (log-normal distribution for realistic spread)
        base = np.random.uniform(min_val, max_val)
        value = base * multiplier
        
        # Add some noise
        value *= np.random.uniform(0.8, 1.2)
        
        return round(value, 2)
    
    
    def generate_discount(self, is_festival=False, category=None):
        """
        Generate discount percentages.
        
        Insights:
        - Festivals have higher discounts (up to 80%)
        - Electronics and Fashion have deeper discounts
        - Groceries have minimal discounts
        """
        if is_festival:
            # Festival discounts: 10-70%
            return random.choice([10, 15, 20, 25, 30, 40, 50, 60, 70])
        else:
            # Regular discounts: 0-30%
            if category == 'Groceries':
                return random.choice([0, 0, 5, 5, 10])
            elif category in ['Electronics', 'Fashion']:
                return random.choice([0, 5, 10, 15, 20, 25, 30])
            else:
                return random.choice([0, 5, 10, 15, 20])
    
    
    def generate_synthetic_dataset(self, n_orders=10000, start_date='2024-01-01', end_date='2025-01-31'):
        """
        Generate a complete synthetic Indian e-commerce dataset.
        
        This is the main function that creates a realistic dataset
        combining all the Indian-specific features.
        """
        print(f"\n🚀 Generating {n_orders} synthetic orders...")
        print(f"   Date range: {start_date} to {end_date}")
        
        # Generate date range
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        
        orders = []
        
        for i in range(n_orders):
            # Random timestamp
            order_date = np.random.choice(date_range)
            
            # Check if festival period
            festival_name, boost = self.is_festival_period(order_date)
            is_festival = festival_name is not None
            
            # Generate city and related info
            city = self.generate_city(1)[0]
            tier = self.get_city_tier(city)
            pincode = self.generate_pincode(city)
            
            # Generate category
            category = self.generate_category(1)[0]
            
            # Generate payment (influenced by city tier)
            payment = self.generate_payment_method(1, tier)[0]
            
            # Generate order value
            order_value = self.generate_order_value(category, tier, is_festival)
            
            # Generate discount
            discount_pct = self.generate_discount(is_festival, category)
            discount_amount = round(order_value * discount_pct / 100, 2)
            final_amount = round(order_value - discount_amount, 2)
            
            # Customer ID (simulating repeat customers - 70% from existing pool)
            if i < 1000 or random.random() > 0.3:
                customer_id = f"CUST_{str(i % 5000 + 1).zfill(5)}"
            else:
                customer_id = f"CUST_{str(random.randint(1, 5000)).zfill(5)}"
            
            order = {
                'order_id': f"ORD_{str(i+1).zfill(6)}",
                'customer_id': customer_id,
                'order_date': order_date,
                'city': city,
                'city_tier': tier,
                'state': 'Maharashtra',
                'pincode': pincode,
                'category': category,
                'order_value': order_value,
                'discount_percent': discount_pct,
                'discount_amount': discount_amount,
                'final_amount': final_amount,
                'payment_method': payment,
                'is_festival_order': is_festival,
                'festival_name': festival_name if festival_name else 'None',
            }
            
            orders.append(order)
            
            # Progress indicator
            if (i + 1) % 2500 == 0:
                print(f"   ✓ Generated {i + 1}/{n_orders} orders...")
        
        df = pd.DataFrame(orders)
        
        print(f"\n✅ Dataset generated successfully!")
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
        
        return df


# Quick test if running directly
if __name__ == "__main__":
    print("=" * 60)
    print("Testing Indian E-commerce Data Generator")
    print("=" * 60)
    
    generator = IndianEcommerceGenerator()
    
    # Test individual functions
    print("\n📍 Sample cities:", generator.generate_city(5))
    print("💳 Sample payments:", generator.generate_payment_method(5))
    print("🛍️ Sample categories:", generator.generate_category(5))
    
    # Generate a small test dataset
    print("\n" + "-" * 60)
    test_df = generator.generate_synthetic_dataset(n_orders=100)
    print("\n📊 Sample data:")
    print(test_df.head(10).to_string())
    
    # Quick stats
    print("\n📈 Quick Statistics:")
    print(f"   Average Order Value: ₹{test_df['order_value'].mean():.2f}")
    print(f"   Festival Orders: {test_df['is_festival_order'].sum()} ({test_df['is_festival_order'].mean()*100:.1f}%)")
    print(f"   City Distribution:\n{test_df['city'].value_counts().head()}")
