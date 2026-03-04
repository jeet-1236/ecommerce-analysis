"""
Phase A - Module 2: Market Basket Analysis
===========================================
Discovers product association rules using Apriori algorithm.
Answers: "Customers who bought X also bought Y"

Techniques:
- FP-Growth algorithm (efficient for large datasets)
- Association rule mining (support, confidence, lift)
- Network visualization of product relationships
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
import os
warnings.filterwarnings('ignore')

# Check for mlxtend
try:
    from mlxtend.frequent_patterns import fpgrowth, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    HAS_MLXTEND = True
except ImportError:
    print("⚠️ Warning: mlxtend not installed. Install with: pip install mlxtend")
    HAS_MLXTEND = False

# Check for networkx
try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#FF6B35', '#004E89', '#1A659E', '#F7C59F']

print("=" * 60)
print("🛒 MARKET BASKET ANALYSIS")
print("=" * 60)

# Load data
print("\n📂 Loading transaction baskets...")
df = pd.read_csv('../data/processed/transaction_baskets.csv')
print(f"   Loaded {len(df):,} items from {df['order_id'].nunique():,} orders")

os.makedirs('../reports', exist_ok=True)

# =====================================================
# DATA PREPARATION
# =====================================================
print("\n" + "=" * 60)
print("📊 BASKET STATISTICS")
print("=" * 60)

# Items per basket
items_per_order = df.groupby('order_id').size()
print(f"\n🛍️  Items per Order:")
print(f"   Mean: {items_per_order.mean():.2f}")
print(f"   Median: {items_per_order.median():.0f}")
print(f"   Max: {items_per_order.max()}")

# Category frequency
print(f"\n📦 Top 15 Categories:")
cat_freq = df['category'].value_counts().head(15)
print(cat_freq)

# Filter to top N categories for cleaner analysis
top_n = 30
top_categories = df['category'].value_counts().head(top_n).index
df_filtered = df[df['category'].isin(top_categories)].copy()

print(f"\n✂️  Filtered to top {top_n} categories for analysis")
print(f"   Orders after filter: {df_filtered['order_id'].nunique():,}")

# =====================================================
# MARKET BASKET ANALYSIS
# =====================================================
if HAS_MLXTEND:
    print("\n" + "=" * 60)
    print("🔗 ASSOCIATION RULE MINING")
    print("=" * 60)
    
    # Create basket matrix (one-hot encoded)
    print("\n⚙️  Creating basket matrix...")
    basket = df_filtered.groupby(['order_id', 'category'])['product_id'].count().unstack().fillna(0)
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)
    
    print(f"   Basket shape: {basket.shape}")
    print(f"   Sparsity: {(1 - basket.values.sum() / (basket.shape[0] * basket.shape[1]))*100:.1f}%")
    
    # Find frequent itemsets using FP-Growth
    print(f"\n⛏️  Mining frequent itemsets (min support=1%)...")
    frequent_itemsets = fpgrowth(basket, min_support=0.01, use_colnames=True)
    print(f"   Found {len(frequent_itemsets):,} frequent itemsets")
    
    # Generate association rules
    print(f"\n📐 Generating association rules (min lift=1.2)...")
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2, num_itemsets=len(frequent_itemsets))
    rules = rules.sort_values('lift', ascending=False)
    
    print(f"   Found {len(rules):,} rules")
    
    # Top rules
    print(f"\n🏆 Top 10 Association Rules:")
    print(f"{'No.':<4} {'Antecedent':<30} {'→':<3} {'Consequent':<30} {'Lift':<6} {'Conf':<6}")
    print("-" * 100)
    
    for idx, row in rules.head(10).iterrows():
        ant = ', '.join(list(row['antecedents']))[:28]
        cons = ', '.join(list(row['consequents']))[:28]
        print(f"{idx+1:<4} {ant:<30} →   {cons:<30} {row['lift']:.2f}   {row['confidence']:.2%}")
    
    # Save rules
    rules.to_csv('../data/processed/association_rules.csv', index=False)
    print(f"\n✅ Saved: data/processed/association_rules.csv")
    
    # =====================================================
    # VISUALIZATIONS
    # =====================================================
    print(f"\n📊 Creating visualizations...")
    
    # 1. Top rules scatter plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Support vs Confidence (color by lift)
    scatter = axes[0].scatter(
        rules['support'], 
        rules['confidence'],
        c=rules['lift'],
        s=50,
        alpha=0.6,
        cmap='viridis'
    )
    axes[0].set_xlabel('Support')
    axes[0].set_ylabel('Confidence')
    axes[0].set_title('Association Rules: Support vs Confidence', fontweight='bold')
    plt.colorbar(scatter, ax=axes[0], label='Lift')
    axes[0].grid(alpha=0.3)
    
    # Top rules by lift
    top_10 = rules.head(10).copy()
    top_10['rule'] = top_10.apply(
        lambda x: f"{list(x['antecedents'])[0][:15]} → {list(x['consequents'])[0][:15]}",
        axis=1
    )
    
    axes[1].barh(range(len(top_10)), top_10['lift'], color=COLORS[0])
    axes[1].set_yticks(range(len(top_10)))
    axes[1].set_yticklabels(top_10['rule'], fontsize=9)
    axes[1].set_xlabel('Lift')
    axes[1].set_title('Top 10 Rules by Lift', fontweight='bold')
    axes[1].invert_yaxis()
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../reports/market_basket_rules.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/market_basket_rules.png")
    
    # 2. Network graph of associations
    if HAS_NETWORKX and len(rules) > 0:
        print(f"\n🕸️  Creating product association network...")
        
        # Use top 20 rules for clarity
        G = nx.DiGraph()
        
        for _, row in rules.head(20).iterrows():
            ant = list(row['antecedents'])[0]
            cons = list(row['consequents'])[0]
            lift = row['lift']
            
            G.add_edge(ant, cons, weight=lift)
        
        # Plot network
        fig, ax = plt.subplots(figsize=(14, 10))
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        # Draw edges with varying width based on lift
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        max_weight = max(weights) if weights else 1
        
        nx.draw_networkx_edges(
            G, pos,
            width=[w/max_weight * 3 for w in weights],
            alpha=0.5,
            edge_color='gray',
            arrows=True,
            arrowsize=20,
            ax=ax
        )
        
        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos,
            node_color=COLORS[1],
            node_size=1000,
            alpha=0.8,
            ax=ax
        )
        
        # Draw labels
        nx.draw_networkx_labels(
            G, pos,
            font_size=9,
            font_weight='bold',
            ax=ax
        )
        
        ax.set_title('Product Association Network\n(Top 20 Rules)', fontsize=14, fontweight='bold')
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('../reports/product_association_network.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   ✅ Saved: reports/product_association_network.png")
    
    # =====================================================
    # BUSINESS INSIGHTS
    # =====================================================
    print("\n" + "=" * 60)
    print("💡 BUSINESS INSIGHTS")
    print("=" * 60)
    
    # Find strongest associations
    strong_rules = rules[rules['lift'] > 2.0]
    print(f"\n🔥 Strong Associations (Lift > 2.0): {len(strong_rules)} rules")
    
    if len(strong_rules) > 0:
        print(f"\n   Top 5 Product Bundles:")
        for idx, row in strong_rules.head(5).iterrows():
            ant = list(row['antecedents'])[0]
            cons = list(row['consequents'])[0]
            print(f"   • Buy '{ant}' → likely to buy '{cons}' (Lift={row['lift']:.2f}x)")
    
    # Category clusters
    print(f"\n📦 Recommended Product Bundles:")
    bundles = []
    for _, row in rules.head(5).iterrows():
        bundle = list(row['antecedents']) + list(row['consequents'])
        bundles.append(bundle)
    
    for i, bundle in enumerate(bundles, 1):
        print(f"   Bundle {i}: {', '.join(bundle)}")
    
else:
    print(f"\n⚠️ Market Basket Analysis skipped (mlxtend not installed)")
    print(f"   Install with: pip install mlxtend")

# =====================================================
# SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ MARKET BASKET ANALYSIS COMPLETE!")
print("=" * 60)

if HAS_MLXTEND:
    print(f"""
📊 ANALYSIS SUMMARY:
   • Orders analyzed: {df_filtered['order_id'].nunique():,}
   • Categories analyzed: {top_n}
   • Frequent itemsets found: {len(frequent_itemsets):,}
   • Association rules found: {len(rules):,}
   • Strong rules (lift > 2.0): {len(rules[rules['lift'] > 2.0]):,}

📁 GENERATED FILES:
   • association_rules.csv
   • market_basket_rules.png
   • product_association_network.png (if NetworkX installed)

💼 BUSINESS APPLICATIONS:
   1. **Product Bundling**: Create bundles from top rules
   2. **Cross-Sell**: Recommend based on cart contents
   3. **Store Layout**: Place associated products nearby
   4. **Email Marketing**: "Complete your purchase with X"
   5. **Upsell**: Show high-lift items at checkout

🎯 NEXT STEPS:
   • Implement "Customers also bought" feature
   • A/B test bundle discounts
   • Track conversion lift from recommendations
""")
else:
    print(f"\n💡 Install mlxtend to unlock Market Basket Analysis:")
    print(f"   pip install mlxtend networkx")
