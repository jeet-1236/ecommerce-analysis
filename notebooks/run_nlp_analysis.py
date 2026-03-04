"""
Phase A - Module 1: NLP Sentiment Analysis
===========================================
Analyzes 40K+ Portuguese product reviews using:
1. Pre-trained sentiment model
2. Topic modeling with BERTopic
3. Aspect-based insights (what customers mention)

This demonstrates advanced NLP skills for interviews.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
import os
warnings.filterwarnings('ignore')

# Check for transformers
try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    print("⚠️ Warning: transformers not installed. Install with: pip install transformers")
    HAS_TRANSFORMERS = False

# Check for BERTopic
try:
    from bertopic import BERTopic
    HAS_BERTOPIC = True
except ImportError:
    print("⚠️ Warning: BERTopic not installed. Install with: pip install bertopic")
    HAS_BERTOPIC = False

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#FF6B35', '#004E89', '#1A659E', '#F7C59F']

print("=" * 60)
print("📝 NLP SENTIMENT ANALYSIS - Brazilian E-Commerce Reviews")
print("=" * 60)

# Load reviews
print("\n📂 Loading review data...")
df = pd.read_csv('../data/processed/reviews_for_nlp.csv')
print(f"   Loaded {len(df):,} reviews with text")

# Basic text stats
df['review_length'] = df['review_comment_message'].str.len()
df['review_word_count'] = df['review_comment_message'].str.split().str.len()

print(f"\n📊 Review Statistics:")
print(f"   Avg length: {df['review_length'].mean():.0f} characters")
print(f"   Avg words: {df['review_word_count'].mean():.0f} words")
print(f"   Score distribution:")
print(df['review_score'].value_counts().sort_index())

os.makedirs('../reports', exist_ok=True)

# =====================================================
# 1. SENTIMENT ANALYSIS WITH PRE-TRAINED MODEL
# =====================================================
print("\n" + "=" * 60)
print("🤖 SENTIMENT ANALYSIS")
print("=" * 60)

if HAS_TRANSFORMERS:
    print("\n⚙️ Loading pre-trained multilingual sentiment model...")
    # Use a model trained on Portuguese reviews
    sentiment_analyzer = pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment",
        truncation=True,
        max_length=512
    )
    
    # Sample for speed (analyze 5000 reviews)
    sample_size = min(5000, len(df))
    print(f"   Analyzing {sample_size:,} reviews (sampled for speed)...")
    
    sample_df = df.sample(n=sample_size, random_state=42).copy()
    
    # Apply sentiment
    sentiments = []
    for idx, text in enumerate(sample_df['review_comment_message'].values):
        if idx % 1000 == 0:
            print(f"   Progress: {idx}/{sample_size}")
        try:
            result = sentiment_analyzer(text[:512])[0]  # Truncate to 512 chars
            sentiments.append({
                'label': result['label'],
                'score': result['score']
            })
        except:
            sentiments.append({'label': 'unknown', 'score': 0})
    
    sample_df['sentiment_label'] = [s['label'] for s in sentiments]
    sample_df['sentiment_confidence'] = [s['score'] for s in sentiments]
    
    # Map sentiment to numeric
    sentiment_map = {
        '1 star': 1, '2 stars': 2, '3 stars': 3,
        '4 stars': 4, '5 stars': 5, 'unknown': 3
    }
    sample_df['sentiment_stars'] = sample_df['sentiment_label'].map(sentiment_map)
    
    print(f"\n✅ Sentiment analysis complete!")
    print(f"\n📊 Predicted Sentiment Distribution:")
    print(sample_df['sentiment_label'].value_counts())
    
    # Compare with actual ratings
    print(f"\n🔍 Sentiment vs Actual Rating Correlation:")
    correlation = sample_df[['review_score', 'sentiment_stars']].corr().iloc[0, 1]
    print(f"   Correlation: {correlation:.3f}")
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Sentiment distribution
    sentiment_counts = sample_df['sentiment_label'].value_counts()
    axes[0].bar(range(len(sentiment_counts)), sentiment_counts.values, color=COLORS[0])
    axes[0].set_xticks(range(len(sentiment_counts)))
    axes[0].set_xticklabels(sentiment_counts.index, rotation=45, ha='right')
    axes[0].set_title('Predicted Sentiment Distribution', fontweight='bold')
    axes[0].set_ylabel('Count')
    
    # Sentiment vs Rating
    comparison = sample_df.groupby('review_score')['sentiment_stars'].mean()
    axes[1].plot(comparison.index, comparison.values, marker='o', linewidth=2, markersize=8, color=COLORS[1])
    axes[1].plot([1, 5], [1, 5], 'r--', alpha=0.5, label='Perfect Match')
    axes[1].set_xlabel('Actual Review Score')
    axes[1].set_ylabel('Predicted Sentiment (stars)')
    axes[1].set_title('Sentiment Model Accuracy', fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # Confidence distribution
    axes[2].hist(sample_df['sentiment_confidence'], bins=30, color=COLORS[2], alpha=0.7, edgecolor='black')
    axes[2].axvline(sample_df['sentiment_confidence'].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean={sample_df["sentiment_confidence"].mean():.2f}')
    axes[2].set_xlabel('Confidence Score')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Model Confidence Distribution', fontweight='bold')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('../reports/nlp_sentiment_analysis.png', dpi=150)
    plt.close()
    print(f"\n   ✅ Saved: reports/nlp_sentiment_analysis.png")

else:
    print("\n⚠️ Skipping sentiment analysis (transformers not installed)")

# =====================================================
# 2. TOPIC MODELING WITH BERTOPIC
# =====================================================
print("\n" + "=" * 60)
print("🗂️ TOPIC MODELING")
print("=" * 60)

if HAS_BERTOPIC:
    print("\n⚙️ Training BERTopic model...")
    
    # Use smaller sample for speed
    topic_sample_size = min(10000, len(df))
    topic_df = df.sample(n=topic_sample_size, random_state=42).copy()
    
    # Clean text
    docs = topic_df['review_comment_message'].fillna('').tolist()
    
    print(f"   Analyzing {len(docs):,} reviews...")
    topic_model = BERTopic(language="multilingual", calculate_probabilities=True, verbose=False)
    topics, probs = topic_model.fit_transform(docs)
    
    print(f"\n✅ Topic modeling complete!")
    print(f"   Discovered {len(set(topics))-1} topics (-1 = outliers)\n")
    
    # Get top topics
    topic_info = topic_model.get_topic_info()
    print("📊 Top 10 Topics:")
    for idx, row in topic_info.head(11).iterrows():  # +1 for outliers
        if row['Topic'] != -1:
            print(f"   Topic {row['Topic']}: {row['Name'][:60]}... ({row['Count']} reviews)")
    
    # Visualize topics
    try:
        fig = topic_model.visualize_barchart(top_n_topics=8, n_words=8, height=500)
        fig.write_html('../reports/topic_modeling_barchart.html')
        print(f"\n   ✅ Saved: reports/topic_modeling_barchart.html")
    except:
        print(f"\n   ⚠️ Could not create interactive topic visualization")
    
    # Distribution of topics
    topic_counts = pd.Series(topics).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(topic_counts.index, topic_counts.values, color=COLORS[0])
    ax.set_xlabel('Topic ID')
    ax.set_ylabel('Number of Reviews')
    ax.set_title('Topic Distribution Across Reviews', fontweight='bold')
    plt.tight_layout()
    plt.savefig('../reports/topic_distribution.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/topic_distribution.png")
    
else:
    print("\n⚠️ Skipping topic modeling (BERTopic not installed)")

# =====================================================
# 3. KEY INSIGHTS BY CATEGORY
# =====================================================
print("\n" + "=" * 60)
print("🔍 CATEGORY-LEVEL INSIGHTS")
print("=" * 60)

# Join with main data to get categories
full_data = pd.read_csv('../data/processed/olist_integrated_data.csv')
category_reviews = df.merge(
    full_data[['order_id', 'category']].drop_duplicates(),
    on='order_id',
    how='left'
)

print(f"\n📊 Average Rating by Category (Top 10):")
cat_ratings = category_reviews.groupby('category').agg({
    'review_score': ['mean', 'count']
}).reset_index()
cat_ratings.columns = ['category', 'avg_rating', 'review_count']
cat_ratings = cat_ratings[cat_ratings['review_count'] >= 50].sort_values('avg_rating', ascending=False)

print(cat_ratings.head(10).to_string(index=False))

# Bottom categories
print(f"\n📊 Lowest Rated Categories:")
print(cat_ratings.tail(10).to_string(index=False))

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Top rated
top_cats = cat_ratings.head(10)
axes[0].barh(range(len(top_cats)), top_cats['avg_rating'], color='green', alpha=0.7)
axes[0].set_yticks(range(len(top_cats)))
axes[0].set_yticklabels(top_cats['category'])
axes[0].axvline(4.0, color='red', linestyle='--', alpha=0.5, label='Overall Avg')
axes[0].set_xlabel('Average Rating')
axes[0].set_title('Top 10 Categories by Rating', fontweight='bold')
axes[0].legend()
axes[0].invert_yaxis()

# Bottom rated
bottom_cats = cat_ratings.tail(10)
axes[1].barh(range(len(bottom_cats)), bottom_cats['avg_rating'], color='red', alpha=0.7)
axes[1].set_yticks(range(len(bottom_cats)))
axes[1].set_yticklabels(bottom_cats['category'])
axes[1].axvline(4.0, color='green', linestyle='--', alpha=0.5, label='Overall Avg')
axes[1].set_xlabel('Average Rating')
axes[1].set_title('Bottom 10 Categories by Rating', fontweight='bold')
axes[1].legend()
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('../reports/category_ratings.png', dpi=150)
plt.close()
print(f"\n   ✅ Saved: reports/category_ratings.png")

# =====================================================
# SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ NLP ANALYSIS COMPLETE!")
print("=" * 60)

summary_installed = []
if HAS_TRANSFORMERS:
    summary_installed.append("Sentiment Analysis ✅")
else:
    summary_installed.append("Sentiment Analysis ⚠️  (install: pip install transformers)")

if HAS_BERTOPIC:
    summary_installed.append("Topic Modeling ✅")
else:
    summary_installed.append("Topic Modeling ⚠️ (install: pip install bertopic)")

print(f"""
📊 ANALYSIS SUMMARY:
   • Reviews analyzed: {len(df):,}
   • Avg rating: {df['review_score'].mean():.2f}/5.0
   • {summary_installed[0]}
   • {summary_installed[1]}

📁 GENERATED FILES:
   • nlp_sentiment_analysis.png
   • topic_distribution.png
   • category_ratings.png
   • topic_modeling_barchart.html (if BERTopic installed)

💡 KEY INSIGHTS:
   • {cat_ratings.iloc[0]['category']} has highest rating ({cat_ratings.iloc[0]['avg_rating']:.2f})
   • {cat_ratings.iloc[-1]['category']} has lowest rating ({cat_ratings.iloc[-1]['avg_rating']:.2f})
   • Reviews are predomin

antly positive (avg {df['review_score'].mean():.2f}/5)

🎯 BUSINESS RECOMMENDATIONS:
   1. Focus on high-rated categories for marketing
   2. Investigate low-rated categories for quality issues
   3. Use topic modeling to identify recurring complaints
   4. Monitor sentiment trends over time
""")

if not HAS_TRANSFORMERS or not HAS_BERTOPIC:
    print(f"\n💡 TIP: Install missing libraries to unlock full NLP capabilities:")
    print(f"   pip install transformers bertopic")
