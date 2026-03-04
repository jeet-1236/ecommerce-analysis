"""
Phase C - Module 1: Anomaly Detection
======================================
Fraud detection and outlier identification using ensemble methods.

Techniques:
1. Isolation Forest (tree-based anomaly detection)
2. AutoEncoder (deep learning reconstruction error)
3. Local Outlier Factor (density-based)

Business Value: Prevent fraud, detect data quality issues, identify suspicious orders
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
import os
warnings.filterwarnings('ignore')

# Check for TensorFlow (for AutoEncoder)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    print("⚠️ TensorFlow not installed (optional for AutoEncoder)")

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#FF6B35', '#004E89', '#1A659E', '#F7C59F']

print("=" * 60)
print("🚨 ANOMALY DETECTION - Fraud & Outlier Detection")
print("=" * 60)

# Load data
print("\n📂 Loading Olist data...")
df = pd.read_csv('../data/processed/olist_integrated_data.csv')
print(f"   Loaded {len(df):,} order items")

os.makedirs('../reports', exist_ok=True)

# =====================================================
# FEATURE ENGINEERING FOR ANOMALY DETECTION
# =====================================================
print("\n" + "=" * 60)
print("⚙️ FEATURE ENGINEERING")
print("=" * 60)

# Aggregate to order level
print(f"\n📊 Aggregating to order level...")
order_features = df.groupby('order_id').agg({
    'total_payment': 'sum',
    'price': ['sum', 'mean', 'std'],
    'freight_value': 'mean',
    'product_id': 'count',  # num items
    'order_hour': 'first',
    'order_dayofweek': 'first',
    'delivery_days': 'mean',
    'delivery_late': 'mean',
    'review_score': 'mean',
    'is_credit_card': 'mean',
    'payment_installments': 'mean'
}).reset_index()

order_features.columns = [
    'order_id', 'total_payment', 'total_price', 'avg_price', 'price_std',
    'avg_freight', 'num_items', 'hour', 'dayofweek', 'delivery_days',
    'late_rate', 'review_score', 'credit_card_rate', 'installments'
]

# Fill NaNs
order_features = order_features.fillna(order_features.median())

print(f"   Orders: {len(order_features):,}")
print(f"   Features: {len(order_features.columns) - 1}")

# Create suspicious patterns
order_features['high_value_late_night'] = (
    (order_features['total_payment'] > order_features['total_payment'].quantile(0.95)) &
    ((order_features['hour'] < 6) | (order_features['hour'] > 22))
).astype(int)

order_features['many_items_low_value'] = (
    (order_features['num_items'] > 10) &
    (order_features['avg_price'] < order_features['avg_price'].quantile(0.25))
).astype(int)

print(f"\n🔍 Suspicious Pattern Flags:")
print(f"   High-value late-night orders: {order_features['high_value_late_night'].sum()}")
print(f"   Many items, low value: {order_features['many_items_low_value'].sum()}")

# Select features for anomaly detection
feature_cols = [
    'total_payment', 'num_items', 'avg_price', 'price_std',
    'avg_freight', 'hour', 'dayofweek', 'delivery_days',
    'late_rate', 'credit_card_rate', 'installments'
]

X = order_features[feature_cols].copy()

# Scale features
print(f"\n⚖️  Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =====================================================
# ISOLATION FOREST
# =====================================================
print("\n" + "=" * 60)
print("🌲 ISOLATION FOREST ANOMALY DETECTION")
print("=" * 60)

print(f"\n⚙️  Training Isolation Forest...")
print(f"   Contamination: 1% (expected anomaly rate)")

iso_forest = IsolationForest(
    contamination=0.01,  # Expect 1% anomalies
    random_state=42,
    n_estimators=100,
    max_samples=256
)

iso_forest.fit(X_scaled)

# Predictions
order_features['iso_prediction'] = iso_forest.predict(X_scaled)
order_features['iso_score'] = iso_forest.score_samples(X_scaled)

# Anomalies = -1, Normal = 1
order_features['iso_anomaly'] = (order_features['iso_prediction'] == -1).astype(int)

print(f"\n✅ Isolation Forest complete!")
print(f"   Anomalies detected: {order_features['iso_anomaly'].sum()} ({order_features['iso_anomaly'].mean()*100:.2f}%)")

# =====================================================
# AUTOENCODER (if TensorFlow available)
# =====================================================
if HAS_TENSORFLOW:
    print(f"\n" + "=" * 60)
    print("🧠 AUTOENCODER ANOMALY DETECTION")
    print(f"=" * 60)
    
    print(f"\n⚙️  Building AutoEncoder...")
    
    input_dim = X_scaled.shape[1]
    encoding_dim = 6  # Bottleneck
    
    # Encoder
    encoder_input = layers.Input(shape=(input_dim,))
    encoded = layers.Dense(16, activation='relu')(encoder_input)
    encoded = layers.Dense(encoding_dim, activation='relu')(encoded)
    
    # Decoder
    decoded = layers.Dense(16, activation='relu')(encoded)
    decoded = layers.Dense(input_dim, activation='linear')(decoded)
    
    # AutoEncoder model
    autoencoder = keras.Model(encoder_input, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    
    print(f"   Architecture: {input_dim} → 16 → {encoding_dim} → 16 → {input_dim}")
    
    # Train
    print(f"\n🏋️  Training AutoEncoder (10 epochs)...")
    history = autoencoder.fit(
        X_scaled, X_scaled,
        epochs=10,
        batch_size=32,
        shuffle=True,
        validation_split=0.1,
        verbose=0
    )
    
    print(f"   ✅ Training complete!")
    
    # Reconstruction error
    reconstructions = autoencoder.predict(X_scaled, verbose=0)
    reconstruction_errors = np.mean(np.square(X_scaled - reconstructions), axis=1)
    
    order_features['ae_error'] = reconstruction_errors
    
    # Threshold: 95th percentile
    threshold = np.percentile(reconstruction_errors, 95)
    order_features['ae_anomaly'] = (reconstruction_errors > threshold).astype(int)
    
    print(f"   Anomalies detected: {order_features['ae_anomaly'].sum()} ({order_features['ae_anomaly'].mean()*100:.2f}%)")
    print(f"   Threshold (95th percentile): {threshold:.4f}")

# =====================================================
# ENSEMBLE ANOMALY SCORE
# =====================================================
print(f"\n" + "=" * 60)
print("🎯 ENSEMBLE ANOMALY SCORING")
print(f"=" * 60)

# Combine methods
if HAS_TENSORFLOW:
    order_features['anomaly_score'] = (
        order_features['iso_anomaly'] + order_features['ae_anomaly']
    ) / 2
    order_features['is_anomaly'] = (order_features['anomaly_score'] >= 0.5).astype(int)
else:
    order_features['anomaly_score'] = order_features['iso_anomaly']
    order_features['is_anomaly'] = order_features['iso_anomaly']

print(f"\n📊 Final Anomaly Detection Results:")
print(f"   Total anomalies: {order_features['is_anomaly'].sum()} ({order_features['is_anomaly'].mean()*100:.2f}%)")

# Top anomalies
print(f"\n🚨 Top 10 Most Anomalous Orders:")
top_anomalies = order_features.nlargest(10, 'anomaly_score')[
    ['order_id', 'total_payment', 'num_items', 'avg_price', 'hour', 
     'late_rate', 'anomaly_score', 'is_anomaly']
]
print(top_anomalies.to_string(index=False))

# Save results
order_features.to_csv('../data/processed/anomaly_detection_results.csv', index=False)
print(f"\n💾 Saved: data/processed/anomaly_detection_results.csv")

# =====================================================
# VISUALIZATIONS
# =====================================================
print(f"\n📊 Creating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Anomaly score distribution
axes[0, 0].hist(order_features['anomaly_score'], bins=50, color=COLORS[0], alpha=0.7, edgecolor='black')
axes[0, 0].axvline(0.5, color='red', linestyle='--', linewidth=2, label='Anomaly Threshold')
axes[0, 0].set_xlabel('Anomaly Score')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Anomaly Score Distribution', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# 2. Total payment vs num items (colored by anomaly)
scatter = axes[0, 1].scatter(
    order_features['num_items'],
    order_features['total_payment'],
    c=order_features['is_anomaly'],
    cmap='RdYlGn_r',
    alpha=0.6,
    s=30
)
axes[0, 1].set_xlabel('Number of Items')
axes[0, 1].set_ylabel('Total Payment (R$)')
axes[0, 1].set_title('Order Value vs Items (Red = Anomaly)', fontweight='bold')
axes[0, 1].grid(alpha=0.3)
plt.colorbar(scatter, ax=axes[0, 1], label='Anomaly')

# 3. Hour distribution: Normal vs Anomaly
normal_hours = order_features[order_features['is_anomaly'] == 0]['hour']
anomaly_hours = order_features[order_features['is_anomaly'] == 1]['hour']

axes[1, 0].hist(normal_hours, bins=24, alpha=0.7, label='Normal', color='green', edgecolor='black')
axes[1, 0].hist(anomaly_hours, bins=24, alpha=0.7, label='Anomaly', color='red', edgecolor='black')
axes[1, 0].set_xlabel('Hour of Day')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title('Order Time Distribution', fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# 4. PCA visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

axes[1, 1].scatter(
    X_pca[order_features['is_anomaly'] == 0, 0],
    X_pca[order_features['is_anomaly'] == 0, 1],
    c='green', alpha=0.5, s=20, label='Normal'
)
axes[1, 1].scatter(
    X_pca[order_features['is_anomaly'] == 1, 0],
    X_pca[order_features['is_anomaly'] == 1, 1],
    c='red', alpha=0.8, s=50, label='Anomaly', edgecolor='black'
)
axes[1, 1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
axes[1, 1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
axes[1, 1].set_title('PCA Visualization of Anomalies', fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../reports/anomaly_detection.png', dpi=150)
plt.close()
print(f"   ✅ Saved: reports/anomaly_detection.png")

# =====================================================
# SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ ANOMALY DETECTION COMPLETE!")
print("=" * 60)

methods_used = ["Isolation Forest"]
if HAS_TENSORFLOW:
    methods_used.append("AutoEncoder")

print(f"""
📊 DETECTION SUMMARY:
   • Methods: {', '.join(methods_used)}
   • Orders analyzed: {len(order_features):,}
   • Anomalies detected: {order_features['is_anomaly'].sum()} ({order_features['is_anomaly'].mean()*100:.2f}%)
   • Features used: {len(feature_cols)}

📁 GENERATED FILES:
   • anomaly_detection_results.csv - All orders with anomaly scores
   • anomaly_detection.png - Visualization

💼 BUSINESS APPLICATIONS:
   1. **Fraud Prevention**: Block suspicious orders in real-time
   2. **Data Quality**: Detect data entry errors
   3. **Risk Management**: Flag unusual patterns for review
   4. **Customer Protection**: Identify account takeovers
   5. **Operations**: Detect system errors/bugs

🎯 NEXT STEPS:
   • Build real-time scoring API
   • Set up alerting for high-anomaly orders
   • Manual review process for flagged orders
   • Track false positive rate
   • Retrain monthly as patterns evolve
""")

if not HAS_TENSORFLOW:
    print(f"\n💡 Install TensorFlow for AutoEncoder-based detection:")
    print(f"   pip install tensorflow")
