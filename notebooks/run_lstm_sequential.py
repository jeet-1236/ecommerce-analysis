"""
Phase C - Module 2: LSTM Sequential Modeling
=============================================
Predict next product purchase based on customer's order history sequence.

Architecture:
- LSTM layers to capture temporal dependencies
- Product embeddings for categorical encoding
- Sequence padding for variable-length histories

Business Value: "Buy it again" recommendations, replenishment timing
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
import os
warnings.filterwarnings('ignore')

# Check for TensorFlow
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    HAS_TENSORFLOW = True
    print(f"✅ TensorFlow {tf.__version__} detected")
except ImportError:
    HAS_TENSORFLOW = False
    print("⚠️ TensorFlow not installed. Install with: pip install tensorflow")

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#FF6B35', '#004E89', '#1A659E', '#F7C59F']

print("=" * 60)
print("🔮 LSTM SEQUENTIAL MODELING - Next Purchase Prediction")
print("=" * 60)

# Load data
print("\n📂 Loading Olist data...")
df = pd.read_csv('../data/processed/olist_integrated_data.csv')
df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
print(f"   Loaded {len(df):,} order items")

os.makedirs('../reports', exist_ok=True)
os.makedirs('../models', exist_ok=True)

# =====================================================
# PREPARE SEQUENTIAL DATA
# =====================================================
print("\n" + "=" * 60)
print("📊 PREPARING SEQUENTIAL DATA")
print("=" * 60)

# Sort by customer and time
df_sorted = df.sort_values(['customer_id', 'order_purchase_timestamp']).copy()

# Create sequences of category purchases per customer
print(f"\n⚙️  Creating customer purchase sequences...")

customer_sequences = []
customer_ids = []

for customer_id, group in df_sorted.groupby('customer_id'):
    # Get unique orders for this customer (chronologically)
    orders = group.sort_values('order_purchase_timestamp')['order_id'].unique()
    
    if len(orders) >= 2:  # Need at least 2 orders for sequence
        # Get category sequence
        category_sequence = []
        for order_id in orders:
            # Get categories in this order
            categories = group[group['order_id'] == order_id]['category'].values
            category_sequence.extend(categories)
        
        customer_sequences.append(category_sequence)
        customer_ids.append(customer_id)

print(f"   Customers with 2+ orders: {len(customer_sequences):,}")
print(f"   Avg sequence length: {np.mean([len(s) for s in customer_sequences]):.1f} items")

# Filter to customers with meaningful sequences
customer_sequences = [s for s in customer_sequences if len(s) >= 3]
print(f"   Filtered to {len(customer_sequences):,} sequences (min 3 items)")

# =====================================================
# ENCODE CATEGORIES
# =====================================================
if HAS_TENSORFLOW and len(customer_sequences) > 100:
    print(f"\n" + "=" * 60)
    print("⚙️ ENCODING & SEQUENCE PREPARATION")
    print(f"=" * 60)
    
    # Flatten all categories
    all_categories = [cat for seq in customer_sequences for cat in seq]
    
    # Encode categories
    category_encoder = LabelEncoder()
    category_encoder.fit(all_categories)
    
    num_categories = len(category_encoder.classes_)
    print(f"   Unique categories: {num_categories}")
    
    # Encode sequences
    encoded_sequences = [
        category_encoder.transform(seq).tolist()
        for seq in customer_sequences
    ]
    
    # Create training data: (sequence[:-1], sequence[-1])
    # Input = sequence up to item N-1, Target = item N
    X_sequences = []
    y_targets = []
    
    for seq in encoded_sequences:
        if len(seq) >= 3:
            for i in range(2, len(seq)):  # Start from position 2
                X_sequences.append(seq[:i])
                y_targets.append(seq[i])
    
    print(f"   Training samples created: {len(X_sequences):,}")
    
    # Pad sequences to same length
    max_seq_len = 10  # Limit to last 10 purchases
    X_padded = pad_sequences(X_sequences, maxlen=max_seq_len, padding='pre', value=0)
    y_array = np.array(y_targets)
    
    print(f"   Sequence shape: {X_padded.shape}")
    print(f"   Max sequence length: {max_seq_len}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_padded, y_array,
        test_size=0.2,
        random_state=42
    )
    
    print(f"   Train samples: {len(X_train):,}")
    print(f"   Test samples: {len(X_test):,}")
    
    # =====================================================
    # BUILD LSTM MODEL
    # =====================================================
    print(f"\n" + "=" * 60)
    print("🧠 BUILDING LSTM MODEL")
    print(f"=" * 60)
    
    EMBEDDING_DIM = 32
    LSTM_UNITS = 64
    
    print(f"\n🏗️  Model Architecture:")
    print(f"   Embedding dim: {EMBEDDING_DIM}")
    print(f"   LSTM units: {LSTM_UNITS}")
    
    model = keras.Sequential([
        # Embedding layer for categories
        layers.Embedding(
            input_dim=num_categories + 1,  # +1 for padding
            output_dim=EMBEDDING_DIM,
            input_length=max_seq_len,
            mask_zero=True  # Ignore padding
        ),
        
        # LSTM layers
        layers.LSTM(LSTM_UNITS, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(LSTM_UNITS // 2),
        layers.Dropout(0.2),
        
        # Dense layers
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_categories, activation='softmax')  # Predict next category
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"\n📝 Model Summary:")
    model.summary()
    
    # =====================================================
    # TRAIN MODEL
    # =====================================================
    print(f"\n" + "=" * 60)
    print("🏋️  TRAINING LSTM MODEL")
    print(f"=" * 60)
    
    print(f"\n⏱️  Training for 10 epochs...")
    
    history = model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=10,
        verbose=1,
        validation_data=(X_test, y_test)
    )
    
    print(f"\n✅ Training complete!")
    
    # =====================================================
    # EVALUATE MODEL
    # =====================================================
    print(f"\n" + "=" * 60)
    print("📊 MODEL EVALUATION")
    print(f"=" * 60)
    
    # Predict on test set
    predictions = model.predict(X_test, verbose=0)
    predicted_categories = np.argmax(predictions, axis=1)
    
    # Accuracy
    accuracy = (predicted_categories == y_test).mean()
    print(f"\n📈 Test Accuracy: {accuracy*100:.2f}%")
    
    # Top-3 accuracy
    top3_pred = np.argsort(predictions, axis=1)[:, -3:]
    top3_accuracy = np.mean([y in pred for y, pred in zip(y_test, top3_pred)])
    print(f"   Top-3 Accuracy: {top3_accuracy*100:.2f}%")
    
    # Top-5 accuracy
    top5_pred = np.argsort(predictions, axis=1)[:, -5:]
    top5_accuracy = np.mean([y in pred for y, pred in zip(y_test, top5_pred)])
    print(f"   Top-5 Accuracy: {top5_accuracy*100:.2f}%")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    # Training history
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('LSTM Training History', fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy comparison
    accuracies = [accuracy, top3_accuracy, top5_accuracy]
    labels = ['Top-1', 'Top-3', 'Top-5']
    axes[1].bar(labels, accuracies, color=COLORS[:3], alpha=0.7, edgecolor='black')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Prediction Accuracy Metrics', fontweight='bold')
    axes[1].set_ylim([0, 1])
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add values on bars
    for i, (label, acc) in enumerate(zip(labels, accuracies)):
        axes[1].text(i, acc + 0.02, f'{acc*100:.1f}%', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('../reports/lstm_sequential_evaluation.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/lstm_sequential_evaluation.png")
    
    # =====================================================
    # EXAMPLE PREDICTIONS
    # =====================================================
    print(f"\n" + "=" * 60)
    print("🎯 EXAMPLE PREDICTIONS")
    print(f"=" * 60)
    
    # Pick a random test sequence
    sample_idx = np.random.choice(len(X_test))
    sample_sequence = X_test[sample_idx]
    actual_next = y_test[sample_idx]
    
    # Predict
    pred_probs = model.predict(sample_sequence.reshape(1, -1), verbose=0)[0]
    top_5_indices = np.argsort(pred_probs)[-5:][::-1]
    top_5_categories = category_encoder.inverse_transform(top_5_indices)
    top_5_probs = pred_probs[top_5_indices]
    
    # Display
    print(f"\n📜 Customer Purchase History:")
    non_zero = sample_sequence[sample_sequence != 0]
    history_cats = category_encoder.inverse_transform(non_zero)
    for i, cat in enumerate(history_cats, 1):
        print(f"   {i}. {cat}")
    
    print(f"\n🎯 Top 5 Next-Purchase Predictions:")
    actual_category = category_encoder.inverse_transform([actual_next])[0]
    print(f"   Actual next purchase: {actual_category}\n")
    
    for i, (cat, prob) in enumerate(zip(top_5_categories, top_5_probs), 1):
        marker = "✓" if cat == actual_category else " "
        print(f"   {marker} {i}. {cat} ({prob*100:.1f}%)")
    
    # Save model
    model.save('../models/lstm_next_purchase_model.h5')
    print(f"\n💾 Model saved: models/lstm_next_purchase_model.h5")
    
    # Save encoder
    import pickle
    with open('../models/category_encoder.pkl', 'wb') as f:
        pickle.dump(category_encoder, f)
    print(f"💾 Encoder saved: models/category_encoder.pkl")
    
elif not HAS_TENSORFLOW:
    print(f"\n⚠️ LSTM modeling skipped (TensorFlow not installed)")
    print(f"   Install with: pip install tensorflow")
else:
    print(f"\n⚠️ Not enough sequential data (need more repeat customers)")

# =====================================================
# SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ LSTM SEQUENTIAL MODELING COMPLETE!")
print("=" * 60)

if HAS_TENSORFLOW and len(customer_sequences) > 100:
    print(f"""
📊 MODEL SUMMARY:
   • Architecture: Embedding + 2-layer LSTM
   • Categories: {num_categories}
   • Training samples: {len(X_train):,}
   • Test accuracy: {accuracy*100:.2f}%
   • Top-5 accuracy: {top5_accuracy*100:.2f}%

📁 GENERATED FILES:
   • models/lstm_next_purchase_model.h5 - Trained LSTM
   • models/category_encoder.pkl - Category encoder
   • reports/lstm_sequential_evaluation.png

💼 BUSINESS APPLICATIONS:
   1. **Product Recommendations**: "Based on your history, you might like..."
   2. **Replenishment Reminders**: Predict when customer needs refill
   3. **Email Campaigns**: Personalized "buy it again" emails
   4. **Inventory Planning**: Forecast category demand by customer segment
   5. **Cross-Sell**: Recommend next logical product in sequence

🎯 KEY INSIGHTS:
   • {len(customer_sequences):,} customers with repeat purchases
   • Top-5 prediction accuracy: {top5_accuracy*100:.1f}% (practical for recommendations)
   • Sequences capture temporal purchasing patterns
   • LSTM learns category affinities from customer journeys

📈 NEXT STEPS:
   • Build recommendation API endpoint
   • A/B test LSTM vs collaborative filtering
   • Add time-since-last-purchase as feature
   • Experiment with attention mechanisms
""")
else:
    methods = []
    if not HAS_TENSORFLOW:
        methods.append("TensorFlow")
    if len(customer_sequences) <= 100:
        methods.append("More repeat customer data")
    
    print(f"\n💡 LSTM modeling requires: {', '.join(methods)}")
