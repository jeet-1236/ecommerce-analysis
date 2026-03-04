"""
Phase B - Module 1: Recommendation System
==========================================
Neural Collaborative Filtering (NCF) for personalized product recommendations.

Architecture:
- GMF (Generalized Matrix Factorization) branch
- MLP (Multi-Layer Perceptron) branch  
- NeuMF fusion layer for final predictions

Business Value: "Customers who liked X will also like Y"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
import os
warnings.filterwarnings('ignore')

# Check for TensorFlow
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    HAS_TENSORFLOW = True
    print(f"✅ TensorFlow {tf.__version__} detected")
except ImportError:
    HAS_TENSORFLOW = False
    print("⚠️ TensorFlow not installed. Install with: pip install tensorflow")

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#FF6B35', '#004E89', '#1A659E', '#F7C59F']

print("=" * 60)
print("🎯 NEURAL COLLABORATIVE FILTERING - Product Recommendations")
print("=" * 60)

# Load data
print("\n📂 Loading Olist data...")
df = pd.read_csv('../data/processed/olist_integrated_data.csv')
print(f"   Loaded {len(df):,} order items")

os.makedirs('../reports', exist_ok=True)
os.makedirs('../models', exist_ok=True)

# =====================================================
# DATA PREPARATION
# =====================================================
print("\n" + "=" * 60)
print("📊 PREPARING RECOMMENDATION DATA")
print("=" * 60)

# Create implicit feedback (purchase = 1)
# Use customer-product pairs
interaction_data = df[['customer_id', 'product_id', 'price', 'review_score']].copy()

# Fill missing review scores with neutral (3)
interaction_data['review_score'] = interaction_data['review_score'].fillna(3)

# Create interaction matrix (customer-product)
print(f"\n📈 Dataset Statistics:")
print(f"   Unique customers: {interaction_data['customer_id'].nunique():,}")
print(f"   Unique products: {interaction_data['product_id'].nunique():,}")
print(f"   Total interactions: {len(interaction_data):,}")
print(f"   Sparsity: {(1 - len(interaction_data) / (interaction_data['customer_id'].nunique() * interaction_data['product_id'].nunique()))*100:.2f}%")

# Encode users and items
print(f"\n⚙️  Encoding users and items...")
user_encoder = LabelEncoder()
item_encoder = LabelEncoder()

interaction_data['user_id'] = user_encoder.fit_transform(interaction_data['customer_id'])
interaction_data['item_id'] = item_encoder.fit_transform(interaction_data['product_id'])

num_users = interaction_data['user_id'].nunique()
num_items = interaction_data['item_id'].nunique()

print(f"   Encoded users: {num_users:,}")
print(f"   Encoded items: {num_items:,}")

# Use review score as rating (1-5)
interaction_data['rating'] = interaction_data['review_score']

# Train-test split
print(f"\n✂️  Train-test split (80-20)...")
train_data, test_data = train_test_split(
    interaction_data, 
    test_size=0.2, 
    random_state=42
)

print(f"   Train: {len(train_data):,} interactions")
print(f"   Test: {len(test_data):,} interactions")

# =====================================================
# BUILD NCF MODEL
# =====================================================
if HAS_TENSORFLOW:
    print("\n" + "=" * 60)
    print("🧠 BUILDING NEURAL COLLABORATIVE FILTERING MODEL")
    print("=" * 60)
    
    # Model hyperparameters
    EMBEDDING_DIM = 64
    MLP_DIMS = [128, 64, 32]
    
    print(f"\n🏗️  Model Architecture:")
    print(f"   Embedding dimension: {EMBEDDING_DIM}")
    print(f"   MLP layers: {MLP_DIMS}")
    
    # Input layers
    user_input = layers.Input(shape=(1,), name='user_input')
    item_input = layers.Input(shape=(1,), name='item_input')
    
    # GMF Branch (Generalized Matrix Factorization)
    gmf_user_embedding = layers.Embedding(
        num_users, EMBEDDING_DIM, 
        name='gmf_user_embedding'
    )(user_input)
    gmf_item_embedding = layers.Embedding(
        num_items, EMBEDDING_DIM,
        name='gmf_item_embedding'
    )(item_input)
    
    gmf_user_vec = layers.Flatten()(gmf_user_embedding)
    gmf_item_vec = layers.Flatten()(gmf_item_embedding)
    
    # Element-wise product
    gmf_output = layers.Multiply()([gmf_user_vec, gmf_item_vec])
    
    # MLP Branch
    mlp_user_embedding = layers.Embedding(
        num_users, EMBEDDING_DIM,
        name='mlp_user_embedding'
    )(user_input)
    mlp_item_embedding = layers.Embedding(
        num_items, EMBEDDING_DIM,
        name='mlp_item_embedding'
    )(item_input)
    
    mlp_user_vec = layers.Flatten()(mlp_user_embedding)
    mlp_item_vec = layers.Flatten()(mlp_item_embedding)
    
    # Concatenate user and item vectors
    mlp_concat = layers.Concatenate()([mlp_user_vec, mlp_item_vec])
    
    # MLP layers
    mlp_hidden = mlp_concat
    for dim in MLP_DIMS:
        mlp_hidden = layers.Dense(dim, activation='relu')(mlp_hidden)
        mlp_hidden = layers.Dropout(0.2)(mlp_hidden)
    
    # NeuMF Layer - fuse GMF and MLP
    neumf_concat = layers.Concatenate()([gmf_output, mlp_hidden])
    
    # Output layer (predict rating 1-5)
    output = layers.Dense(1, activation='linear', name='output')(neumf_concat)
    
    # Build model
    model = Model(inputs=[user_input, item_input], outputs=output)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    print(f"\n📝 Model Summary:")
    model.summary()
    
    # =====================================================
    # TRAIN MODEL
    # =====================================================
    print(f"\n" + "=" * 60)
    print("🏋️  TRAINING NCF MODEL")
    print("=" * 60)
    
    print(f"\n⏱️  Training for 5 epochs (reduce for speed)...")
    
    history = model.fit(
        [train_data['user_id'].values, train_data['item_id'].values],
        train_data['rating'].values,
        batch_size=256,
        epochs=5,
        verbose=1,
        validation_split=0.1
    )
    
    print(f"\n✅ Training complete!")
    
    # =====================================================
    # EVALUATE MODEL
    # =====================================================
    print(f"\n" + "=" * 60)
    print("📊 MODEL EVALUATION")
    print("=" * 60)
    
    # Predictions on test set
    predictions = model.predict(
        [test_data['user_id'].values, test_data['item_id'].values],
        verbose=0
    ).flatten()
    
    # Clip predictions to 1-5 range
    predictions = np.clip(predictions, 1, 5)
    
    # Metrics
    mse = mean_squared_error(test_data['rating'], predictions)
    mae = mean_absolute_error(test_data['rating'], predictions)
    rmse = np.sqrt(mse)
    
    print(f"\n📈 Test Set Performance:")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAE: {mae:.4f}")
    print(f"   MSE: {mse:.4f}")
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Training history
    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].set_title('Training History', fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Actual vs Predicted
    sample_idx = np.random.choice(len(predictions), size=1000, replace=False)
    axes[1].scatter(
        test_data['rating'].values[sample_idx],
        predictions[sample_idx],
        alpha=0.5,
        s=20
    )
    axes[1].plot([1, 5], [1, 5], 'r--', linewidth=2, label='Perfect Prediction')
    axes[1].set_xlabel('Actual Rating')
    axes[1].set_ylabel('Predicted Rating')
    axes[1].set_title('Actual vs Predicted Ratings', fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # Prediction error distribution
    errors = test_data['rating'].values - predictions
    axes[2].hist(errors, bins=50, color=COLORS[2], alpha=0.7, edgecolor='black')
    axes[2].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    axes[2].set_xlabel('Prediction Error')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Error Distribution', fontweight='bold')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('../reports/recommendation_ncf_evaluation.png', dpi=150)
    plt.close()
    print(f"\n   ✅ Saved: reports/recommendation_ncf_evaluation.png")
    
    # =====================================================
    # GENERATE RECOMMENDATIONS
    # =====================================================
    print(f"\n" + "=" * 60)
    print("🎁 GENERATING RECOMMENDATIONS")
    print("=" * 60)
    
    # Pick a random user
    sample_user_id = np.random.choice(train_data['user_id'].unique())
    sample_customer_id = user_encoder.inverse_transform([sample_user_id])[0]
    
    print(f"\n👤 Sample User: {sample_customer_id}")
    
    # Get products this user has NOT purchased
    user_items = train_data[train_data['user_id'] == sample_user_id]['item_id'].values
    all_items = np.arange(num_items)
    unseen_items = np.setdiff1d(all_items, user_items)
    
    print(f"   Products purchased: {len(user_items)}")
    print(f"   Products not purchased: {len(unseen_items)}")
    
    # Predict ratings for unseen items
    user_array = np.full(len(unseen_items), sample_user_id)
    predicted_ratings = model.predict([user_array, unseen_items], verbose=0).flatten()
    
    # Top 10 recommendations
    top_indices = np.argsort(predicted_ratings)[-10:][::-1]
    top_items = unseen_items[top_indices]
    top_scores = predicted_ratings[top_indices]
    
    # Decode back to product IDs
    recommended_products = item_encoder.inverse_transform(top_items)
    
    print(f"\n🏆 Top 10 Recommendations:")
    for i, (prod_id, score) in enumerate(zip(recommended_products, top_scores), 1):
        # Get product category
        prod_cat = df[df['product_id'] == prod_id]['category'].values
        cat_name = prod_cat[0] if len(prod_cat) > 0 else 'Unknown'
        print(f"   {i}. Product: {prod_id[:20]}... | Category: {cat_name} | Score: {score:.2f}")
    
    # Save model
    model.save('../models/ncf_recommendation_model.h5')
    print(f"\n💾 Model saved: models/ncf_recommendation_model.h5")
    
    # Save encoders
    import pickle
    with open('../models/user_encoder.pkl', 'wb') as f:
        pickle.dump(user_encoder, f)
    with open('../models/item_encoder.pkl', 'wb') as f:
        pickle.dump(item_encoder, f)
    
    print(f"💾 Encoders saved: models/user_encoder.pkl, models/item_encoder.pkl")
    
else:
    print(f"\n⚠️ NCF model skipped (TensorFlow not installed)")
    print(f"   Install with: pip install tensorflow")

# =====================================================
# SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ RECOMMENDATION SYSTEM COMPLETE!")
print("=" * 60)

if HAS_TENSORFLOW:
    print(f"""
📊 MODEL SUMMARY:
   • Architecture: Neural Collaborative Filtering (NCF)
   • Users: {num_users:,}
   • Items: {num_items:,}
   • Test RMSE: {rmse:.4f}
   • Test MAE: {mae:.4f}

📁 GENERATED FILES:
   • models/ncf_recommendation_model.h5 - Trained model
   • models/user_encoder.pkl - User ID encoder
   • models/item_encoder.pkl - Item ID encoder
   • reports/recommendation_ncf_evaluation.png

💼 BUSINESS APPLICATIONS:
   1. **Homepage**: "Recommended for You" based on purchase history
   2. **Product Pages**: "Customers also liked..."
   3. **Email**: Personalized product recommendations
   4. **Upsell**: Cart recommendations at checkout
   5. **Cold Start**: Use category popularity for new users

🎯 NEXT STEPS:
   • Build API endpoint for real-time recommendations
   • A/B test recommendation engine vs baseline
   • Track click-through rate and conversion
   • Retrain monthly as new data arrives
""")
else:
    print(f"\n💡 Install TensorFlow to build recommendation system:")
    print(f"   pip install tensorflow")
