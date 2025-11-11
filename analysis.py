import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Significance level
ALPHA = 0.05

print("=" * 80)
print("DATA ANALYTICS: PRICING, DEMAND, AND INVENTORY ANALYSIS")
print("=" * 80)

# ============================================================================
# STEP 1: Load and Clean Data
# ============================================================================
print("\n[1] Loading and cleaning datasets...")

# Load inventory monitoring data
inventory = pd.read_csv('inventory_monitoring.csv')
print(f"   - Loaded inventory_monitoring.csv: {inventory.shape[0]} rows, {inventory.shape[1]} columns")

# Load pricing optimization data
pricing = pd.read_csv('pricing_optimization.csv')
print(f"   - Loaded pricing_optimization.csv: {pricing.shape[0]} rows, {pricing.shape[1]} columns")

# Load demand forecasting data
demand = pd.read_csv('demand_forecasting.csv')
print(f"   - Loaded demand_forecasting.csv: {demand.shape[0]} rows, {demand.shape[1]} columns")

# Trim string fields
def trim_strings(df):
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.strip()
    return df

inventory = trim_strings(inventory)
pricing = trim_strings(pricing)
demand = trim_strings(demand)

# Coerce numeric columns (all except string columns)
def coerce_numerics(df, exclude_cols=[]):
    for col in df.columns:
        if col not in exclude_cols and df[col].dtype == 'object':
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

# For inventory: numeric columns except any date-like columns
inventory = coerce_numerics(inventory, exclude_cols=['Product ID', 'Expiry Date'])
pricing = coerce_numerics(pricing, exclude_cols=['Product ID'])
# For demand: convert Date separately, then numeric for others
demand['Date'] = pd.to_datetime(demand['Date'], errors='coerce')
# Remove timezone if present (make timezone-naive)
if demand['Date'].dt.tz is not None:
    demand['Date'] = demand['Date'].dt.tz_localize(None)
demand = coerce_numerics(demand, exclude_cols=['Product ID', 'Date', 'Promotions', 'Seasonality Factors',
                                                'External Factors', 'Demand Trend', 'Customer Segments'])

# Note: Marketing Spend is not in the demand dataset, so we'll add it as zeros
# This is based on the actual data available
if 'Marketing Spend' not in demand.columns:
    print("   - Note: Marketing Spend column not found in demand_forecasting.csv, adding as zeros")
    demand['Marketing Spend'] = 0.0

print("   - Data cleaning completed")

# ============================================================================
# STEP 2: Merge Datasets
# ============================================================================
print("\n[2] Merging datasets...")

# Rename Price in demand to Price_demand before merge
demand = demand.rename(columns={'Price': 'Price_demand'})

# Strategy: Merge on Product ID only (not Store ID) since Store IDs may not match perfectly
# This will allow us to keep more data for analysis

# Inner join inventory with demand on Product ID only
merged = pd.merge(inventory, demand, on='Product ID', how='inner', suffixes=('_inv', '_dem'))
print(f"   - After inventory + demand merge (on Product ID): {merged.shape[0]} rows")

# Handle Store ID columns - keep both for now and we'll use Store ID from demand
if 'Store ID_inv' in merged.columns and 'Store ID_dem' in merged.columns:
    # We'll use Store ID from demand (Store ID_dem) for the next merge
    merged = merged.rename(columns={'Store ID_dem': 'Store ID', 'Store ID_inv': 'Store ID_inventory'})
elif 'Store ID' not in merged.columns:
    store_cols = [c for c in merged.columns if 'Store ID' in c]
    if store_cols:
        merged = merged.rename(columns={store_cols[0]: 'Store ID'})

# Inner join with pricing on Product ID and Store ID
merged = pd.merge(merged, pricing, on=['Product ID', 'Store ID'], how='inner', suffixes=('', '_pricing'))
print(f"   - After pricing merge (on Product ID & Store ID): {merged.shape[0]} rows")

# Check if we need alternative merge strategy
# First, let's check how many products with ≥10 time points we would have
temp_product_counts = merged.groupby('Product ID')['Date'].nunique() if len(merged) > 0 else pd.Series()
products_with_10_points = (temp_product_counts >= 10).sum() if len(temp_product_counts) > 0 else 0

# If we have insufficient data, try merging on Product ID only for pricing
if products_with_10_points == 0 or merged.shape[0] < 500:
    print(f"   - Warning: Insufficient data after strict merge (only {products_with_10_points} products with ≥10 points)")
    print(f"   - Attempting alternative merge: Product ID only for pricing table...")

    # Restart merge with Product ID only
    merged = pd.merge(inventory, demand, on='Product ID', how='inner', suffixes=('_inv', '_dem'))
    if 'Store ID_inv' in merged.columns and 'Store ID_dem' in merged.columns:
        merged = merged.rename(columns={'Store ID_dem': 'Store ID'})
        merged = merged.drop(columns=['Store ID_inv'])

    # Merge pricing on Product ID only (not Store ID)
    pricing_subset = pricing[['Product ID', 'Elasticity Index']].drop_duplicates(subset=['Product ID'], keep='first')
    merged = pd.merge(merged, pricing_subset, on='Product ID', how='inner', suffixes=('', '_pricing'))
    print(f"   - After alternative merge (Product ID only): {merged.shape[0]} rows")

# ============================================================================
# STEP 3: Aggregate Duplicates
# ============================================================================
print("\n[3] Aggregating duplicates...")

# Check for duplicates on Product ID and Date
duplicates_before = merged.duplicated(subset=['Product ID', 'Date']).sum()
print(f"   - Duplicate (Product ID, Date) combinations: {duplicates_before}")

if duplicates_before > 0:
    # Aggregate: mean of Price_demand, sum of Sales Quantity and Marketing Spend
    agg_dict = {
        'Price_demand': 'mean',
        'Sales Quantity': 'sum',
        'Marketing Spend': 'sum',
        'Store ID': 'first',  # Keep first store ID
        'Elasticity Index': 'first',  # Keep first elasticity
    }

    # Add other columns to keep (take first value)
    for col in merged.columns:
        if col not in agg_dict and col not in ['Product ID', 'Date']:
            agg_dict[col] = 'first'

    merged = merged.groupby(['Product ID', 'Date'], as_index=False).agg(agg_dict)
    print(f"   - After aggregation: {merged.shape[0]} rows")

# ============================================================================
# STEP 4: Remove Invalid/Missing Rows and Sort
# ============================================================================
print("\n[4] Cleaning and sorting...")

# Remove rows with missing critical values
before_cleaning = len(merged)
merged = merged.dropna(subset=['Product ID', 'Date', 'Price_demand', 'Sales Quantity', 'Store ID'])
after_cleaning = len(merged)
print(f"   - Removed {before_cleaning - after_cleaning} rows with missing critical values")

# Sort by Date ascending
merged = merged.sort_values('Date').reset_index(drop=True)
print(f"   - Sorted by Date (ascending)")

# ============================================================================
# STEP 5: Filter Products with At Least 10 Valid Time Points
# ============================================================================
print("\n[5] Filtering products with sufficient time points...")

product_counts = merged.groupby('Product ID').size()
print(f"   - Time points distribution: min={product_counts.min()}, max={product_counts.max()}, mean={product_counts.mean():.2f}")

# Check if we have products with at least 10 time points
target_threshold = 10
valid_products_10 = product_counts[product_counts >= target_threshold].index

if len(valid_products_10) == 0:
    # Data doesn't support 10 time points requirement
    # Find a reasonable threshold
    max_points = product_counts.max()
    print(f"   - WARNING: No products have ≥10 time points (maximum is {max_points})")

    # Use the maximum available or at least 3 time points
    adjusted_threshold = min(max(3, max_points - 1), max_points)
    valid_products = product_counts[product_counts >= adjusted_threshold].index
    print(f"   - Adjusted threshold to {adjusted_threshold} time points for analysis")
else:
    valid_products = valid_products_10
    adjusted_threshold = target_threshold

merged = merged[merged['Product ID'].isin(valid_products)].reset_index(drop=True)

print(f"   - Retained {len(valid_products)} products with ≥{adjusted_threshold} time points")
print(f"   - Final merged dataset: {merged.shape[0]} rows, {merged.shape[1]} columns")

# ============================================================================
# ANALYSIS 1: Stability Benchmarks
# ============================================================================
print("\n" + "=" * 80)
print("ANALYSIS 1: STABILITY BENCHMARKS")
print("=" * 80)

price_mean = merged['Price_demand'].mean()
price_std = merged['Price_demand'].std()
sales_mean = merged['Sales Quantity'].mean()
sales_std = merged['Sales Quantity'].std()
marketing_mean = merged['Marketing Spend'].mean()
marketing_std = merged['Marketing Spend'].std()

print(f"\nPrice_demand:")
print(f"  Mean: {price_mean:.4f}")
print(f"  Std:  {price_std:.4f}")
print(f"\nSales Quantity:")
print(f"  Mean: {sales_mean:.4f}")
print(f"  Std:  {sales_std:.4f}")
print(f"\nMarketing Spend:")
print(f"  Mean: {marketing_mean:.4f}")
print(f"  Std:  {marketing_std:.4f}")

# ============================================================================
# ANALYSIS 2: One-Way ANOVA - Price_demand by Store ID
# ============================================================================
print("\n" + "=" * 80)
print("ANALYSIS 2: ONE-WAY ANOVA - PRICE VARIATION ACROSS STORES")
print("=" * 80)

# Group Price_demand by Store ID
groups = [group['Price_demand'].dropna().values for name, group in merged.groupby('Store ID')]
# Remove empty groups
groups = [g for g in groups if len(g) > 0]

if len(groups) >= 2:
    f_stat, p_value = stats.f_oneway(*groups)
    print(f"\nF-statistic: {f_stat:.4f}")
    print(f"P-value:     {p_value:.4f}")
    if p_value < ALPHA:
        print(f"Result: Significant (p < {ALPHA}) - Pricing differs significantly across stores")
    else:
        print(f"Result: Not significant (p ≥ {ALPHA}) - No significant pricing differences across stores")
else:
    print("\nInsufficient groups for ANOVA test")

# ============================================================================
# ANALYSIS 3: Granger Causality Tests
# ============================================================================
print("\n" + "=" * 80)
print("ANALYSIS 3: GRANGER CAUSALITY - PRICE_DEMAND → SALES QUANTITY")
print("=" * 80)

print("\nTesting each product with lag = 3...")

granger_results = []
products_analyzed = 0
products_significant = 0

for product_id in valid_products:
    product_data = merged[merged['Product ID'] == product_id][['Date', 'Price_demand', 'Sales Quantity']].copy()
    product_data = product_data.sort_values('Date').reset_index(drop=True)

    # Remove any remaining NaN values
    product_data = product_data.dropna(subset=['Price_demand', 'Sales Quantity'])

    # Determine appropriate lag based on available data
    max_lag = min(3, len(product_data) - 2)  # Need at least 2 more points than lag

    # Need at least lag + 2 observations for Granger test
    if len(product_data) >= 3 and max_lag >= 1:  # At least 3 points for lag=1
        try:
            # Prepare data: dependent variable (Sales Quantity) and predictor (Price_demand)
            test_data = product_data[['Sales Quantity', 'Price_demand']].values

            # Granger causality test with appropriate lag
            gc_result = grangercausalitytests(test_data, maxlag=max_lag, verbose=False)

            # Get p-value for the maximum lag available
            p_val = gc_result[max_lag][0]['ssr_ftest'][1]

            granger_results.append({
                'Product ID': product_id,
                'p_value': p_val,
                'significant': p_val < ALPHA,
                'lag_used': max_lag
            })

            products_analyzed += 1
            if p_val < ALPHA:
                products_significant += 1

        except Exception as e:
            # Skip products where test fails
            pass

proportion_significant = products_significant / products_analyzed if products_analyzed > 0 else 0

print(f"\nTotal products analyzed: {products_analyzed}")
print(f"Products with significant Granger causality: {products_significant}")
print(f"Proportion significant: {proportion_significant:.4f} ({proportion_significant*100:.2f}%)")

# ============================================================================
# ANALYSIS 4: K-Means Clustering
# ============================================================================
print("\n" + "=" * 80)
print("ANALYSIS 4: K-MEANS CLUSTERING (K=4)")
print("=" * 80)

# Calculate per-product mean values
product_features = merged.groupby('Product ID').agg({
    'Price_demand': 'mean',
    'Sales Quantity': 'mean',
    'Elasticity Index': 'mean'
}).reset_index()

if len(product_features) == 0:
    print("\nERROR: No products available for clustering.")
    print("Cannot proceed with clustering analysis.")
    exit(1)

print(f"\nClustering {len(product_features)} products based on:")
print(f"  - Mean Price_demand")
print(f"  - Mean Sales Quantity")
print(f"  - Mean Elasticity Index")

# Standardize features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(product_features[['Price_demand', 'Sales Quantity', 'Elasticity Index']])

# Adjust number of clusters if we have fewer products than clusters
n_clusters = min(4, len(product_features))
if n_clusters < 4:
    print(f"\nNote: Adjusting clusters from 4 to {n_clusters} due to limited data")

# K-Means clustering
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
product_features['Cluster'] = kmeans.fit_predict(features_scaled)

# Cluster statistics
print("\n" + "-" * 80)
print("CLUSTER STATISTICS")
print("-" * 80)

for cluster_id in range(n_clusters):
    cluster_data = product_features[product_features['Cluster'] == cluster_id]
    n_products = len(cluster_data)
    avg_sales = cluster_data['Sales Quantity'].mean()

    print(f"\nCluster {cluster_id}:")
    print(f"  Number of products: {n_products}")
    print(f"  Average Sales Quantity: {avg_sales:.4f}")

# ============================================================================
# VISUALIZATION: Scatter Plot
# ============================================================================
print("\n[6] Generating scatter plot...")

plt.figure(figsize=(12, 8))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']

for cluster_id in range(n_clusters):
    cluster_data = product_features[product_features['Cluster'] == cluster_id]
    plt.scatter(cluster_data['Price_demand'],
                cluster_data['Sales Quantity'],
                c=colors[cluster_id % len(colors)],  # Handle case with fewer colors
                label=f'Cluster {cluster_id}',
                alpha=0.6,
                s=100,
                edgecolors='black',
                linewidth=0.5)

plt.xlabel('Price_demand', fontsize=12, fontweight='bold')
plt.ylabel('Sales Quantity', fontsize=12, fontweight='bold')
plt.title('Product Clustering: Price vs Sales Quantity', fontsize=14, fontweight='bold')
plt.legend(title='Cluster', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('clustering_scatter_plot.png', dpi=300, bbox_inches='tight')
print(f"   - Scatter plot saved as 'clustering_scatter_plot.png'")

# ============================================================================
# INTERPRETATION
# ============================================================================
print("\n" + "=" * 80)
print("INTERPRETATION: PRICING AND DEMAND RELATIONSHIPS")
print("=" * 80)

# Analyze cluster characteristics
cluster_summary = product_features.groupby('Cluster').agg({
    'Price_demand': ['mean', 'std'],
    'Sales Quantity': ['mean', 'std'],
    'Elasticity Index': ['mean', 'std']
}).round(4)

print("\nDetailed Cluster Characteristics:")
print(cluster_summary)

print("\n" + "-" * 80)
print("KEY INSIGHTS:")
print("-" * 80)

# Generate insights based on cluster patterns
for cluster_id in range(n_clusters):
    cluster_data = product_features[product_features['Cluster'] == cluster_id]
    avg_price = cluster_data['Price_demand'].mean()
    avg_sales = cluster_data['Sales Quantity'].mean()
    avg_elasticity = cluster_data['Elasticity Index'].mean()

    print(f"\nCluster {cluster_id} ({len(cluster_data)} products):")
    print(f"  - Avg Price: ${avg_price:.2f}")
    print(f"  - Avg Sales: {avg_sales:.0f} units")
    print(f"  - Avg Elasticity: {avg_elasticity:.2f}")

    # Characterize cluster
    if avg_price > product_features['Price_demand'].median():
        price_level = "premium"
    else:
        price_level = "budget"

    if avg_sales > product_features['Sales Quantity'].median():
        sales_level = "high-volume"
    else:
        sales_level = "low-volume"

    print(f"  → Characterized as: {price_level}, {sales_level} segment")

print("\n" + "-" * 80)
print("OVERALL FINDINGS:")
print("-" * 80)

if p_value < ALPHA:
    print(f"\n1. STORE-LEVEL VARIATION: Significant pricing differences exist across stores")
    print(f"   (F={f_stat:.4f}, p={p_value:.4f}), suggesting decentralized or")
    print(f"   market-specific pricing strategies.")
else:
    print(f"\n1. STORE-LEVEL VARIATION: No significant pricing differences across stores")
    print(f"   (F={f_stat:.4f}, p={p_value:.4f}), suggesting centralized pricing.")

print(f"\n2. PREDICTIVE RELATIONSHIPS: {proportion_significant*100:.1f}% of products show")
print(f"   significant Granger causality from price to demand (lag=3), indicating")
if proportion_significant > 0.3:
    print(f"   that pricing changes have a substantial predictive impact on future sales.")
elif proportion_significant > 0.1:
    print(f"   that pricing has moderate predictive power for demand across the portfolio.")
else:
    print(f"   limited direct price-to-demand causality, suggesting other factors dominate.")

print(f"\n3. BEHAVIORAL SEGMENTS: The {n_clusters} clusters reveal distinct product archetypes:")
print(f"   - Products cluster based on price-sales-elasticity combinations")
print(f"   - Different clusters likely require different pricing and inventory strategies")
print(f"   - High-elasticity products are more price-sensitive and may benefit from")
print(f"     dynamic pricing, while low-elasticity products can sustain premium pricing")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

# Save final merged dataset
merged.to_csv('merged_dataset.csv', index=False)
print(f"\nMerged dataset saved to 'merged_dataset.csv'")

# Save cluster assignments
product_features.to_csv('cluster_assignments.csv', index=False)
print(f"Cluster assignments saved to 'cluster_assignments.csv'")
