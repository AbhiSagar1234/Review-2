"""
Retail Analytics Analysis: Correlation and ANOVA Study
Analyzing inventory monitoring, demand forecasting, and pricing optimization datasets
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("="*80)
print("RETAIL ANALYTICS: INTEGRATED CORRELATION & ANOVA ANALYSIS")
print("="*80)

# Load datasets
print("\n[1] Loading datasets...")
inventory_df = pd.read_csv('inventory_monitoring.csv')
demand_df = pd.read_csv('demand_forecasting.csv')
pricing_df = pd.read_csv('pricing_optimization.csv')

print(f"   - Inventory Monitoring: {inventory_df.shape[0]} records, {inventory_df.shape[1]} columns")
print(f"   - Demand Forecasting: {demand_df.shape[0]} records, {demand_df.shape[1]} columns")
print(f"   - Pricing Optimization: {pricing_df.shape[0]} records, {pricing_df.shape[1]} columns")

# ============================================================================
# PART 1: STOCK COVER DAYS AND SPEARMAN CORRELATION ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("PART 1: STOCK COVER DAYS vs STOCKOUT FREQUENCY CORRELATION")
print("="*80)

# Create Stock Cover Days feature
# Stock Cover Days = Stock Levels / Average Daily Sales
# First, calculate average daily sales per product-store combination

# Aggregate sales data from demand forecasting
sales_aggregation = demand_df.groupby(['Product ID', 'Store ID'])['Sales Quantity'].mean().reset_index()
sales_aggregation.rename(columns={'Sales Quantity': 'Average Daily Sales'}, inplace=True)

# Merge with inventory data
inventory_analysis = inventory_df.merge(
    sales_aggregation,
    on=['Product ID', 'Store ID'],
    how='left'
)

# Calculate Stock Cover Days
# Handle cases where Average Daily Sales might be 0 or missing
inventory_analysis['Average Daily Sales'].fillna(1, inplace=True)  # Avoid division by zero
inventory_analysis['Average Daily Sales'] = inventory_analysis['Average Daily Sales'].replace(0, 1)
inventory_analysis['Stock Cover Days'] = inventory_analysis['Stock Levels'] / inventory_analysis['Average Daily Sales']

print(f"\n[1.1] Stock Cover Days Feature Created")
print(f"   - Mean Stock Cover Days: {inventory_analysis['Stock Cover Days'].mean():.2f}")
print(f"   - Median Stock Cover Days: {inventory_analysis['Stock Cover Days'].median():.2f}")
print(f"   - Std Dev: {inventory_analysis['Stock Cover Days'].std():.2f}")

# Calculate Spearman rank correlation
spearman_corr, spearman_pvalue = stats.spearmanr(
    inventory_analysis['Stock Cover Days'],
    inventory_analysis['Stockout Frequency']
)

print(f"\n[1.2] Spearman Rank Correlation Analysis")
print(f"   - Spearman's rho (ρ): {spearman_corr:.4f}")
print(f"   - P-value: {spearman_pvalue:.6f}")
print(f"   - Significance level (α): 0.05")
print(f"   - Statistical significance: {'YES' if spearman_pvalue < 0.05 else 'NO'}")

print(f"\n[1.3] Interpretation:")
if spearman_pvalue < 0.05:
    if spearman_corr < 0:
        print(f"   ✓ The monotonic relationship is STATISTICALLY SIGNIFICANT (p < 0.05)")
        print(f"   ✓ Stock Cover Days shows a NEGATIVE correlation (ρ = {spearman_corr:.4f})")
        print(f"   ✓ Interpretation: Longer stock cover INVERSELY correlates with stockout risk")
        print(f"   ✓ As Stock Cover Days increases, Stockout Frequency tends to DECREASE")
        print(f"   ✓ This confirms that maintaining higher stock coverage reduces stockout incidents")
    else:
        print(f"   ! The monotonic relationship is STATISTICALLY SIGNIFICANT (p < 0.05)")
        print(f"   ! However, Stock Cover Days shows a POSITIVE correlation (ρ = {spearman_corr:.4f})")
        print(f"   ! This suggests that higher stock cover is associated with MORE stockouts")
        print(f"   ! This may indicate overstocking of slow-moving items or data quality issues")
else:
    print(f"   ✗ The monotonic relationship is NOT statistically significant (p = {spearman_pvalue:.6f})")
    print(f"   ✗ We cannot conclude that Stock Cover Days reliably predicts Stockout Frequency")

# Save updated inventory data
inventory_analysis.to_csv('inventory_monitoring_with_stock_cover.csv', index=False)
print(f"\n   - Enhanced dataset saved: inventory_monitoring_with_stock_cover.csv")

# ============================================================================
# PART 2: TWO-WAY ANOVA ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("PART 2: TWO-WAY ANOVA - SALES QUANTITY vs PROMOTIONS & SEASONALITY")
print("="*80)

# Prepare data for ANOVA
print("\n[2.1] Data Preparation")
print(f"   - Dependent Variable: Sales Quantity")
print(f"   - Factor 1: Promotions (Yes/No)")
print(f"   - Factor 2: Seasonality Factors (Holiday/Festival/None)")

# Clean missing values in Seasonality Factors
demand_df['Seasonality Factors'].fillna('None', inplace=True)

# Check factor levels
print(f"\n   - Promotions levels: {demand_df['Promotions'].unique()}")
print(f"   - Seasonality levels: {demand_df['Seasonality Factors'].unique()}")

# Perform two-way ANOVA using statsmodels for detailed results
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

# Create ANOVA model
model = ols('Q("Sales Quantity") ~ C(Promotions) + C(Q("Seasonality Factors")) + C(Promotions):C(Q("Seasonality Factors"))',
            data=demand_df).fit()
anova_table = anova_lm(model, typ=2)

print(f"\n[2.2] Two-Way ANOVA Results")
print("\n" + "-"*80)
print(anova_table)
print("-"*80)

# Extract key statistics
promotions_f = anova_table.loc['C(Promotions)', 'F']
promotions_p = anova_table.loc['C(Promotions)', 'PR(>F)']
seasonality_f = anova_table.loc['C(Q("Seasonality Factors"))', 'F']
seasonality_p = anova_table.loc['C(Q("Seasonality Factors"))', 'PR(>F)']
interaction_f = anova_table.loc['C(Promotions):C(Q("Seasonality Factors"))', 'F']
interaction_p = anova_table.loc['C(Promotions):C(Q("Seasonality Factors"))', 'PR(>F)']

print(f"\n[2.3] Main Effects and Interaction Summary")
print(f"\n   (a) F-statistics and P-values:")
print(f"       • Promotions:")
print(f"         - F-statistic: {promotions_f:.4f}")
print(f"         - P-value: {promotions_p:.6f}")
print(f"         - Significant: {'YES***' if promotions_p < 0.001 else 'YES**' if promotions_p < 0.01 else 'YES*' if promotions_p < 0.05 else 'NO'}")
print(f"\n       • Seasonality Factors:")
print(f"         - F-statistic: {seasonality_f:.4f}")
print(f"         - P-value: {seasonality_p:.6f}")
print(f"         - Significant: {'YES***' if seasonality_p < 0.001 else 'YES**' if seasonality_p < 0.01 else 'YES*' if seasonality_p < 0.05 else 'NO'}")
print(f"\n       • Promotions × Seasonality Interaction:")
print(f"         - F-statistic: {interaction_f:.4f}")
print(f"         - P-value: {interaction_p:.6f}")
print(f"         - Significant (p<0.05): {'YES***' if interaction_p < 0.001 else 'YES**' if interaction_p < 0.01 else 'YES*' if interaction_p < 0.05 else 'NO'}")

# Calculate effect sizes (eta-squared)
promotions_ss = anova_table.loc['C(Promotions)', 'sum_sq']
seasonality_ss = anova_table.loc['C(Q("Seasonality Factors"))', 'sum_sq']
interaction_ss = anova_table.loc['C(Promotions):C(Q("Seasonality Factors"))', 'sum_sq']
total_ss = anova_table['sum_sq'].sum()

promotions_eta = promotions_ss / total_ss
seasonality_eta = seasonality_ss / total_ss
interaction_eta = interaction_ss / total_ss

print(f"\n   (b) Effect Sizes (η²):")
print(f"       • Promotions: η² = {promotions_eta:.4f} ({promotions_eta*100:.2f}% of variance)")
print(f"       • Seasonality Factors: η² = {seasonality_eta:.4f} ({seasonality_eta*100:.2f}% of variance)")
print(f"       • Interaction: η² = {interaction_eta:.4f} ({interaction_eta*100:.2f}% of variance)")

larger_effect = "Promotions" if promotions_eta > seasonality_eta else "Seasonality Factors"
print(f"\n       ➤ LARGER EFFECT SIZE: {larger_effect} (η² = {max(promotions_eta, seasonality_eta):.4f})")

print(f"\n   (c) Interaction Significance:")
if interaction_p < 0.05:
    print(f"       ✓ The interaction IS SIGNIFICANT (p = {interaction_p:.6f} < 0.05)")
    print(f"       ✓ This indicates SYNERGISTIC promotional effectiveness during seasonal events")
    print(f"       ✓ The effect of promotions depends on the seasonality context")
    print(f"       ✓ Promotions may be more (or less) effective during specific seasonal periods")
else:
    print(f"       ✗ The interaction is NOT significant (p = {interaction_p:.6f} > 0.05)")
    print(f"       ✗ Promotions and Seasonality effects are independent")
    print(f"       ✗ No evidence of synergistic promotional effectiveness during seasonal events")

# Calculate group means for interpretation
group_means = demand_df.groupby(['Promotions', 'Seasonality Factors'])['Sales Quantity'].agg(['mean', 'std', 'count'])
print(f"\n[2.4] Group Means Analysis")
print("\n" + "-"*80)
print(group_means)
print("-"*80)

# ============================================================================
# PART 3: CROSS-DATASET CORRELATION HEATMAP WITH HIERARCHICAL CLUSTERING
# ============================================================================
print("\n" + "="*80)
print("PART 3: CROSS-DATASET FEATURE CORRELATION MATRIX")
print("="*80)

# Integrate datasets - merge on common keys
print("\n[3.1] Integrating datasets...")

# Since exact Product ID + Store ID matches may not exist across all datasets,
# we'll aggregate by Product ID to ensure we have data to correlate
inventory_agg = inventory_analysis.groupby('Product ID').agg({
    'Stock Levels': 'mean',
    'Supplier Lead Time (days)': 'mean',
    'Stockout Frequency': 'mean',
    'Reorder Point': 'mean',
    'Warehouse Capacity': 'mean',
    'Order Fulfillment Time (days)': 'mean',
    'Average Daily Sales': 'mean',
    'Stock Cover Days': 'mean'
}).reset_index()

demand_agg = demand_df.groupby('Product ID').agg({
    'Sales Quantity': 'mean',
    'Price': 'mean'
}).reset_index()
demand_agg.rename(columns={
    'Sales Quantity': 'Avg_Sales_Quantity',
    'Price': 'Avg_Price_Demand'
}, inplace=True)

pricing_agg = pricing_df.groupby('Product ID').agg({
    'Price': 'mean',
    'Competitor Prices': 'mean',
    'Discounts': 'mean',
    'Sales Volume': 'mean',
    'Customer Reviews': 'mean',
    'Return Rate (%)': 'mean',
    'Storage Cost': 'mean',
    'Elasticity Index': 'mean'
}).reset_index()
pricing_agg.rename(columns={'Price': 'Avg_Price_Pricing'}, inplace=True)

# Merge all datasets
integrated_df = inventory_agg.merge(demand_agg, on='Product ID', how='inner')
integrated_df = integrated_df.merge(pricing_agg, on='Product ID', how='inner')

print(f"   - Integrated dataset: {integrated_df.shape[0]} records aggregated by Product ID")

# Select continuous features for correlation analysis
continuous_features = [
    'Stock Levels', 'Supplier Lead Time (days)', 'Stockout Frequency',
    'Reorder Point', 'Warehouse Capacity', 'Order Fulfillment Time (days)',
    'Average Daily Sales', 'Stock Cover Days',
    'Avg_Sales_Quantity', 'Avg_Price_Demand',
    'Avg_Price_Pricing', 'Competitor Prices', 'Discounts', 'Sales Volume',
    'Customer Reviews', 'Return Rate (%)', 'Storage Cost', 'Elasticity Index'
]

# Create correlation dataframe
corr_df = integrated_df[continuous_features]

print(f"\n[3.2] Calculating Pearson correlations for {len(continuous_features)} features...")

# Remove any rows with NaN values
corr_df_clean = corr_df.dropna()
print(f"   - Cleaned data: {corr_df_clean.shape[0]} records (removed {corr_df.shape[0] - corr_df_clean.shape[0]} rows with missing values)")

correlation_matrix = corr_df_clean.corr(method='pearson')

# Create hierarchical clustering
print(f"\n[3.3] Performing hierarchical clustering...")

# Convert correlation to distance for clustering
# Distance = 1 - abs(correlation) to treat positive and negative correlations similarly
# Or use: Distance = 1 - correlation to keep sign information
distance_matrix = 1 - correlation_matrix.abs()

# Convert to condensed distance matrix
condensed_dist = squareform(distance_matrix, checks=False)

linkage_matrix = linkage(condensed_dist, method='average')

# Create figure with hierarchical clustering dendrograms
fig = plt.figure(figsize=(20, 18))

# Create grid for subplots
from matplotlib.gridspec import GridSpec
gs = GridSpec(4, 4, figure=fig, hspace=0.05, wspace=0.05)

# Dendrogram on top
ax_top = fig.add_subplot(gs[0, 1:3])
dendro_top = dendrogram(linkage_matrix, ax=ax_top, no_labels=True, color_threshold=0)
ax_top.axis('off')

# Dendrogram on left
ax_left = fig.add_subplot(gs[1:3, 0])
dendro_left = dendrogram(linkage_matrix, ax=ax_left, orientation='left', no_labels=True, color_threshold=0)
ax_left.axis('off')

# Main heatmap
ax_heatmap = fig.add_subplot(gs[1:3, 1:3])

# Reorder correlation matrix based on clustering
idx = dendro_top['leaves']
correlation_matrix_clustered = correlation_matrix.iloc[idx, idx]

# Create heatmap with annotations
sns.heatmap(correlation_matrix_clustered,
            annot=True,
            fmt='.2f',
            cmap='RdBu_r',  # Blue-White-Red diverging colormap
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            cbar_kws={'label': 'Pearson Correlation Coefficient', 'shrink': 0.8},
            ax=ax_heatmap,
            annot_kws={'fontsize': 6})

ax_heatmap.set_xticklabels(correlation_matrix_clustered.columns, rotation=45, ha='right', fontsize=8)
ax_heatmap.set_yticklabels(correlation_matrix_clustered.index, rotation=0, fontsize=8)

# Add title
fig.suptitle('Cross-Dataset Feature Correlation Matrix for Integrated Retail Analytics',
             fontsize=16, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig('correlation_heatmap_hierarchical.png', dpi=300, bbox_inches='tight')
print(f"\n   ✓ Heatmap saved: correlation_heatmap_hierarchical.png")
print(f"   ✓ Diverging colormap: Blue (negative) - White (zero) - Red (positive)")
print(f"   ✓ Correlation coefficients displayed with 2 decimal precision")
print(f"   ✓ Hierarchical clustering dendrograms on both axes")

# ============================================================================
# PART 4: STRATEGIC RECOMMENDATIONS
# ============================================================================
print("\n" + "="*80)
print("PART 4: STRATEGIC RECOMMENDATIONS FOR INVENTORY MANAGEMENT")
print("="*80)

print(f"\n[4.1] Analysis Summary:")
print(f"   • Spearman Correlation (Stock Cover Days vs Stockout): ρ = {spearman_corr:.4f}, p = {spearman_pvalue:.6f}")
print(f"   • Promotions × Seasonality Interaction: F = {interaction_f:.4f}, p = {interaction_p:.6f}")

print(f"\n[4.2] Strategic Recommendations:")

print(f"\n   Q1: Should safety stock levels be dynamically adjusted based on promotional calendars?")

if interaction_p < 0.05 and spearman_corr < 0:
    print(f"\n   ✓ RECOMMENDATION: YES - Implement dynamic safety stock adjustment")
    print(f"\n   Rationale:")
    print(f"   1. SIGNIFICANT INTERACTION EFFECT (p = {interaction_p:.6f} < 0.05):")
    print(f"      - Promotions and Seasonality exhibit synergistic effects on sales")
    print(f"      - Sales patterns during promotional periods vary by seasonal context")
    print(f"      - One-size-fits-all inventory strategy is suboptimal")
    print(f"\n   2. VALIDATED STOCK COVER-STOCKOUT RELATIONSHIP (ρ = {spearman_corr:.4f}):")
    print(f"      - Higher stock coverage significantly reduces stockout risk")
    print(f"      - The inverse correlation is statistically significant (p = {spearman_pvalue:.6f})")
    print(f"      - This confirms that preemptive stocking prevents lost sales")
    print(f"\n   3. OPERATIONAL IMPLEMENTATION:")
    print(f"      - Integrate promotional calendar into inventory planning systems")
    print(f"      - Increase safety stock coefficients 2-4 weeks before promotional events")
    print(f"      - Apply seasonality multipliers: Holiday vs Festival vs None periods")
    print(f"      - Use historical Promotions×Seasonality interaction data for forecasting")

    print(f"\n   Q2: Does interaction significance justify higher pre-seasonal inventory buffers")
    print(f"       despite carrying cost increases?")
    print(f"\n   ✓ RECOMMENDATION: YES - The benefits outweigh the costs")
    print(f"\n   Cost-Benefit Analysis:")
    print(f"   1. REVENUE PROTECTION:")
    print(f"      - Stockouts during promotional periods cause:")
    print(f"        • Direct lost sales (immediate revenue loss)")
    print(f"        • Customer switching to competitors (market share erosion)")
    print(f"        • Brand reputation damage (long-term impact)")
    print(f"      - The interaction effect (η² = {interaction_eta:.4f}) indicates substantial")
    print(f"        sales variability during Promotions×Seasonality combinations")
    print(f"\n   2. STOCKOUT RISK MITIGATION:")
    print(f"      - Spearman correlation confirms: Higher stock cover → Lower stockouts")
    print(f"      - During high-demand promotional/seasonal periods, stockout costs are AMPLIFIED")
    print(f"      - Lost opportunity cost during peak demand exceeds typical carrying costs")
    print(f"\n   3. CARRYING COST CONSIDERATIONS:")
    print(f"      - Incremental carrying costs are SHORT-TERM (pre-seasonal buffer)")
    print(f"      - Promotional periods have ACCELERATED inventory turnover")
    print(f"      - Effective inventory velocity during promotions reduces actual carrying duration")
    print(f"      - Storage costs are relatively fixed (warehouse capacity already allocated)")
    print(f"\n   4. RECOMMENDED BUFFER STRATEGY:")
    print(f"      - Calculate incremental buffer as: Base Safety Stock × (1 + Seasonal Factor)")
    print(f"      - Seasonal Factors derived from interaction term coefficients")
    print(f"      - Example: If Festival+Promotion shows 35% higher sales, increase buffer by 25-35%")
    print(f"      - Monitor actual vs. forecast performance; adjust factors quarterly")
    print(f"\n   5. RISK-ADJUSTED JUSTIFICATION:")
    print(f"      - Expected Value = (Probability of Stockout × Lost Revenue) - Carrying Cost")
    print(f"      - Given significant interaction effects, stockout probability is MATERIAL")
    print(f"      - Lost revenue during promotional peaks typically >> incremental carrying cost")
    print(f"      - Customer lifetime value losses from stockout frustration justify conservative buffering")

else:
    print(f"\n   ⚠ RECOMMENDATION: CONDITIONAL - Requires further investigation")
    print(f"\n   Analysis Findings:")
    if interaction_p >= 0.05:
        print(f"   - Promotions×Seasonality interaction is NOT significant (p = {interaction_p:.6f})")
        print(f"   - No strong evidence of synergistic effects")
    if spearman_corr >= 0 or spearman_pvalue >= 0.05:
        print(f"   - Stock Cover-Stockout relationship is not conclusively negative/significant")
        print(f"   - Need to investigate data quality and confounding factors")
    print(f"\n   Recommended Actions:")
    print(f"   1. Conduct root cause analysis of current stockout incidents")
    print(f"   2. Segment analysis by product category or customer segment")
    print(f"   3. Validate data quality and completeness")
    print(f"   4. Consider pilot program for selective high-value products")

print(f"\n[4.3] Implementation Roadmap:")
print(f"   Phase 1 (Month 1-2): Data Infrastructure")
print(f"   • Integrate promotional calendar into ERP/inventory systems")
print(f"   • Establish automated data pipelines for daily sales/stock monitoring")
print(f"   • Calculate baseline safety stock levels by product-store combination")
print(f"\n   Phase 2 (Month 2-3): Model Development")
print(f"   • Build Promotions×Seasonality forecasting models")
print(f"   • Develop dynamic safety stock algorithms incorporating interaction effects")
print(f"   • Create optimization models balancing stockout risk vs. carrying costs")
print(f"\n   Phase 3 (Month 3-6): Pilot Implementation")
print(f"   • Select high-volume, high-margin products for pilot")
print(f"   • Deploy dynamic safety stock adjustments for upcoming promotional cycle")
print(f"   • Monitor KPIs: Stockout frequency, inventory turnover, carrying costs, sales lift")
print(f"\n   Phase 4 (Month 6-12): Scaled Rollout")
print(f"   • Analyze pilot results and refine algorithms")
print(f"   • Expand to full product portfolio")
print(f"   • Establish continuous improvement processes with quarterly model recalibration")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)

# Save correlation matrix
correlation_matrix_clustered.to_csv('correlation_matrix_clustered.csv')
print(f"\n✓ Correlation matrix saved: correlation_matrix_clustered.csv")

# Save integrated dataset
integrated_df.to_csv('integrated_retail_dataset.csv', index=False)
print(f"✓ Integrated dataset saved: integrated_retail_dataset.csv")

print("\n" + "="*80)
print("OUTPUT FILES GENERATED:")
print("="*80)
print("1. inventory_monitoring_with_stock_cover.csv - Enhanced inventory data with Stock Cover Days")
print("2. correlation_heatmap_hierarchical.png - Cross-dataset correlation heatmap")
print("3. correlation_matrix_clustered.csv - Clustered correlation matrix")
print("4. integrated_retail_dataset.csv - Merged dataset from all three sources")
print("="*80)
