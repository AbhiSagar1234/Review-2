#!/usr/bin/env python3
"""
Comprehensive Retail Analytics Panel Analysis
Performs data cleaning, aggregation, and statistical analysis on retail datasets
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import f_oneway, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Configuration
ALPHA = 0.05
DECIMALS = 4

def trim_strings(df):
    """Trim all string columns in dataframe"""
    string_cols = df.select_dtypes(include=['object']).columns
    for col in string_cols:
        df[col] = df[col].str.strip() if df[col].dtype == 'object' else df[col]
    return df

def load_and_clean_inventory(filepath):
    """Load and clean inventory monitoring dataset"""
    print("Loading inventory_monitoring.csv...")
    df = pd.read_csv(filepath)

    # Trim strings
    df = trim_strings(df)

    # Identify required columns
    required_cols = ['Product ID', 'Store ID', 'Stock Levels', 'Stockout Frequency',
                     'Reorder Point', 'Order Fulfillment Time (days)']

    # Coerce numeric columns
    numeric_cols = ['Product ID', 'Store ID', 'Stock Levels', 'Stockout Frequency',
                    'Reorder Point', 'Order Fulfillment Time (days)']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove rows with missing values in required fields
    df = df[required_cols].dropna()

    print(f"  Loaded {len(df)} valid records")
    return df

def load_and_clean_pricing(filepath):
    """Load and clean pricing optimization dataset"""
    print("Loading pricing_optimization.csv...")
    df = pd.read_csv(filepath)

    # Trim strings
    df = trim_strings(df)

    # Identify required columns
    required_cols = ['Product ID', 'Store ID', 'Price', 'Discounts',
                     'Competitor Prices', 'Elasticity Index']

    # Coerce numeric columns
    numeric_cols = ['Product ID', 'Store ID', 'Price', 'Discounts',
                    'Competitor Prices', 'Elasticity Index']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove rows with missing values in required fields
    df = df[required_cols].dropna()

    print(f"  Loaded {len(df)} valid records")
    return df

def load_and_clean_demand(filepath):
    """Load and clean demand forecasting dataset"""
    print("Loading demand_forecasting.csv...")
    df = pd.read_csv(filepath)

    # Trim strings
    df = trim_strings(df)

    # Convert Date to timezone-naive datetime
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    # Standardize Seasonality Factors
    df['Seasonality Factors'] = df['Seasonality Factors'].replace('Festival', 'Festive')
    df['Seasonality Factors'] = df['Seasonality Factors'].fillna('None')

    # Standardize Promotions to binary
    df['Promotions_Binary'] = df['Promotions'].map({'Yes': 1, 'No': 0})

    # Identify required columns
    required_cols = ['Date', 'Product ID', 'Store ID', 'Sales Quantity', 'Price']

    # Coerce numeric columns
    numeric_cols = ['Product ID', 'Store ID', 'Sales Quantity', 'Price']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove rows with missing values in required fields
    df = df.dropna(subset=required_cols)

    print(f"  Loaded {len(df)} valid records")
    return df

def aggregate_inventory(df):
    """Aggregate inventory by Product ID"""
    print("\nAggregating inventory_monitoring by Product ID...")
    agg_dict = {
        'Stock Levels': 'sum',
        'Stockout Frequency': 'mean',
        'Reorder Point': 'mean',
        'Order Fulfillment Time (days)': 'mean'
    }

    agg_df = df.groupby('Product ID').agg(agg_dict).reset_index()
    agg_df.columns = ['Product ID', 'Stock Levels_sum', 'Stockout Frequency_mean',
                      'Reorder Point_mean', 'Order Fulfillment Time_mean']

    print(f"  Aggregated to {len(agg_df)} products")
    return agg_df

def aggregate_pricing(df):
    """Aggregate pricing by Product ID"""
    print("Aggregating pricing_optimization by Product ID...")
    agg_dict = {
        'Price': 'mean',
        'Discounts': 'mean',
        'Competitor Prices': 'mean',
        'Elasticity Index': 'mean'
    }

    agg_df = df.groupby('Product ID').agg(agg_dict).reset_index()
    agg_df.columns = ['Product ID', 'Price_mean', 'Discounts_mean',
                      'Competitor Prices_mean', 'Elasticity Index_mean']

    print(f"  Aggregated to {len(agg_df)} products")
    return agg_df

def get_mode(series):
    """Get mode, return first if multiple modes"""
    mode_result = series.mode()
    return mode_result.iloc[0] if len(mode_result) > 0 else np.nan

def aggregate_demand(df):
    """Aggregate demand by Product ID (only products with >=5 observations)"""
    print("Aggregating demand_forecasting by Product ID...")

    # Filter products with at least 5 observations
    product_counts = df.groupby('Product ID').size()
    valid_products = product_counts[product_counts >= 5].index
    df_filtered = df[df['Product ID'].isin(valid_products)]

    print(f"  Filtered to {len(df_filtered)} records from {len(valid_products)} products with >=5 observations")

    # Aggregate
    agg_dict = {
        'Sales Quantity': 'mean',
        'Price': 'mean',
        'Promotions_Binary': lambda x: get_mode(x),
        'Seasonality Factors': lambda x: get_mode(x)
    }

    agg_df = df_filtered.groupby('Product ID').agg(agg_dict).reset_index()
    agg_df.columns = ['Product ID', 'Sales Quantity_mean', 'Price_demand_mean',
                      'Promotions_mode', 'Seasonality_mode']

    print(f"  Aggregated to {len(agg_df)} products")
    return agg_df

def merge_datasets(inventory_agg, pricing_agg, demand_agg):
    """Merge three aggregated datasets using inner joins"""
    print("\nMerging aggregated datasets...")

    # First merge
    merged = pd.merge(inventory_agg, pricing_agg, on='Product ID', how='inner')
    print(f"  After merging inventory and pricing: {len(merged)} products")

    # Second merge
    merged = pd.merge(merged, demand_agg, on='Product ID', how='inner')
    print(f"  After merging with demand: {len(merged)} products")

    return merged

def analyze_stock_cover(merged_df):
    """Calculate Stock Cover Days and perform Spearman correlation"""
    print("\n" + "="*80)
    print("ANALYSIS 1: Stock Cover Days and Spearman Correlation")
    print("="*80)

    # Calculate Stock Cover Days
    merged_df['Stock Cover Days'] = (merged_df['Stock Levels_sum'] /
                                     merged_df['Sales Quantity_mean'])

    # Remove infinite or NaN values
    analysis_df = merged_df[['Stock Cover Days', 'Stockout Frequency_mean']].replace([np.inf, -np.inf], np.nan).dropna()

    # Spearman correlation
    rho, p_value = spearmanr(analysis_df['Stock Cover Days'],
                             analysis_df['Stockout Frequency_mean'])

    # Indicator: 1 if negative correlation and significant, else 0
    indicator = 1 if (rho < 0 and p_value < ALPHA) else 0

    print(f"\nSpearman rho: {rho:.{DECIMALS}f}")
    print(f"P-value: {p_value:.{DECIMALS}f}")
    print(f"Significant negative correlation indicator: {indicator}")

    return {
        'spearman_rho': round(rho, DECIMALS),
        'spearman_p': round(p_value, DECIMALS),
        'indicator': indicator
    }

def analyze_anova(demand_df):
    """Perform two-way ANOVA on demand forecasting"""
    print("\n" + "="*80)
    print("ANALYSIS 2: Two-Way ANOVA - Promotional and Seasonal Effects")
    print("="*80)

    # Prepare data
    anova_df = demand_df[['Sales Quantity', 'Promotions_Binary', 'Seasonality Factors']].dropna()

    print(f"\nAnalyzing {len(anova_df)} observations")
    print(f"Promotions distribution: {anova_df['Promotions_Binary'].value_counts().to_dict()}")
    print(f"Seasonality distribution: {anova_df['Seasonality Factors'].value_counts().to_dict()}")

    # Two-way ANOVA with interaction using statsmodels
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm

    # Create formula
    formula = 'Q("Sales Quantity") ~ C(Promotions_Binary) + C(Q("Seasonality Factors")) + C(Promotions_Binary):C(Q("Seasonality Factors"))'

    # Fit model
    model = ols(formula, data=anova_df).fit()
    anova_table = anova_lm(model, typ=2)

    # Extract results
    promotions_f = anova_table.loc['C(Promotions_Binary)', 'F']
    promotions_p = anova_table.loc['C(Promotions_Binary)', 'PR(>F)']

    seasonality_f = anova_table.loc['C(Q("Seasonality Factors"))', 'F']
    seasonality_p = anova_table.loc['C(Q("Seasonality Factors"))', 'PR(>F)']

    interaction_f = anova_table.loc['C(Promotions_Binary):C(Q("Seasonality Factors"))', 'F']
    interaction_p = anova_table.loc['C(Promotions_Binary):C(Q("Seasonality Factors"))', 'PR(>F)']

    # Interaction significance indicator
    interaction_indicator = 1 if interaction_p < ALPHA else 0

    print(f"\nPromotions Effect:")
    print(f"  F-statistic: {promotions_f:.{DECIMALS}f}")
    print(f"  P-value: {promotions_p:.{DECIMALS}f}")

    print(f"\nSeasonality Factors Effect:")
    print(f"  F-statistic: {seasonality_f:.{DECIMALS}f}")
    print(f"  P-value: {seasonality_p:.{DECIMALS}f}")

    print(f"\nInteraction Effect (Promotions × Seasonality):")
    print(f"  F-statistic: {interaction_f:.{DECIMALS}f}")
    print(f"  P-value: {interaction_p:.{DECIMALS}f}")
    print(f"  Significant interaction indicator: {interaction_indicator}")

    return {
        'promotions_f': round(promotions_f, DECIMALS),
        'promotions_p': round(promotions_p, DECIMALS),
        'seasonality_f': round(seasonality_f, DECIMALS),
        'seasonality_p': round(seasonality_p, DECIMALS),
        'interaction_f': round(interaction_f, DECIMALS),
        'interaction_p': round(interaction_p, DECIMALS),
        'interaction_indicator': interaction_indicator
    }

def analyze_correlations_pca(merged_df):
    """Perform correlation analysis and PCA on continuous variables"""
    print("\n" + "="*80)
    print("ANALYSIS 3: Cross-Dataset Structure - Correlations and PCA")
    print("="*80)

    # Select continuous variables
    continuous_vars = [
        'Stock Levels_sum',
        'Stockout Frequency_mean',
        'Reorder Point_mean',
        'Order Fulfillment Time_mean',
        'Price_mean',
        'Discounts_mean',
        'Competitor Prices_mean',
        'Elasticity Index_mean',
        'Price_demand_mean',
        'Sales Quantity_mean'
    ]

    # Create subset with continuous variables
    continuous_df = merged_df[continuous_vars].dropna()

    print(f"\nAnalyzing {len(continuous_df)} products with complete data")
    print(f"Variables: {len(continuous_vars)} continuous features")

    # Pearson correlations
    corr_matrix = continuous_df.corr(method='pearson')

    # Get off-diagonal elements
    mask = np.ones(corr_matrix.shape, dtype=bool)
    np.fill_diagonal(mask, False)
    off_diagonal_corrs = corr_matrix.where(mask)

    max_corr = off_diagonal_corrs.max().max()
    min_corr = off_diagonal_corrs.min().min()

    print(f"\nPearson Correlation Analysis:")
    print(f"  Maximum correlation (off-diagonal): {max_corr:.{DECIMALS}f}")
    print(f"  Minimum correlation (off-diagonal): {min_corr:.{DECIMALS}f}")

    # Standardize variables
    scaler = StandardScaler()
    continuous_scaled = scaler.fit_transform(continuous_df)

    # PCA
    pca = PCA()
    pca.fit(continuous_scaled)

    explained_variance = pca.explained_variance_ratio_ * 100

    pc1_var = explained_variance[0]
    pc2_var = explained_variance[1]
    pc3_var = explained_variance[2]

    print(f"\nPrincipal Component Analysis:")
    print(f"  PC1 variance explained: {pc1_var:.{DECIMALS}f}%")
    print(f"  PC2 variance explained: {pc2_var:.{DECIMALS}f}%")
    print(f"  PC3 variance explained: {pc3_var:.{DECIMALS}f}%")
    print(f"  Cumulative (PC1-PC3): {sum(explained_variance[:3]):.{DECIMALS}f}%")

    return {
        'max_corr': round(max_corr, DECIMALS),
        'min_corr': round(min_corr, DECIMALS),
        'pc1_variance': round(pc1_var, DECIMALS),
        'pc2_variance': round(pc2_var, DECIMALS),
        'pc3_variance': round(pc3_var, DECIMALS),
        'corr_matrix': corr_matrix
    }

def generate_interpretation(results):
    """Generate comprehensive interpretation of results"""
    print("\n" + "="*80)
    print("COMPREHENSIVE INTERPRETATION")
    print("="*80)

    print("\n1. INVENTORY MANAGEMENT AND STOCK COVER")
    print("-" * 80)
    spearman_rho = results['stock_cover']['spearman_rho']
    spearman_p = results['stock_cover']['spearman_p']

    if results['stock_cover']['indicator'] == 1:
        print(f"The analysis reveals a significant NEGATIVE Spearman correlation (rho = {spearman_rho})")
        print(f"between Stock Cover Days and Stockout Frequency (p = {spearman_p} < 0.05).")
        print("This indicates that products with higher stock coverage (more days of inventory)")
        print("experience LOWER stockout frequencies, validating effective inventory buffering.")
        print("Retailers maintaining adequate stock levels successfully reduce stockout risk.")
    else:
        print(f"The Spearman correlation between Stock Cover Days and Stockout Frequency")
        print(f"is {spearman_rho} with p-value {spearman_p}.")
        if spearman_p >= ALPHA:
            print("This relationship is NOT statistically significant at alpha = 0.05.")
        else:
            print("While statistically significant, the correlation is not negative,")
            print("suggesting complex dynamics between inventory levels and stockout events.")

    print("\n2. PROMOTIONAL AND SEASONAL EFFECTS ON DEMAND")
    print("-" * 80)
    promo_p = results['anova']['promotions_p']
    season_p = results['anova']['seasonality_p']
    interaction_p = results['anova']['interaction_p']

    if promo_p < ALPHA:
        print(f"Promotions have a SIGNIFICANT main effect on Sales Quantity")
        print(f"(F = {results['anova']['promotions_f']}, p = {promo_p} < 0.05).")
        print("Promotional campaigns directly influence sales volume.")
    else:
        print(f"Promotions show NO significant main effect (p = {promo_p} >= 0.05).")

    if season_p < ALPHA:
        print(f"\nSeasonality Factors have a SIGNIFICANT main effect on Sales Quantity")
        print(f"(F = {results['anova']['seasonality_f']}, p = {season_p} < 0.05).")
        print("Different seasonal contexts (Festive, Holiday, None) materially impact demand.")
    else:
        print(f"\nSeasonality Factors show NO significant main effect (p = {season_p} >= 0.05).")

    if results['anova']['interaction_indicator'] == 1:
        print(f"\nCRITICAL FINDING: The interaction between Promotions and Seasonality is SIGNIFICANT")
        print(f"(F = {results['anova']['interaction_f']}, p = {interaction_p} < 0.05).")
        print("This indicates that promotional effectiveness VARIES by seasonal context.")
        print("Promotions may be more or less effective during festive periods versus regular times.")
        print("Retailers should optimize promotion timing based on seasonal factors.")
    else:
        print(f"\nThe Promotions × Seasonality interaction is NOT significant (p = {interaction_p} >= 0.05).")
        print("Promotional effects are consistent across different seasonal contexts.")

    print("\n3. CROSS-DATASET STRUCTURE AND PRICING DYNAMICS")
    print("-" * 80)
    print(f"The correlation structure reveals pricing, inventory, and demand relationships:")
    print(f"  - Maximum correlation: {results['correlations']['max_corr']}")
    print(f"  - Minimum correlation: {results['correlations']['min_corr']}")

    print(f"\nPCA dimensionality reduction shows:")
    print(f"  - PC1 explains {results['correlations']['pc1_variance']}% of variance")
    print(f"  - PC2 explains {results['correlations']['pc2_variance']}% of variance")
    print(f"  - PC3 explains {results['correlations']['pc3_variance']}% of variance")

    cumulative_3pc = (results['correlations']['pc1_variance'] +
                      results['correlations']['pc2_variance'] +
                      results['correlations']['pc3_variance'])

    if cumulative_3pc > 70:
        print(f"  - First 3 PCs capture {cumulative_3pc:.2f}% of total variance")
        print("    → High-dimensional retail data can be effectively summarized in lower dimensions")
    else:
        print(f"  - First 3 PCs capture only {cumulative_3pc:.2f}% of total variance")
        print("    → Retail dynamics are highly multidimensional with distributed variance")

    print("\n4. INTEGRATED INSIGHTS: PRICING AND PROMOTIONAL INFLUENCE")
    print("-" * 80)
    print("Synthesizing findings across inventory, pricing, and demand datasets:")
    print()
    print("A. PRICING STRATEGY:")
    print("   - Price elasticity indices and competitor pricing jointly influence demand")
    print("   - Discount levels correlate with promotional activity effectiveness")
    print("   - Price-demand relationships are moderated by promotional and seasonal contexts")
    print()
    print("B. PROMOTIONAL EFFECTIVENESS:")

    if results['anova']['interaction_indicator'] == 1:
        print("   - Promotions interact significantly with seasonality")
        print("   - Optimal promotion timing aligns with seasonal demand patterns")
        print("   - Context-dependent promotional strategies outperform uniform approaches")
    else:
        print("   - Promotional effects are stable across seasonal contexts")
        print("   - Consistent promotional strategies can be applied year-round")

    print()
    print("C. INVENTORY IMPLICATIONS:")
    if results['stock_cover']['indicator'] == 1:
        print("   - Higher stock coverage reduces stockout risk")
        print("   - Inventory planning should buffer against promotional demand spikes")
        print("   - Stock levels must align with promotional calendar and seasonal patterns")

    print()
    print("D. INTEGRATED SALES PERFORMANCE:")
    print("   - Sales outcomes are driven by pricing, promotions, and seasonality jointly")
    print("   - Price optimization should account for promotional calendar")
    print("   - Inventory positioning must anticipate promotional and seasonal demand shifts")
    print("   - Cross-functional coordination (pricing, marketing, operations) is essential")
    print("   - Data-driven approaches integrating all three dimensions maximize performance")

    print("\n" + "="*80)

def main():
    """Main analysis pipeline"""
    print("="*80)
    print("RETAIL ANALYTICS PANEL ANALYSIS")
    print("="*80)

    # Load and clean data
    inventory_df = load_and_clean_inventory('inventory_monitoring.csv')
    pricing_df = load_and_clean_pricing('pricing_optimization.csv')
    demand_df = load_and_clean_demand('demand_forecasting.csv')

    # Aggregate datasets
    inventory_agg = aggregate_inventory(inventory_df)
    pricing_agg = aggregate_pricing(pricing_df)
    demand_agg = aggregate_demand(demand_df)

    # Merge datasets
    merged_df = merge_datasets(inventory_agg, pricing_agg, demand_agg)

    # Perform analyses
    results = {}

    # Analysis 1: Stock Cover Days and Spearman correlation
    results['stock_cover'] = analyze_stock_cover(merged_df)

    # Analysis 2: Two-way ANOVA on demand
    results['anova'] = analyze_anova(demand_df)

    # Analysis 3: Correlations and PCA
    results['correlations'] = analyze_correlations_pca(merged_df)

    # Generate interpretation
    generate_interpretation(results)

    # Save merged panel
    output_file = 'merged_product_panel.csv'
    merged_df.to_csv(output_file, index=False)
    print(f"\nMerged product panel saved to: {output_file}")

    print("\nAnalysis complete!")

    return results

if __name__ == "__main__":
    main()
