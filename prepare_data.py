"""
Data preparation and analysis script
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config import *
from utils import set_seed, create_stratified_splits, save_splits, log_class_distributions, plot_class_distribution

def analyze_metadata(df):
    """Analyze metadata distributions"""
    print("\n" + "="*50)
    print("METADATA ANALYSIS")
    print("="*50)
    
    # Basic info
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
    
    # Class distribution
    print(f"\nClass distribution:")
    class_dist = df['label'].value_counts().sort_index()
    for label, count in class_dist.items():
        percentage = (count / len(df)) * 100
        print(f"  {label}: {count:4d} ({percentage:5.1f}%)")
    
    # Age distribution
    print(f"\nAge statistics:")
    print(f"  Mean: {df['age'].mean():.1f}")
    print(f"  Std: {df['age'].std():.1f}")
    print(f"  Min: {df['age'].min():.1f}")
    print(f"  Max: {df['age'].max():.1f}")
    print(f"  Missing: {df['age'].isnull().sum()}")
    
    # Gender distribution
    print(f"\nGender distribution:")
    gender_dist = df['gender'].value_counts()
    for gender, count in gender_dist.items():
        percentage = (count / len(df)) * 100
        print(f"  {gender}: {count:4d} ({percentage:5.1f}%)")
    
    # Location distribution
    print(f"\nLocation distribution:")
    location_dist = df['location'].value_counts()
    for location, count in location_dist.items():
        percentage = (count / len(df)) * 100
        print(f"  {location}: {count:4d} ({percentage:5.1f}%)")

def create_visualizations(df):
    """Create data visualization plots"""
    plt.style.use('default')
    
    # Create a comprehensive visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Class distribution
    class_counts = df['label'].value_counts().sort_index()
    axes[0, 0].bar(class_counts.index, class_counts.values, color='skyblue')
    axes[0, 0].set_title('Class Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Class')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Class distribution (log scale)
    axes[0, 1].bar(class_counts.index, class_counts.values, color='lightcoral')
    axes[0, 1].set_yscale('log')
    axes[0, 1].set_title('Class Distribution (Log Scale)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Class')
    axes[0, 1].set_ylabel('Count (log)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Age distribution
    axes[0, 2].hist(df['age'].dropna(), bins=30, color='lightgreen', alpha=0.7, edgecolor='black')
    axes[0, 2].set_title('Age Distribution', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('Age')
    axes[0, 2].set_ylabel('Frequency')
    
    # Gender distribution
    gender_counts = df['gender'].value_counts()
    axes[1, 0].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', 
                   colors=['lightblue', 'pink'])
    axes[1, 0].set_title('Gender Distribution', fontsize=14, fontweight='bold')
    
    # Location distribution
    location_counts = df['location'].value_counts()
    axes[1, 1].bar(location_counts.index, location_counts.values, color='gold')
    axes[1, 1].set_title('Location Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Location')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # Age vs Class boxplot
    df_clean = df.dropna(subset=['age'])
    class_order = sorted(df_clean['label'].unique())
    sns.boxplot(data=df_clean, x='label', y='age', order=class_order, ax=axes[1, 2])
    axes[1, 2].set_title('Age Distribution by Class', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Class')
    axes[1, 2].set_ylabel('Age')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('data_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def calculate_imbalance_metrics(df):
    """Calculate class imbalance metrics"""
    class_counts = df['label'].value_counts().sort_index()
    
    # Imbalance ratio
    max_count = class_counts.max()
    min_count = class_counts.min()
    imbalance_ratio = max_count / min_count
    
    # Class weights (inverse frequency)
    total_samples = len(df)
    num_classes = len(class_counts)
    class_weights = {}
    
    print(f"\nClass imbalance metrics:")
    print(f"  Imbalance ratio: {imbalance_ratio:.1f}:1")
    print(f"  Most frequent class: {class_counts.idxmax()} ({max_count} samples)")
    print(f"  Least frequent class: {class_counts.idxmin()} ({min_count} samples)")
    
    print(f"\nRecommended class weights (inverse frequency):")
    for label, count in class_counts.items():
        weight = total_samples / (num_classes * count)
        class_weights[label] = weight
        print(f"  {label}: {weight:.3f}")
    
    return class_weights

def check_data_quality(df):
    """Check data quality issues"""
    print(f"\n" + "="*50)
    print("DATA QUALITY CHECK")
    print("="*50)
    
    # Check for duplicates
    duplicates = df.duplicated(subset=['imgFName']).sum()
    print(f"Duplicate image names: {duplicates}")
    
    # Check for missing values
    print(f"\nMissing values:")
    missing = df.isnull().sum()
    for col, count in missing.items():
        if count > 0:
            percentage = (count / len(df)) * 100
            print(f"  {col}: {count} ({percentage:.1f}%)")
    
    # Check age range
    if 'age' in df.columns:
        age_stats = df['age'].describe()
        print(f"\nAge statistics:")
        print(f"  Range: {age_stats['min']:.0f} - {age_stats['max']:.0f}")
        print(f"  Mean ± Std: {age_stats['mean']:.1f} ± {age_stats['std']:.1f}")
        
        # Check for outliers (age < 0 or age > 100)
        outliers = df[(df['age'] < 0) | (df['age'] > 100)]['age'].count()
        print(f"  Age outliers (< 0 or > 100): {outliers}")
    
    # Check encoding consistency
    if 'gender_enc' in df.columns:
        unique_gender_enc = df['gender_enc'].unique()
        print(f"\nGender encoding values: {sorted(unique_gender_enc)}")
    
    if 'location_enc' in df.columns:
        unique_location_enc = df['location_enc'].unique()
        print(f"Location encoding values: {sorted(unique_location_enc)}")

def main():
    """Main data preparation function"""
    set_seed(RANDOM_SEED)
    
    print("="*60)
    print("DATA PREPARATION AND ANALYSIS")
    print("="*60)
    
    # Load data
    print("Loading metadata...")
    try:
        df = pd.read_csv(META_FILE)
        print(f"Successfully loaded {len(df)} samples")
    except FileNotFoundError:
        print(f"Error: {META_FILE} not found!")
        return
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Analyze metadata
    analyze_metadata(df)
    
    # Check data quality
    check_data_quality(df)
    
    # Calculate imbalance metrics
    class_weights = calculate_imbalance_metrics(df)
    
    # Create visualizations
    print(f"\nCreating visualizations...")
    create_visualizations(df)
    
    # Create stratified splits
    print(f"\nCreating stratified splits...")
    try:
        train_df, val_df, test_df = create_stratified_splits(
            df, val_size=VAL_SIZE, test_size=TEST_SIZE, random_state=RANDOM_SEED
        )
        
        # Save splits
        save_splits(train_df, val_df, test_df)
        log_class_distributions(train_df, val_df, test_df)
        
        # Create split visualizations
        plot_class_distribution(train_df, "Training Set Class Distribution")
        plot_class_distribution(val_df, "Validation Set Class Distribution")
        plot_class_distribution(test_df, "Test Set Class Distribution")
        
        print(f"\nData preparation completed successfully!")
        print(f"Files created:")
        print(f"  - train_meta.csv ({len(train_df)} samples)")
        print(f"  - val_meta.csv ({len(val_df)} samples)")
        print(f"  - test_meta.csv ({len(test_df)} samples)")
        print(f"  - data_analysis.png")
        print(f"  - training_set_class_distribution.png")
        print(f"  - validation_set_class_distribution.png")
        print(f"  - test_set_class_distribution.png")
        
    except Exception as e:
        print(f"Error creating splits: {e}")

if __name__ == "__main__":
    main()