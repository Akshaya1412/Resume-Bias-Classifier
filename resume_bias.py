# ==============================
# Resume Screening Bias Analysis
# VS Code Version
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os

def load_dataset(file_path):
    """Load dataset safely"""
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return None
    try:
        df = pd.read_csv(file_path)
        print("✅ Dataset Loaded Successfully!\n")
        return df
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return None

def preprocess_data(df):
    """Preprocess dataset"""
    
    print("Shape:", df.shape)
    print("\nColumns:", df.columns)
    print("\nMissing Values:\n", df.isnull().sum())

    # Rename column if needed
    if 'Resume_str' not in df.columns:
        if 'resume_str' in df.columns:
            df.rename(columns={'resume_str': 'Resume_str'}, inplace=True)

    # Feature Engineering
    df['resume_length'] = df['Resume_str'].astype(str).apply(len)
    df['num_words'] = df['Resume_str'].astype(str).apply(lambda x: len(x.split()))

    # Simulated Selection
    df['Selected'] = np.where(
        df['resume_length'] > df['resume_length'].median(), 1, 0
    )

    print("\nSample Data:\n", df.head())

    return df

def visualize_data(df):
    """Generate all visualizations"""

    # Category Distribution
    plt.figure(figsize=(10,5))
    sns.countplot(y='Category', data=df, order=df['Category'].value_counts().index)
    plt.title("Job Category Distribution")
    plt.tight_layout()
    plt.show()

    # Resume Length vs Selection
    plt.figure(figsize=(6,4))
    sns.boxplot(x='Selected', y='resume_length', data=df)
    plt.title("Resume Length vs Selection")
    plt.tight_layout()
    plt.show()

    # Category vs Selection
    plt.figure(figsize=(12,5))
    sns.countplot(x='Category', hue='Selected', data=df)
    plt.xticks(rotation=90)
    plt.title("Selection by Category")
    plt.tight_layout()
    plt.show()

    # Correlation Heatmap
    plt.figure(figsize=(5,4))
    sns.heatmap(
        df[['resume_length','num_words','Selected']].corr(),
        annot=True,
        cmap='coolwarm'
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

def nlp_analysis(df):
    """Basic NLP analysis"""

    all_words = " ".join(df['Resume_str'].astype(str)).split()
    common_words = Counter(all_words).most_common(10)

    print("\nTop 10 Most Common Words:")
    for word, count in common_words:
        print(f"{word}: {count}")

def show_insights():
    """Print project insights"""

    print("\n--- INSIGHTS ---")
    print("1. Resumes with higher length tend to be selected more.")
    print("2. Certain job categories dominate the dataset.")
    print("3. Frequently occurring words indicate in-demand skills.")
    print("4. Resume structure and content influence selection probability.")

def main():
    # 👉 Change file name/path here if needed
    file_path = "Resume.csv"

    df = load_dataset(file_path)

    if df is None:
        return

    df = preprocess_data(df)

    visualize_data(df)
    nlp_analysis(df)
    show_insights()

    print("\n🎉 Project Completed Successfully!")

# Run the program
if __name__ == "__main__":
    main()