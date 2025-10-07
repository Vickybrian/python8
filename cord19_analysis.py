import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import streamlit as st
import re
from collections import Counter

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")

def load_data():
    """Load and return the CORD-19 dataset"""
    try:
        df = pd.read_csv('metadata.csv')
        print("Data loaded successfully!")
        return df
    except FileNotFoundError:
        print("Error: metadata.csv file not found. Please download it from Kaggle.")
        return None

def explore_data(df):
    """Basic data exploration"""
    print(f"Dataset shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum().sort_values(ascending=False))

def clean_data(df):
    """Clean and prepare the data"""
    # Create a copy for cleaning
    df_clean = df.copy()
    
    # Handle publication dates
    df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
    df_clean['year'] = df_clean['publish_time'].dt.year
    
    # Extract abstract word count
    df_clean['abstract_word_count'] = df_clean['abstract'].fillna('').apply(lambda x: len(str(x).split()))
    
    # Fill missing titles with 'Unknown'
    df_clean['title'] = df_clean['title'].fillna('Unknown Title')
    
    return df_clean

def analyze_data(df):
    """Perform basic analysis"""
    # Papers by year
    year_counts = df['year'].value_counts().sort_index()
    
    # Top journals
    top_journals = df['journal'].value_counts().head(10)
    
    # Word frequency in titles
    all_titles = ' '.join(df['title'].dropna().astype(str))
    words = re.findall(r'\b\w+\b', all_titles.lower())
    common_words = Counter(words).most_common(20)
    
    return year_counts, top_journals, common_words

def create_visualizations(df, year_counts, top_journals, common_words):
    """Create all visualizations"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Publications over time
    axes[0,0].bar(year_counts.index, year_counts.values, color='skyblue')
    axes[0,0].set_title('COVID-19 Publications by Year')
    axes[0,0].set_xlabel('Year')
    axes[0,0].set_ylabel('Number of Publications')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    # Plot 2: Top journals
    top_journals.plot(kind='bar', ax=axes[0,1], color='lightcoral')
    axes[0,1].set_title('Top 10 Journals by Publication Count')
    axes[0,1].set_xlabel('Journal')
    axes[0,1].set_ylabel('Number of Publications')
    axes[0,1].tick_params(axis='x', rotation=45)
    
    # Plot 3: Word cloud
    wordcloud = WordCloud(width=400, height=300, background_color='white').generate(' '.join(df['title'].dropna()))
    axes[1,0].imshow(wordcloud, interpolation='bilinear')
    axes[1,0].set_title('Common Words in Paper Titles')
    axes[1,0].axis('off')
    
    # Plot 4: Abstract word count distribution
    axes[1,1].hist(df['abstract_word_count'].dropna(), bins=30, color='lightgreen', edgecolor='black')
    axes[1,1].set_title('Distribution of Abstract Word Count')
    axes[1,1].set_xlabel('Word Count')
    axes[1,1].set_ylabel('Frequency')
    
    plt.tight_layout()
    return fig

def main():
    """Main analysis function"""
    print("Starting CORD-19 Data Analysis...")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Explore data
    explore_data(df)
    
    # Clean data
    df_clean = clean_data(df)
    
    # Analyze data
    year_counts, top_journals, common_words = analyze_data(df_clean)
    
    # Create visualizations
    fig = create_visualizations(df_clean, year_counts, top_journals, common_words)
    plt.show()
    
    # Print findings
    print("\n" + "="*60)
    print("KEY FINDINGS")
    print("="*60)
    print(f"Total papers: {len(df_clean)}")
    print(f"Years covered: {df_clean['year'].min()} - {df_clean['year'].max()}")
    print(f"Top journal: {top_journals.index[0]} ({top_journals.iloc[0]} papers)")
    print(f"Most common word in titles: '{common_words[0][0]}' ({common_words[0][1]} times)")

if __name__ == "__main__":
    main()