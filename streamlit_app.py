import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
from collections import Counter

# Set up the page
st.set_page_config(page_title="CORD-19 Explorer", layout="wide")
st.title("📊 CORD-19 Research Papers Explorer")
st.write("Explore COVID-19 research papers from the CORD-19 dataset")

@st.cache_data
def load_data():
    """Load the dataset with caching"""
    try:
        df = pd.read_csv('metadata.csv')
        # Basic cleaning for the app
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['year'] = df['publish_time'].dt.year
        df['title'] = df['title'].fillna('Unknown Title')
        return df
    except FileNotFoundError:
        st.error("❌ metadata.csv file not found. Please make sure it's in the same directory.")
        return None

def main():
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    
    # Year range slider
    min_year = int(df['year'].min())
    max_year = int(df['year'].max())
    year_range = st.sidebar.slider(
        "Select Year Range",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year)
    )
    
    # Filter data based on selection
    filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Basic Statistics")
        st.metric("Total Papers", len(filtered_df))
        st.metric("Years Covered", f"{year_range[0]} - {year_range[1]}")
        st.metric("Available Journals", filtered_df['journal'].nunique())
    
    with col2:
        st.subheader("🔍 Data Sample")
        st.dataframe(filtered_df[['title', 'journal', 'year']].head(10))
    
    # Visualizations
    st.subheader("📊 Visualizations")
    
    # Create two columns for charts
    col3, col4 = st.columns(2)
    
    with col3:
        # Publications by year
        year_counts = filtered_df['year'].value_counts().sort_index()
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.bar(year_counts.index, year_counts.values, color='skyblue')
        ax1.set_title('Publications by Year')
        ax1.set_xlabel('Year')
        ax1.set_ylabel('Number of Papers')
        plt.xticks(rotation=45)
        st.pyplot(fig1)
    
    with col4:
        # Top journals
        top_journals = filtered_df['journal'].value_counts().head(10)
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        top_journals.plot(kind='bar', ax=ax2, color='lightcoral')
        ax2.set_title('Top 10 Journals')
        ax2.set_xlabel('Journal')
        ax2.set_ylabel('Number of Papers')
        plt.xticks(rotation=45)
        st.pyplot(fig2)
    
    # Word cloud
    st.subheader("☁️ Common Words in Titles")
    all_titles = ' '.join(filtered_df['title'].dropna().astype(str))
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_titles)
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    ax3.imshow(wordcloud, interpolation='bilinear')
    ax3.axis('off')
    ax3.set_title('Word Cloud of Paper Titles')
    st.pyplot(fig3)
    
    # Show raw data option
    if st.checkbox("Show raw data"):
        st.subheader("📄 Raw Data")
        st.dataframe(filtered_df)

if __name__ == "__main__":
    main()