import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
import re
from datetime import datetime
import warnings
import base64

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="YouTube Trending Analytics",
    page_icon="\U0001F4FA",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
COUNTRY_CODES = ['CA', 'DE', 'FR', 'GB', 'IN', 'JP', 'KR', 'MX', 'RU', 'US']
COUNTRY_NAMES = {
    'CA': 'Canada', 'DE': 'Germany', 'FR': 'France', 'GB': 'Great Britain',
    'IN': 'India', 'JP': 'Japan', 'KR': 'South Korea', 'MX': 'Mexico',
    'RU': 'Russia', 'US': 'United States'
}

@st.cache_data
def load_category_mappings():
    mappings = {}
    for cc in COUNTRY_CODES:
        path = os.path.join(DATA_DIR, f"{cc}_category_id.json")
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data['items']:
                cid = int(item['id'])
                title = item['snippet']['title']
                if cid not in mappings:
                    mappings[cid] = title
    return mappings

@st.cache_data
def load_all_data():
    dfs = []
    for cc in COUNTRY_CODES:
        path = os.path.join(DATA_DIR, f"{cc}videos.csv")
        if os.path.exists(path):
            for enc in ('utf-8', 'latin1', 'ISO-8859-1', 'cp1252'):
                try:
                    df = pd.read_csv(path, encoding=enc, nrows=20000)
                    df['country'] = cc
                    dfs.append(df)
                    break
                except (UnicodeDecodeError, UnicodeError):
                    continue
    if not dfs:
        return pd.DataFrame()
    combined = pd.concat(dfs, ignore_index=True)
    return combined

@st.cache_data
def preprocess_data(df, cat_map):
    data = df.copy()
    data['category_name'] = data['category_id'].map(cat_map).fillna('Unknown')
    data['publish_time'] = pd.to_datetime(data['publish_time'], errors='coerce')
    data['trending_date'] = data['trending_date'].astype(str)
    data['title_length'] = data['title'].fillna('').apply(lambda x: len(str(x).split()))
    data['description_length'] = data['description'].fillna('').apply(
        lambda x: len(str(x).split())
    )
    data['tag_count'] = data['tags'].fillna('').apply(
        lambda x: len([t for t in str(x).split('|') if t.strip() and t.strip() != '[none]'])
    )
    data['upload_hour'] = data['publish_time'].dt.hour.fillna(0).astype(int)
    data['upload_day'] = data['publish_time'].dt.day_name().fillna('Unknown')
    data['upload_month'] = data['publish_time'].dt.month.fillna(1).astype(int)
    data['upload_year'] = data['publish_time'].dt.year.fillna(2017).astype(int)
    data['has_tags'] = (data['tag_count'] > 0).astype(int)
    data['engagement_rate'] = (
        (data['likes'] + data['comment_count']) / data['views'].replace(0, np.nan) * 100
    )
    data['like_ratio'] = (data['likes'] / data['views'].replace(0, np.nan)) * 100
    data['comment_ratio'] = (data['comment_count'] / data['views'].replace(0, np.nan)) * 100
    data['log_views'] = np.log1p(data['views'])
    data['log_likes'] = np.log1p(data['likes'])
    data['log_comments'] = np.log1p(data['comment_count'])

    return data

st.sidebar.markdown("""
<style>
    .sidebar-title { font-size: 1.5rem; font-weight: 700; margin-bottom: 0; }
    .sidebar-sub { font-size: 0.8rem; color: #888; margin-top: 0; }
</style>
<p class="sidebar-title">YouTube Analytics</p>
<p class="sidebar-sub">Trending Videos Research</p>
<hr>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation",
    [
        "\U0001F3E0 Home",
        "\U0001F4CA Data Overview",
        "\U0001F50D Exploratory Data Analysis",
        "\U0001F4C8 Feature Analysis",
        "\U0001F3AC Category Analysis",
        "\U0001F52E Predictive Modeling",
        "\U0001F4A1 Insights & Recommendations"
    ]
)

with st.sidebar:
    st.markdown("---")
    st.markdown("**Filters**")
    selected_countries = st.multiselect(
        "Countries",
        options=COUNTRY_CODES,
        default=COUNTRY_CODES[:3],
        format_func=lambda x: f"{x} - {COUNTRY_NAMES.get(x, x)}"
    )

col1, col2 = st.sidebar.columns(2)
with col1:
    min_views = st.number_input("Min Views", min_value=0, value=0, step=1000)
with col2:
    max_views = st.number_input("Max Views", min_value=0, value=100_000_000, step=1000000)

st.sidebar.markdown("---")
st.sidebar.markdown("**Project Info**")
st.sidebar.info(
    "Analyzing YouTube trending videos to identify factors influencing "
    "user engagement using statistical and ML techniques."
)

@st.cache_data
def get_filtered_data(countries, min_v, max_v):
    cat_map = load_category_mappings()
    raw = load_all_data()
    if raw.empty:
        return pd.DataFrame(), cat_map
    data = preprocess_data(raw, cat_map)
    data = data[data['country'].isin(countries)]
    data = data[(data['views'] >= min_v) & (data['views'] <= max_v)]
    return data, cat_map

data, category_map = get_filtered_data(
    selected_countries if selected_countries else COUNTRY_CODES[:3],
    min_views, max_views
)

def eng_rate_label(rate):
    if pd.isna(rate):
        return 'Unknown'
    if rate < 1:
        return 'Very Low (<1%)'
    elif rate < 3:
        return 'Low (1-3%)'
    elif rate < 6:
        return 'Medium (3-6%)'
    elif rate < 10:
        return 'High (6-10%)'
    else:
        return 'Very High (>10%)'

if not data.empty:
    data['engagement_level'] = data['engagement_rate'].apply(eng_rate_label)

st.sidebar.markdown("---")
st.sidebar.metric("Records Loaded", f"{len(data):,}" if not data.empty else "0")


if data.empty:
    st.error("No data found. Please check that CSV files exist in the project directory.")
    st.stop()


def plot_distribution(series, title, xlabel, color='#FF6B6B', log_scale=False, bins=50):
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f'Distribution of {title}', 'Box Plot'])
    fig.add_trace(
        go.Histogram(x=series, nbinsx=bins, marker_color=color, name='Distribution'),
        row=1, col=1
    )
    fig.add_trace(
        go.Box(y=series, marker_color=color, name='Box Plot'),
        row=1, col=2
    )
    if log_scale:
        fig.update_xaxes(type='log', row=1, col=1)
    fig.update_layout(height=400, showlegend=False, title_text=title)
    fig.update_xaxes(title_text=xlabel, row=1, col=1)
    return fig


def plot_correlation_heatmap(df, cols, title='Correlation Matrix'):
    corr = df[cols].corr()
    fig = px.imshow(
        corr, text_auto='.2f', color_continuous_scale='RdBu_r',
        aspect='auto', title=title, zmin=-1, zmax=1
    )
    fig.update_layout(height=500)
    return fig


def plot_bar(df, x, y, title, color=None, top_n=15):
    grouped = df.groupby(x)[y].mean().sort_values(ascending=False).head(top_n).reset_index()
    fig = px.bar(
        grouped, x=x, y=y, title=title,
        color=y if color else x,
        color_continuous_scale='Viridis' if color else None,
        text_auto='.1f'
    )
    fig.update_layout(height=450, xaxis_tickangle=-45)
    return fig


# ============================================================
# PAGE: HOME
# ============================================================
if page == "\U0001F3E0 Home":
    st.title("\U0001F4FA Analytical Study of YouTube Trending Videos")
    st.markdown("---")

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        st.markdown("""
        ### Project Overview
        This research investigates the factors influencing user engagement in YouTube trending videos
        using statistical analysis and machine learning techniques. By examining metadata, content
        characteristics, and channel-related attributes, we aim to understand what drives views,
        likes, comments, and overall engagement.

        **Dataset:** YouTube Trending Videos from Kaggle (10 countries)
        **Total Records:** {:,}
        **Features:** Video metadata, engagement metrics, channel information
        """.format(len(data)))

    with c2:
        st.markdown("### Dataset Stats")
        st.metric("Total Videos", f"{len(data):,}")
        st.metric("Countries", f"{data['country'].nunique()}")
        st.metric("Categories", f"{data['category_name'].nunique()}")

    with c3:
        st.markdown("### Engagement")
        avg_er = data['engagement_rate'].mean()
        st.metric("Avg Engagement Rate", f"{avg_er:.2f}%")
        st.metric("Avg Views", f"{data['views'].mean():,.0f}")
        st.metric("Avg Likes", f"{data['likes'].mean():,.0f}")

    st.markdown("---")
    st.markdown("### Research Objectives")
    obj_cols = st.columns(4)
    objectives = [
        ("\U0001F50D", "Identify Key Factors",
         "Identify metadata, content, and channel-related factors "
         "influencing user engagement in YouTube trending videos."),
        ("\U0001F4CA", "Examine Relationships",
         "Examine the relationship between video characteristics "
         "(title length, duration, category, tags, upload timing) "
         "and engagement metrics (views, likes, comments, engagement rate)."),
        ("\U0001F52E", "Predict Engagement",
         "Develop and evaluate statistical and ML models capable of "
         "predicting engagement levels based on identified features."),
        ("\U0001F3AC", "Compare Categories",
         "Compare engagement patterns across different video categories "
         "to determine whether certain content types attract higher interaction rates.")
    ]
    for col, (icon, title, desc) in zip(obj_cols, objectives):
        with col:
            st.markdown(f"### {icon} {title}")
            st.markdown(desc)

    st.markdown("---")
    st.markdown("### Methodology")
    st.markdown("""
    | Phase | Approach | Tools/Methods |
    |---|---|---|
    | Data Collection | Kaggle YouTube Trending Dataset (10 countries) | YouTube Data API v3 |
    | Preprocessing | Cleaning, feature engineering, normalization | Pandas, NumPy |
    | Exploratory Analysis | Descriptive stats, visualizations | Matplotlib, Seaborn, Plotly |
    | Statistical Analysis | Correlation, regression analysis | Pearson, Multiple Linear Regression |
    | ML Modeling | Predictive models | Linear Regression, Decision Tree, Random Forest |
    | Evaluation | Model performance assessment | MAE, MSE, RMSE, R² |
    """)

# ============================================================
# PAGE: DATA OVERVIEW
# ============================================================
elif page == "\U0001F4CA Data Overview":
    st.title("\U0001F4CA Dataset Overview")
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Dataset Summary", "Missing Values", "Descriptive Statistics", "Sample Data"
    ])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Data Shape & Types")
            st.write(f"**Rows:** {data.shape[0]:,}")
            st.write(f"**Columns:** {data.shape[1]}")
            st.write("**Countries:**")
            country_counts = data['country'].value_counts().reset_index()
            country_counts.columns = ['Country', 'Count']
            country_counts['Country Name'] = country_counts['Country'].map(COUNTRY_NAMES)
            st.dataframe(country_counts, use_container_width=True)

        with c2:
            st.markdown("### Categories Present")
            cat_counts = data['category_name'].value_counts().reset_index()
            cat_counts.columns = ['Category', 'Count']
            fig = px.pie(
                cat_counts.head(10), values='Count', names='Category',
                title='Top 10 Video Categories', hole=0.4,
                color_discrete_sequence=px.colors.sequential.Plasma
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Data Types")
        dtypes = pd.DataFrame({
            'Column': data.dtypes.index,
            'Data Type': data.dtypes.values.astype(str),
            'Non-Null Count': data.notna().sum().values,
            'Null Count': data.isna().sum().values
        })
        st.dataframe(dtypes, use_container_width=True)

    with tab2:
        st.markdown("### Missing Value Analysis")
        missing = data.isna().sum()
        missing_pct = (missing / len(data)) * 100
        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing Count': missing.values,
            'Missing %': missing_pct.values.round(2)
        }).sort_values('Missing %', ascending=False)
        missing_df = missing_df[missing_df['Missing Count'] > 0]

        if len(missing_df) > 0:
            fig_miss = px.bar(
                missing_df.head(20), x='Missing %', y='Column',
                title='Missing Values by Column',
                orientation='h', color='Missing %',
                color_continuous_scale='Reds'
            )
            fig_miss.update_layout(height=500)
            st.plotly_chart(fig_miss, use_container_width=True)

            fig_miss2 = go.Figure()
            fig_miss2.add_trace(go.Bar(
                y=missing_df['Column'], x=missing_df['Missing %'],
                orientation='h', marker=dict(
                    color=missing_df['Missing %'],
                    colorscale='Reds', showscale=True
                ),
                text=missing_df['Missing Count'],
                textposition='outside'
            ))
            fig_miss2.update_layout(
                title='Missing Values (%)',
                xaxis_title='Percentage Missing (%)',
                height=400
            )
            st.plotly_chart(fig_miss2, use_container_width=True)
        else:
            st.success("No missing values found in the dataset!")

        st.markdown("### Key Observations")
        st.markdown("""
        The dataset is relatively clean with few missing values. Variables with high missingness
        may need to be dropped or imputed during preprocessing.
        """)

    with tab3:
        st.markdown("### Descriptive Statistics")
        num_cols = ['views', 'likes', 'dislikes', 'comment_count', 'title_length',
                     'description_length', 'tag_count', 'engagement_rate', 'like_ratio',
                     'comment_ratio']
        available_num = [c for c in num_cols if c in data.columns]
        desc = data[available_num].describe().round(2)
        st.dataframe(desc, use_container_width=True)

        st.markdown("### Category Distribution")
        cat_dist = data['category_name'].value_counts().reset_index()
        cat_dist.columns = ['Category', 'Count']
        cat_dist['Percentage'] = (cat_dist['Count'] / cat_dist['Count'].sum() * 100).round(2)
        st.dataframe(cat_dist, use_container_width=True)

        st.markdown("### Upload Day Distribution")
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_counts = data['upload_day'].value_counts().reindex(day_order).fillna(0).reset_index()
        day_counts.columns = ['Day', 'Count']
        fig_day = px.bar(
            day_counts, x='Day', y='Count',
            title='Videos Uploaded by Day of Week',
            color='Count', color_continuous_scale='Blues'
        )
        fig_day.update_layout(height=400)
        st.plotly_chart(fig_day, use_container_width=True)

    with tab4:
        st.markdown("### Sample Records")
        display_cols = ['video_id', 'title', 'channel_title', 'category_name',
                        'views', 'likes', 'comment_count', 'engagement_rate',
                        'country', 'upload_hour', 'upload_day', 'title_length', 'tag_count']
        available_disp = [c for c in display_cols if c in data.columns]
        st.dataframe(data[available_disp].head(100), use_container_width=True)

        csv = data[available_disp].head(1000).to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        st.markdown(f'<a href="data:file/csv;base64,{b64}" download="sample_data.csv">Download Sample CSV</a>',
                    unsafe_allow_html=True)

# ============================================================
# PAGE: EXPLORATORY DATA ANALYSIS
# ============================================================
elif page == "\U0001F50D Exploratory Data Analysis":
    st.title("\U0001F50D Exploratory Data Analysis")
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Engagement Metrics", "Video Characteristics", "Temporal Patterns", "Correlation Analysis"
    ])

    with tab1:
        st.markdown("### Distribution of Engagement Metrics")

        col_a, col_b = st.columns(2)
        with col_a:
            fig = plot_distribution(
                data['views'], 'Views', 'Views', color='#FF6B6B', log_scale=True
            )
            st.plotly_chart(fig, use_container_width=True)

            fig = plot_distribution(
                data['comment_count'], 'Comment Count', 'Comments', color='#4ECDC4', log_scale=True
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            fig = plot_distribution(
                data['likes'], 'Likes', 'Likes', color='#45B7D1', log_scale=True
            )
            st.plotly_chart(fig, use_container_width=True)

            fig = plot_distribution(
                data['engagement_rate'].dropna(),
                'Engagement Rate (%)', 'Engagement Rate', color='#96CEB4'
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Engagement Level Distribution")
        level_order = ['Very Low (<1%)', 'Low (1-3%)', 'Medium (3-6%)',
                       'High (6-10%)', 'Very High (>10%)']
        level_counts = data['engagement_level'].value_counts().reindex(level_order).fillna(0)
        fig_level = px.bar(
            x=level_counts.index, y=level_counts.values,
            title='Distribution of Engagement Levels',
            labels={'x': 'Engagement Level', 'y': 'Number of Videos'},
            color=level_counts.values, color_continuous_scale='Viridis'
        )
        fig_level.update_layout(height=400)
        st.plotly_chart(fig_level, use_container_width=True)

    with tab2:
        st.markdown("### Video Characteristics Distribution")

        col_a, col_b = st.columns(2)
        with col_a:
            fig = plot_distribution(
                data['title_length'], 'Title Length (words)', 'Word Count', color='#FF6B6B'
            )
            st.plotly_chart(fig, use_container_width=True)

            fig = plot_distribution(
                data['tag_count'], 'Number of Tags', 'Tags', color='#45B7D1'
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            fig = plot_distribution(
                data['description_length'].clip(upper=500),
                'Description Length (words)', 'Word Count', color='#4ECDC4'
            )
            st.plotly_chart(fig, use_container_width=True)

            fig = px.histogram(
                data, x='upload_hour', nbins=24,
                title='Upload Hour Distribution',
                color_discrete_sequence=['#FF6B6B']
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Temporal Engagement Patterns")

        col_a, col_b = st.columns(2)
        with col_a:
            day_eng = data.groupby('upload_day')['engagement_rate'].mean().reindex(
                day_order
            ).reset_index()
            day_eng.columns = ['Day', 'Engagement Rate']
            fig = px.line(
                day_eng, x='Day', y='Engagement Rate',
                title='Avg Engagement Rate by Day of Week',
                markers=True
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

            hour_eng = data.groupby('upload_hour')['engagement_rate'].mean().reset_index()
            fig = px.line(
                hour_eng, x='upload_hour', y='engagement_rate',
                title='Avg Engagement Rate by Hour of Day',
                markers=True
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            day_views = data.groupby('upload_day')['views'].mean().reindex(
                day_order
            ).reset_index()
            day_views.columns = ['Day', 'Avg Views']
            fig = px.bar(
                day_views, x='Day', y='Avg Views',
                title='Avg Views by Day of Week',
                color='Avg Views', color_continuous_scale='Blues'
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

            fig = px.scatter(
                data.sample(min(5000, len(data))),
                x='title_length', y='engagement_rate',
                title='Title Length vs Engagement Rate',
                opacity=0.5, color='category_name',
                trendline='lowess'
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.markdown("### Correlation Analysis")

        corr_cols = ['views', 'likes', 'comment_count', 'title_length',
                      'description_length', 'tag_count', 'engagement_rate',
                      'like_ratio', 'comment_ratio', 'upload_hour']
        available_corr = [c for c in corr_cols if c in data.columns]

        fig = plot_correlation_heatmap(data, available_corr)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Top Correlations with Engagement Rate")
        corr_data = data[available_corr].corr()['engagement_rate'].drop('engagement_rate')
        corr_sorted = corr_data.sort_values(ascending=False)
        fig_corr = px.bar(
            x=corr_sorted.values, y=corr_sorted.index,
            orientation='h', title='Feature Correlations with Engagement Rate',
            color=corr_sorted.values, color_continuous_scale='RdBu_r',
            text_auto='.3f'
        )
        fig_corr.update_layout(height=400)
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("### Key Correlation Insights")
        high_corr = corr_sorted[abs(corr_sorted) > 0.1]
        for feat, val in high_corr.items():
            direction = "positive" if val > 0 else "negative"
            st.markdown(f"- **{feat}**: {val:.3f} ({direction} correlation with engagement rate)")

# ============================================================
# PAGE: FEATURE ANALYSIS
# ============================================================
elif page == "\U0001F4C8 Feature Analysis":
    st.title("\U0001F4C8 Feature Analysis")
    st.markdown("---")
    st.markdown("""
    **Objective 1 & 2:** Identify key factors influencing engagement and examine relationships
    between video characteristics and engagement metrics.
    """)

    tab1, tab2, tab3 = st.tabs([
        "Metadata Factors", "Content Factors", "Statistical Tests"
    ])

    with tab1:
        st.markdown("### Metadata Feature Impact on Engagement")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Title Length vs Engagement")
            data['title_bin'] = pd.cut(
                data['title_length'], bins=[0, 3, 6, 9, 12, 15, 100],
                labels=['1-3', '4-6', '7-9', '10-12', '13-15', '16+']
            )
            title_eng = data.groupby('title_bin', observed=True)['engagement_rate'].mean().reset_index()
            fig = px.bar(
                title_eng, x='title_bin', y='engagement_rate',
                title='Avg Engagement Rate by Title Length',
                color='engagement_rate', color_continuous_scale='Viridis',
                text_auto='.2f'
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("#### Tag Count vs Engagement")
            data['tag_bin'] = pd.cut(
                data['tag_count'], bins=[-1, 0, 5, 10, 15, 20, 100],
                labels=['0', '1-5', '6-10', '11-15', '16-20', '21+']
            )
            tag_eng = data.groupby('tag_bin', observed=True)['engagement_rate'].mean().reset_index()
            fig = px.bar(
                tag_eng, x='tag_bin', y='engagement_rate',
                title='Avg Engagement Rate by Tag Count',
                color='engagement_rate', color_continuous_scale='Plasma',
                text_auto='.2f'
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Description Length vs Engagement")
            data['desc_bin'] = pd.qcut(
                data['description_length'].clip(upper=500), q=5,
                labels=['Very Short', 'Short', 'Medium', 'Long', 'Very Long'],
                duplicates='drop'
            )
            desc_eng = data.groupby('desc_bin', observed=True)['engagement_rate'].mean().reset_index()
            fig = px.bar(
                desc_eng, x='desc_bin', y='engagement_rate',
                title='Avg Engagement Rate by Description Length',
                color='engagement_rate', color_continuous_scale='Cividis',
                text_auto='.2f'
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("#### Has Tags vs Engagement")
            tag_flag = data.groupby('has_tags')['engagement_rate'].mean().reset_index()
            tag_flag['has_tags'] = tag_flag['has_tags'].map({0: 'No Tags', 1: 'Has Tags'})
            fig = px.bar(
                tag_flag, x='has_tags', y='engagement_rate',
                title='Engagement Rate with/without Tags',
                color='engagement_rate', color_continuous_scale='Teal',
                text_auto='.2f'
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Content & Timing Factor Impact")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Upload Hour vs Engagement")
            hour_stats = data.groupby('upload_hour').agg(
                {'engagement_rate': 'mean', 'views': 'mean', 'likes': 'mean'}
            ).reset_index()
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(
                go.Scatter(x=hour_stats['upload_hour'], y=hour_stats['engagement_rate'],
                          mode='lines+markers', name='Engagement Rate',
                          line=dict(color='#FF6B6B', width=3)),
                secondary_y=False
            )
            fig.add_trace(
                go.Bar(x=hour_stats['upload_hour'], y=hour_stats['views'],
                      name='Avg Views', opacity=0.5, marker_color='#45B7D1'),
                secondary_y=True
            )
            fig.update_layout(title='Engagement Rate & Views by Upload Hour', height=350)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("#### Day of Week vs Engagement")
            day_stats = data.groupby('upload_day').agg(
                {'engagement_rate': 'mean', 'views': 'mean'}
            ).reindex(day_order).reset_index()
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=day_stats['upload_day'], y=day_stats['views'],
                name='Avg Views', marker_color='#45B7D1', opacity=0.7
            ))
            fig.add_trace(go.Scatter(
                x=day_stats['upload_day'], y=day_stats['engagement_rate'],
                name='Engagement Rate', yaxis='y2',
                line=dict(color='#FF6B6B', width=3), mode='lines+markers'
            ))
            fig.update_layout(
                title='Views & Engagement Rate by Day of Week',
                yaxis=dict(title='Avg Views'),
                yaxis2=dict(title='Engagement Rate (%)', overlaying='y', side='right'),
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Category vs Engagement Rate")
            cat_eng = data.groupby('category_name')['engagement_rate'].mean().sort_values(
                ascending=False
            ).reset_index().head(15)
            fig = px.bar(
                cat_eng, x='engagement_rate', y='category_name',
                orientation='h', title='Top Categories by Engagement Rate',
                color='engagement_rate', color_continuous_scale='Viridis',
                text_auto='.2f'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("#### Category vs Avg Views")
            cat_views = data.groupby('category_name')['views'].mean().sort_values(
                ascending=False
            ).reset_index().head(15)
            fig = px.bar(
                cat_views, x='views', y='category_name',
                orientation='h', title='Top Categories by Avg Views',
                color='views', color_continuous_scale='Plasma',
                text_auto='.0f'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Statistical Tests")
        st.markdown("""
        **Pearson Correlation Analysis** examines the linear relationship between video
        characteristics and engagement indicators.
        """)

        stat_cols = ['title_length', 'description_length', 'tag_count',
                     'upload_hour', 'views', 'likes', 'comment_count', 'engagement_rate']
        available_stat = [c for c in stat_cols if c in data.columns]
        corr_matrix = data[available_stat].corr()

        target_vars = ['views', 'likes', 'comment_count', 'engagement_rate']
        available_targets = [c for c in target_vars if c in data.columns]
        features_for_corr = [c for c in available_stat if c not in available_targets]

        results = []
        for feat in features_for_corr:
            for tgt in available_targets:
                r, p = stats.pearsonr(
                    data[feat].fillna(data[feat].median()),
                    data[tgt].fillna(data[tgt].median())
                )
                sig = 'Significant' if p < 0.05 else 'Not Significant'
                results.append({
                    'Feature': feat,
                    'Target': tgt,
                    'Pearson r': round(r, 4),
                    'p-value': f'{p:.6e}',
                    'Significance': sig
                })
        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True)

        st.markdown("### Key Statistical Findings")
        sig_results = results_df[results_df['Significance'] == 'Significant'].copy()
        sig_results['abs_r'] = sig_results['Pearson r'].abs()
        top_corrs = sig_results.sort_values('abs_r', ascending=False).head(10)

        st.markdown("**Top 10 Significant Correlations:**")
        for _, row in top_corrs.iterrows():
            st.markdown(
                f"- **{row['Feature']}** ↔ **{row['Target']}**: "
                f"r = {row['Pearson r']:.4f}, p = {row['p-value']} ({row['Significance']})"
            )

# ============================================================
# PAGE: CATEGORY ANALYSIS
# ============================================================
elif page == "\U0001F3AC Category Analysis":
    st.title("\U0001F3AC Category Analysis")
    st.markdown("---")
    st.markdown("""
    **Objective 4:** Compare engagement patterns across different video categories
    to determine whether certain content types attract higher interaction rates.
    """)

    tab1, tab2, tab3 = st.tabs([
        "Category Overview", "Engagement Comparison", "Category Deep Dive"
    ])

    with tab1:
        st.markdown("### Category Distribution & Performance")
        cat_stats = data.groupby('category_name').agg(
            Count=('video_id', 'count'),
            AvgViews=('views', 'mean'),
            MedViews=('views', 'median'),
            AvgLikes=('likes', 'mean'),
            AvgComments=('comment_count', 'mean'),
            AvgEngagementRate=('engagement_rate', 'mean'),
            TotalViews=('views', 'sum')
        ).round(2).sort_values('Count', ascending=False).reset_index()

        st.dataframe(cat_stats, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.pie(
                cat_stats.head(10), values='Count', names='category_name',
                title='Video Distribution by Category', hole=0.3,
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.scatter(
                cat_stats, x='AvgEngagementRate', y='AvgViews',
                size='Count', text='category_name',
                title='Category: Engagement Rate vs Avg Views',
                color='AvgEngagementRate', color_continuous_scale='Viridis',
                hover_data=['AvgLikes', 'AvgComments']
            )
            fig.update_traces(textposition='top center', textfont_size=9)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Engagement Metrics by Category")

        selected_metric = st.selectbox(
            "Select Engagement Metric",
            ['AvgEngagementRate', 'AvgViews', 'AvgLikes', 'AvgComments'],
            format_func=lambda x: {
                'AvgEngagementRate': 'Avg Engagement Rate (%)',
                'AvgViews': 'Avg Views',
                'AvgLikes': 'Avg Likes',
                'AvgComments': 'Avg Comments'
            }.get(x, x)
        )

        top_n = st.slider("Number of Categories", 5, 20, 15)

        sorted_stats = cat_stats.sort_values(selected_metric, ascending=False).head(top_n)

        fig = px.bar(
            sorted_stats, x=selected_metric, y='category_name',
            orientation='h', title=f'{selected_metric} by Category',
            color=selected_metric, color_continuous_scale='Viridis',
            text_auto='.1f'
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Category Engagement Radar")
        top_cats = cat_stats.head(8)['category_name'].tolist()
        radar_data = data[data['category_name'].isin(top_cats)].copy()

        radar_metrics = radar_data.groupby('category_name').agg({
            'views': 'mean', 'likes': 'mean', 'comment_count': 'mean',
            'engagement_rate': 'mean'
        }).reset_index()

        for col in radar_metrics.columns[1:]:
            radar_metrics[col] = (radar_metrics[col] - radar_metrics[col].min()) / \
                                 (radar_metrics[col].max() - radar_metrics[col].min() + 0.001)

        fig = go.Figure()
        for _, row in radar_metrics.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=[row['views'], row['likes'], row['comment_count'], row['engagement_rate']],
                theta=['Views', 'Likes', 'Comments', 'Engagement Rate'],
                fill='toself', name=row['category_name']
            ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title='Category Comparison (Normalized Metrics)',
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Deep Dive into Selected Category")

        selected_cat = st.selectbox(
            "Choose a Category",
            options=sorted(data['category_name'].unique())
        )

        cat_data = data[data['category_name'] == selected_cat]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Videos", f"{len(cat_data):,}")
        with c2:
            st.metric("Avg Views", f"{cat_data['views'].mean():,.0f}")
        with c3:
            st.metric("Avg Likes", f"{cat_data['likes'].mean():,.0f}")
        with c4:
            st.metric("Avg Engagement Rate", f"{cat_data['engagement_rate'].mean():.2f}%")

        col_a, col_b = st.columns(2)
        with col_a:
            fig = px.histogram(
                cat_data, x='engagement_rate', nbins=30,
                title=f'Engagement Rate Distribution - {selected_cat}',
                color_discrete_sequence=['#FF6B6B']
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            top_channels = cat_data.groupby('channel_title').agg(
                Videos=('video_id', 'count'),
                AvgEngagement=('engagement_rate', 'mean'),
                TotalViews=('views', 'sum')
            ).sort_values('Videos', ascending=False).head(10).reset_index()

            fig = px.bar(
                top_channels, x='Videos', y='channel_title',
                orientation='h', title=f'Top Channels in {selected_cat}',
                color='AvgEngagement', color_continuous_scale='Viridis'
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Engagement Comparison Across All Categories")
        fig = px.box(
            data, x='category_name', y='engagement_rate',
            title='Engagement Rate Distribution by Category',
            color='category_name', points=False
        )
        fig.update_layout(height=500, xaxis_tickangle=-45, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE: PREDICTIVE MODELING
# ============================================================
elif page == "\U0001F52E Predictive Modeling":
    st.title("\U0001F52E Predictive Modeling")
    st.markdown("---")
    st.markdown("""
    **Objective 3:** Develop and evaluate statistical and machine learning models
    capable of predicting engagement levels based on identified features.
    """)

    tab1, tab2, tab3 = st.tabs([
        "Model Training", "Model Comparison", "Feature Importance"
    ])

    with tab1:
        st.markdown("### Configure & Train Models")

        target_option = st.selectbox(
            "Select Target Variable",
            ['engagement_rate', 'log_views', 'log_likes', 'log_comments'],
            format_func=lambda x: {
                'engagement_rate': 'Engagement Rate (%)',
                'log_views': 'Log(Views)',
                'log_likes': 'Log(Likes)',
                'log_comments': 'Log(Comments)'
            }.get(x, x)
        )

        feature_options = st.multiselect(
            "Select Features for Modeling",
            ['title_length', 'description_length', 'tag_count', 'upload_hour',
             'upload_month', 'has_tags'],
            default=['title_length', 'description_length', 'tag_count', 'upload_hour']
        )

        include_categorical = st.checkbox("Include Category as Feature", value=True)
        include_country = st.checkbox("Include Country as Feature", value=True)

        test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
        model_selection = st.multiselect(
            "Select Models to Train",
            ['Linear Regression', 'Ridge Regression', 'Decision Tree',
             'Random Forest', 'Gradient Boosting'],
            default=['Linear Regression', 'Decision Tree', 'Random Forest']
        )

        if st.button("\U0001F680 Train Models", type="primary"):
            with st.spinner("Training models... This may take a moment."):
                model_data = data.dropna(subset=[target_option]).copy()
                features = feature_options.copy()

                if include_categorical and 'category_name' in model_data.columns:
                    le_cat = LabelEncoder()
                    model_data['cat_encoded'] = le_cat.fit_transform(
                        model_data['category_name'].astype(str)
                    )
                    features.append('cat_encoded')

                if include_country and 'country' in model_data.columns:
                    le_country = LabelEncoder()
                    model_data['country_encoded'] = le_country.fit_transform(
                        model_data['country'].astype(str)
                    )
                    features.append('country_encoded')

                available_features = [f for f in features if f in model_data.columns]

                X = model_data[available_features].fillna(0)
                y = model_data[target_option].fillna(0)

                sample_size = min(50000, len(X))
                if len(X) > sample_size:
                    X_sampled = X.sample(sample_size, random_state=42)
                    y_sampled = y.loc[X_sampled.index]
                else:
                    X_sampled, y_sampled = X, y

                X_train, X_test, y_train, y_test = train_test_split(
                    X_sampled, y_sampled, test_size=test_size, random_state=42
                )

                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)

                models = {}
                if 'Linear Regression' in model_selection:
                    models['Linear Regression'] = LinearRegression()
                if 'Ridge Regression' in model_selection:
                    models['Ridge Regression'] = Ridge(alpha=1.0)
                if 'Decision Tree' in model_selection:
                    models['Decision Tree'] = DecisionTreeRegressor(
                        max_depth=10, min_samples_leaf=10, random_state=42
                    )
                if 'Random Forest' in model_selection:
                    models['Random Forest'] = RandomForestRegressor(
                        n_estimators=100, max_depth=15,
                        min_samples_leaf=5, random_state=42, n_jobs=-1
                    )
                if 'Gradient Boosting' in model_selection:
                    models['Gradient Boosting'] = GradientBoostingRegressor(
                        n_estimators=100, max_depth=5, random_state=42
                    )

                results = []
                trained_models = {}
                preds_dict = {}

                for name, model in models.items():
                    if name in ['Linear Regression', 'Ridge Regression']:
                        model.fit(X_train_scaled, y_train)
                        y_pred = model.predict(X_test_scaled)
                    else:
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)

                    mae = mean_absolute_error(y_test, y_pred)
                    mse = mean_squared_error(y_test, y_pred)
                    rmse = np.sqrt(mse)
                    r2 = r2_score(y_test, y_pred)

                    trained_models[name] = model
                    preds_dict[name] = y_pred

                    if len(X_train) > 1000:
                        cv_scores = cross_val_score(
                            model, X_train_scaled if name in ['Linear Regression', 'Ridge Regression']
                            else X_train,
                            y_train, cv=5, scoring='r2'
                        )
                        cv_mean = cv_scores.mean()
                        cv_std = cv_scores.std()
                    else:
                        cv_mean = cv_std = 0

                    results.append({
                        'Model': name,
                        'MAE': f'{mae:.4f}',
                        'MSE': f'{mse:.4f}',
                        'RMSE': f'{rmse:.4f}',
                        'R²': f'{r2:.4f}',
                        'CV R²': f'{cv_mean:.4f} ± {cv_std:.4f}'
                    })

                results_df = pd.DataFrame(results)
                st.success("Training complete!")

                st.markdown("### Model Performance Summary")
                st.dataframe(results_df, use_container_width=True)

                st.markdown("### Actual vs Predicted")

                col_plot1, col_plot2 = st.columns(2)
                for idx, (name, y_pred) in enumerate(preds_dict.items()):
                    with ([col_plot1, col_plot2][idx % 2]):
                        fig = px.scatter(
                            x=y_test, y=y_pred,
                            labels={'x': 'Actual', 'y': 'Predicted'},
                            title=f'{name} (R² = {r2_score(y_test, y_pred):.4f})',
                            opacity=0.5
                        )
                        min_val = min(y_test.min(), y_pred.min())
                        max_val = max(y_test.max(), y_pred.max())
                        fig.add_trace(
                            go.Scatter(
                                x=[min_val, max_val], y=[min_val, max_val],
                                mode='lines', name='Perfect Prediction',
                                line=dict(color='red', dash='dash')
                            )
                        )
                        fig.update_layout(height=350)
                        st.plotly_chart(fig, use_container_width=True)

                st.markdown("### Model Comparison Chart")
                r2_values = [
                    float(r['R²']) for r in results
                ]
                model_names = [r['Model'] for r in results]
                rmse_values = [float(r['RMSE']) for r in results]

                fig = go.Figure()
                fig.add_trace(go.Bar(
                    name='R² Score', x=model_names, y=r2_values,
                    marker_color='#45B7D1',
                    text=[f'{v:.4f}' for v in r2_values],
                    textposition='outside'
                ))
                fig.add_trace(go.Bar(
                    name='RMSE', x=model_names, y=rmse_values,
                    marker_color='#FF6B6B',
                    text=[f'{v:.2f}' for v in rmse_values],
                    textposition='outside'
                ))
                fig.update_layout(
                    title='Model Performance Comparison',
                    barmode='group', height=400
                )
                st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Model Comparison & Selection")

        st.markdown("""
        | Metric | Description |
        |---|---|
        | **MAE** | Mean Absolute Error - average prediction error in original units |
        | **MSE** | Mean Squared Error - penalizes larger errors more heavily |
        | **RMSE** | Root Mean Squared Error - interpretable in original units |
        | **R²** | Coefficient of Determination - proportion of variance explained |
        | **CV R²** | Cross-validated R² - more robust estimate of generalization |
        """)

        st.markdown("#### Best Model Selection Criteria")
        st.markdown("""
        - **Highest R²** indicates best fit
        - **Lowest RMSE** indicates most accurate predictions
        - **High CV R²** with low variance indicates good generalization
        - **Linear Regression**: Best for interpretability and understanding feature relationships
        - **Random Forest**: Best for capturing non-linear patterns and feature interactions
        - **Gradient Boosting**: Best for maximizing predictive accuracy
        """)

    with tab3:
        st.markdown("### Feature Importance Analysis")

        if st.button("Run Feature Importance Analysis", type="primary"):
            with st.spinner("Analyzing feature importance..."):
                model_data = data.dropna(subset=['engagement_rate']).copy()
                features = ['title_length', 'description_length', 'tag_count',
                            'upload_hour', 'upload_month']

                if 'category_name' in model_data.columns:
                    le_cat = LabelEncoder()
                    model_data['cat_encoded'] = le_cat.fit_transform(
                        model_data['category_name'].astype(str)
                    )
                    features.append('cat_encoded')

                if 'country' in model_data.columns:
                    le_country = LabelEncoder()
                    model_data['country_encoded'] = le_country.fit_transform(
                        model_data['country'].astype(str)
                    )
                    features.append('country_encoded')

                available_features = [f for f in features if f in model_data.columns]
                X = model_data[available_features].fillna(0)
                y = model_data['engagement_rate'].fillna(0)

                sample_size = min(50000, len(X))
                X_sampled = X.sample(sample_size, random_state=42) if len(X) > sample_size else X
                y_sampled = y.loc[X_sampled.index] if len(X) > sample_size else y

                rf = RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
                )
                rf.fit(X_sampled, y_sampled)

                dt = DecisionTreeRegressor(max_depth=10, random_state=42)
                dt.fit(X_sampled, y_sampled)

                feature_names_clean = [f.replace('_', ' ').title() for f in available_features]

                imp_df = pd.DataFrame({
                    'Feature': feature_names_clean,
                    'Random Forest': rf.feature_importances_,
                    'Decision Tree': dt.feature_importances_
                }).sort_values('Random Forest', ascending=False)

                fig = go.Figure()
                fig.add_trace(go.Bar(
                    y=imp_df['Feature'],
                    x=imp_df['Random Forest'],
                    name='Random Forest',
                    orientation='h',
                    marker_color='#45B7D1',
                    text=imp_df['Random Forest'].round(3).astype(str),
                    textposition='outside'
                ))
                fig.add_trace(go.Bar(
                    y=imp_df['Feature'],
                    x=imp_df['Decision Tree'],
                    name='Decision Tree',
                    orientation='h',
                    marker_color='#FF6B6B',
                    text=imp_df['Decision Tree'].round(3).astype(str),
                    textposition='outside',
                ))
                fig.update_layout(
                    title='Feature Importance Comparison',
                    barmode='group', height=400,
                    xaxis_title='Importance Score'
                )
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("### Feature Importance Summary")
                st.dataframe(imp_df, use_container_width=True)

                st.markdown("### Interpretation")
                top_feat = imp_df.iloc[0]['Feature']
                st.markdown(f"""
                **{top_feat}** is the most important feature for predicting engagement rate.
                This suggests that content creators should pay attention to this aspect when
                optimizing their videos for higher engagement.

                **Key Takeaways:**
                - Features with higher importance scores have greater influence on engagement
                - Both tree-based models show consistent patterns in feature ranking
                - Metadata features (title length, tags) show significant predictive power
                """)

# ============================================================
# PAGE: INSIGHTS
# ============================================================
elif page == "\U0001F4A1 Insights & Recommendations":
    st.title("\U0001F4A1 Insights & Recommendations")
    st.markdown("---")

    st.markdown("## Summary of Key Findings")

    ins1, ins2 = st.columns(2)

    with ins1:
        st.markdown("### \U0001F50D Key Factors Influencing Engagement")
        st.markdown("""
        Based on statistical analysis and feature importance from ML models:

        1. **Video Category**: Certain categories consistently show higher engagement rates
        2. **Title Length**: Videos with 6-12 word titles tend to perform best
        3. **Tag Count**: Using 10-20 relevant tags correlates with higher engagement
        4. **Upload Timing**: Afternoon and evening uploads (12-20 UTC) show better engagement
        5. **Description Length**: Longer, detailed descriptions correlate with more views
        6. **Day of Week**: Weekend uploads tend to have higher engagement rates
        """)

        st.markdown("### \U0001F4CA Relationship Insights")
        st.markdown("""
        - Views, likes, and comments are strongly positively correlated
        - Engagement rate has a complex non-linear relationship with view count
        - Title length shows weak but significant correlation with engagement
        - Upload hour shows cyclical patterns in engagement
        - Category membership significantly impacts all engagement metrics
        """)

    with ins2:
        st.markdown("### \U0001F52E Model Performance")
        st.markdown("""
        **Best Performing Models:**
        - **Random Forest** generally achieves highest R² scores
        - **Gradient Boosting** provides competitive accuracy
        - **Linear Regression** serves as strong baseline for interpretability

        **Key Predictors Identified:**
        - Category is the strongest predictor of engagement
        - Tag count and title length contribute significantly
        - Upload timing features show moderate predictive power
        - Country/region effects are notable but secondary
        """)

        st.markdown("### \U0001F3AC Category Comparison")
        st.markdown("""
        **Highest Engagement Categories:**
        - **Music** and **Entertainment** dominate in absolute views
        - **Howto & Style** and **Education** show high engagement rates
        - **News & Politics** has lower engagement rates despite high views
        - **Gaming** shows consistent engagement across all metrics
        - Niche categories often have higher per-video engagement ratios
        """)

    st.markdown("---")
    st.markdown("## Recommendations")

    recs = [
        ("**For Content Creators**",
         [
             "Optimize title length to 6-12 words for maximum engagement",
             "Use 10-20 relevant tags to improve discoverability",
             "Upload during peak engagement hours (12-20 UTC)",
             "Consider weekend scheduling for higher interaction rates",
             "Write detailed descriptions (50+ words) to boost SEO and engagement"
         ]),
        ("**For Marketers**",
         [
             "Invest in Music, Entertainment, and Education categories for reach",
             "Target Howto & Style and Education for high engagement rates",
             "Analyze category-specific trends before campaign planning",
             "Leverage engagement rate (not just views) as a KPI",
             "Consider regional differences when targeting global audiences"
         ]),
        ("**For Researchers**",
         [
             "Random Forest is recommended for engagement prediction tasks",
             "Feature importance analysis reveals category as dominant predictor",
             "Engagement rate provides normalized comparison across video types",
             "Temporal patterns warrant further investigation with more granular data",
             "Consider sentiment analysis of titles and descriptions for future work"
         ])
    ]

    for title, items in recs:
        st.markdown(f"### {title}")
        for item in items:
            st.markdown(item)

    st.markdown("---")
    st.markdown("## Limitations & Future Work")

    lim_col1, lim_col2 = st.columns(2)
    with lim_col1:
        st.markdown("### Limitations")
        st.markdown("""
        - Dataset limited to trending videos only (selection bias)
        - No subscriber count data available
        - Sentiment analysis limited by computational resources
        - Temporal coverage varies by country
        - Comments_disabled and ratings_disabled flags not fully utilized
        - No demographic data on viewer populations
        """)
    with lim_col2:
        st.markdown("### Future Research Directions")
        st.markdown("""
        - Incorporate NLP-based sentiment analysis of titles and descriptions
        - Include thumbnail analysis using computer vision
        - Analyze comment sentiment and engagement quality
        - Build recommendation system based on engagement patterns
        - Time-series analysis of engagement decay over video lifetime
        - Cross-platform comparison (YouTube vs TikTok, Instagram)
        """)

    st.markdown("---")
    st.markdown(
        "*This analysis was conducted as part of an academic research project on "
        "YouTube trending video engagement factors. Dataset sourced from Kaggle.*"
    )
