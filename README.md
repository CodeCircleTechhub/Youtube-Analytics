# An Analytical Study of YouTube Trending Videos

## Identifying Factors Influencing User Engagement

A data-driven research application that analyzes YouTube trending videos using statistical analysis and machine learning to identify what drives user engagement.

## Project Overview

This project investigates the factors influencing user engagement in YouTube trending videos by examining metadata, content characteristics, and channel-related attributes. Using a dataset of trending videos from 10 countries, we apply descriptive statistics, correlation analysis, and predictive modeling to understand what drives views, likes, comments, and overall engagement rates.

**Dataset:** YouTube Trending Videos (Kaggle) — 10 countries  
**Techniques:** Statistical analysis, Linear Regression, Decision Tree, Random Forest, Gradient Boosting  
**Tech Stack:** Python, Streamlit, Pandas, Scikit-learn, Plotly

## Research Objectives

1. **Identify Key Factors** — Determine metadata, content, and channel-related factors influencing user engagement
2. **Examine Relationships** — Analyze correlations between video characteristics (title length, duration, category, tags, upload timing) and engagement metrics (views, likes, comments, engagement rate)
3. **Predict Engagement** — Develop and evaluate ML models (Linear Regression, Decision Tree, Random Forest) for predicting engagement levels
4. **Compare Categories** — Analyze engagement patterns across different video categories

## Application Features

| Module | Description |
|--------|-------------|
| **Home** | Project overview, objectives, methodology, dataset statistics |
| **Data Overview** | Dataset summary, missing values analysis, descriptive statistics, sample data |
| **Exploratory Data Analysis** | Distribution analysis of engagement metrics, temporal patterns, correlation analysis |
| **Feature Analysis** | Impact of metadata/content factors on engagement, statistical significance testing |
| **Category Analysis** | Category-wise engagement comparison, radar charts, deep-dive into specific categories |
| **Predictive Modeling** | Train and compare multiple ML models, feature importance analysis, model evaluation |
| **Insights** | Key findings, recommendations for creators/marketers/researchers, limitations and future work |

## Dataset

The dataset used is the [YouTube Trending Video Dataset](https://www.kaggle.com/datasets/datasnaek/youtube-new) from Kaggle, containing trending YouTube videos from:

- Canada (CA)
- Germany (DE)
- France (FR)
- Great Britain (GB)
- India (IN)
- Japan (JP)
- South Korea (KR)
- Mexico (MX)
- Russia (RU)
- United States (US)

### Variables

| Variable | Type | Description |
|----------|------|-------------|
| video_id | ID | Unique video identifier |
| title | Text | Video title |
| channel_title | Text | YouTube channel name |
| category_id | Categorical | Numeric category ID |
| publish_time | DateTime | Upload timestamp |
| tags | Text | Video tags (pipe-separated) |
| views | Numeric | Total view count |
| likes | Numeric | Total like count |
| dislikes | Numeric | Total dislike count |
| comment_count | Numeric | Total comment count |
| description | Text | Video description |

### Engineered Features

| Feature | Description |
|---------|-------------|
| title_length | Number of words in title |
| description_length | Number of words in description |
| tag_count | Number of tags assigned |
| upload_hour | Hour of publication (0-23) |
| upload_day | Day of week |
| upload_month | Month of publication |
| engagement_rate | (Likes + Comments) / Views × 100 |
| engagement_level | Categorized engagement rate level |

## Installation

### Prerequisites

- Python 3.9+
- pip

### Setup

```bash
# Clone or navigate to the project directory
cd Youtube_Analytics

# Install required packages
pip install -r requirements.txt
```

## Usage

```bash
# Launch the Streamlit application
streamlit run app.py
```

The application will open in your default web browser. Use the sidebar to navigate between different analysis modules.

### Filters

- **Countries** — Select which countries to include in the analysis
- **Min/Max Views** — Filter by view count range

## Methodology

### Research Design

- **Quantitative Research** — Systematic analysis of numerical engagement data
- **Descriptive Design** — Summarize dataset characteristics and distributions
- **Correlational Design** — Examine relationships between video features and engagement
- **Predictive Design** — Develop ML models for engagement prediction

### Data Preprocessing

1. **Cleaning** — Remove duplicates, handle missing values, drop irrelevant columns
2. **Transformation** — Convert datetime features, encode categorical variables
3. **Feature Engineering** — Create title length, tag count, description length, engagement rate
4. **Normalization** — Scale numerical features for model compatibility

### Machine Learning Models

| Model | Purpose |
|-------|---------|
| Linear Regression | Baseline model for interpretable relationships |
| Ridge Regression | Regularized linear model for improved generalization |
| Decision Tree | Non-linear model capturing feature interactions |
| Random Forest | Ensemble method for robust predictions |
| Gradient Boosting | Sequential ensemble for high accuracy |

### Evaluation Metrics

- **MAE** — Mean Absolute Error
- **MSE** — Mean Squared Error
- **RMSE** — Root Mean Squared Error
- **R²** — Coefficient of Determination

## Results Summary

### Key Findings

1. **Video Category** is the strongest predictor of engagement — Music and Entertainment dominate in views, while Howto & Style and Education show higher engagement rates
2. **Title Length** of 6–12 words correlates with optimal engagement
3. **10–20 tags** significantly improve discoverability and engagement
4. **Upload timing** matters — afternoons/evenings (12–20 UTC) and weekends show higher interaction
5. **Random Forest** generally achieves the best predictive performance (highest R²)

## Project Structure

```
Youtube_Analytics/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
├── CAvideos.csv           # Canada trending videos
├── DEvideos.csv           # Germany trending videos
├── FRvideos.csv           # France trending videos
├── GBvideos.csv           # Great Britain trending videos
├── INvideos.csv           # India trending videos
├── JPvideos.csv           # Japan trending videos
├── KRvideos.csv           # South Korea trending videos
├── MXvideos.csv           # Mexico trending videos
├── RUvideos.csv           # Russia trending videos
├── USvideos.csv           # United States trending videos
├── CA_category_id.json    # Canada category mapping
├── DE_category_id.json    # Germany category mapping
├── FR_category_id.json    # France category mapping
├── GB_category_id.json    # Great Britain category mapping
├── IN_category_id.json    # India category mapping
├── JP_category_id.json    # Japan category mapping
├── KR_category_id.json    # South Korea category mapping
├── MX_category_id.json    # Mexico category mapping
├── RU_category_id.json    # Russia category mapping
└── US_category_id.json    # United States category mapping
```

## Ethical Considerations

- All data sourced from publicly available YouTube data via the official API
- No private or sensitive user information is accessed
- Results reported objectively with proper attribution to data sources
- Analysis conducted responsibly with attention to fairness and interpretability

## References

1. YouTube Trending Video Dataset — Kaggle. https://www.kaggle.com/datasets/datasnaek/youtube-new
2. YouTube Data API v3 — Google Developers. https://developers.google.com/youtube/v3

## License

This project is for academic and research purposes.

---

*Developed as part of a research study on YouTube trending video engagement factors.*
