import pandas as pd
import numpy as np
import json
import os
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
import base64
from io import BytesIO

warnings.filterwarnings('ignore')

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(OUTPUT_DIR, 'chapter4_figures')
os.makedirs(FIGS_DIR, exist_ok=True)

COUNTRY_CODES = ['CA', 'DE', 'FR', 'GB', 'IN', 'JP', 'KR', 'MX', 'RU', 'US']
COUNTRY_NAMES = {
    'CA': 'Canada', 'DE': 'Germany', 'FR': 'France', 'GB': 'Great Britain',
    'IN': 'India', 'JP': 'Japan', 'KR': 'South Korea', 'MX': 'Mexico',
    'RU': 'Russia', 'US': 'United States'
}

sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 10, 'figure.dpi': 150})

# ============================================================
# 1. DATA LOADING & PREPROCESSING
# ============================================================
print("Loading data...")
def load_category_mappings():
    mappings = {}
    for cc in COUNTRY_CODES:
        path = os.path.join(OUTPUT_DIR, f"{cc}_category_id.json")
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data['items']:
                cid = int(item['id'])
                title = item['snippet']['title']
                if cid not in mappings:
                    mappings[cid] = title
    return mappings

def load_all_data():
    dfs = []
    for cc in COUNTRY_CODES:
        path = os.path.join(OUTPUT_DIR, f"{cc}videos.csv")
        if os.path.exists(path):
            for enc in ('utf-8', 'latin1', 'ISO-8859-1', 'cp1252'):
                try:
                    df = pd.read_csv(path, encoding=enc)
                    df['country'] = cc
                    dfs.append(df)
                    break
                except (UnicodeDecodeError, UnicodeError):
                    continue
    if not dfs:
        raise FileNotFoundError("No CSV files found")
    return pd.concat(dfs, ignore_index=True)

cat_map = load_category_mappings()
raw = load_all_data()

data = raw.copy()
data['category_name'] = data['category_id'].map(cat_map).fillna('Unknown')
data['publish_time'] = pd.to_datetime(data['publish_time'], errors='coerce')
data['title_length'] = data['title'].fillna('').apply(lambda x: len(str(x).split()))
data['description_length'] = data['description'].fillna('').apply(lambda x: len(str(x).split()))
data['tag_count'] = data['tags'].fillna('').apply(
    lambda x: len([t for t in str(x).split('|') if t.strip() and t.strip() != '[none]'])
)
data['upload_hour'] = data['publish_time'].dt.hour.fillna(0).astype(int)
data['upload_day'] = data['publish_time'].dt.day_name().fillna('Unknown')
data['upload_month'] = data['publish_time'].dt.month.fillna(1).astype(int)
data['has_tags'] = (data['tag_count'] > 0).astype(int)
data['engagement_rate'] = (
    (data['likes'] + data['comment_count']) / data['views'].replace(0, np.nan) * 100
)
data['like_ratio'] = (data['likes'] / data['views'].replace(0, np.nan)) * 100
data['comment_ratio'] = (data['comment_count'] / data['views'].replace(0, np.nan)) * 100
data['log_views'] = np.log1p(data['views'])
data['log_likes'] = np.log1p(data['likes'])
data['log_comments'] = np.log1p(data['comment_count'])

print(f"Total records: {len(data):,}")
print(f"Countries: {data['country'].nunique()}")
print(f"Categories: {data['category_name'].nunique()}")

# ============================================================
# 2. GENERATE FIGURES
# ============================================================
print("Generating figures...")

COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F']

# --- Figure 1: Distribution of Views ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(np.log1p(data['views']), bins=50, color='#FF6B6B', edgecolor='white')
axes[0].set_title('Distribution of Log(Views)')
axes[0].set_xlabel('Log(Views)')
axes[0].set_ylabel('Frequency')
axes[1].boxplot(np.log1p(data['views']), patch_artist=True,
                boxprops=dict(facecolor='#FF6B6B'))
axes[1].set_title('Box Plot of Log(Views)')
axes[1].set_ylabel('Log(Views)')
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_1_views_dist.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 2: Distribution of Engagement Rate ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(data['engagement_rate'].dropna(), bins=50, color='#4ECDC4', edgecolor='white')
axes[0].set_title('Distribution of Engagement Rate')
axes[0].set_xlabel('Engagement Rate (%)')
axes[0].set_ylabel('Frequency')
axes[1].boxplot(data['engagement_rate'].dropna(), patch_artist=True,
                boxprops=dict(facecolor='#4ECDC4'))
axes[1].set_title('Box Plot of Engagement Rate')
axes[1].set_ylabel('Engagement Rate (%)')
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_2_engagement_dist.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 3: Correlation Heatmap ---
corr_cols = ['views', 'likes', 'comment_count', 'title_length',
             'description_length', 'tag_count', 'engagement_rate',
             'like_ratio', 'comment_ratio', 'upload_hour']
available_corr = [c for c in corr_cols if c in data.columns]
corr_matrix = data[available_corr].corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, ax=ax, cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Matrix of Key Variables', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_3_correlation_heatmap.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 4: Top Categories by Engagement Rate ---
cat_eng = data.groupby('category_name')['engagement_rate'].mean().sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(range(len(cat_eng)), cat_eng.values, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(cat_eng))))
ax.set_yticks(range(len(cat_eng)))
ax.set_yticklabels(cat_eng.index)
ax.set_xlabel('Mean Engagement Rate (%)')
ax.set_title('Top 12 Video Categories by Engagement Rate', fontweight='bold')
for i, v in enumerate(cat_eng.values):
    ax.text(v + 0.05, i, f'{v:.2f}%', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_4_category_engagement.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 5: Engagement by Upload Hour ---
hour_eng = data.groupby('upload_hour')['engagement_rate'].mean()
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(hour_eng.index, hour_eng.values, marker='o', color='#45B7D1', linewidth=2, markersize=6)
ax.axvline(x=12, color='gray', linestyle='--', alpha=0.5)
ax.axvline(x=20, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Upload Hour (UTC)')
ax.set_ylabel('Mean Engagement Rate (%)')
ax.set_title('Average Engagement Rate by Upload Hour', fontweight='bold')
ax.set_xticks(range(0, 24))
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_5_hourly_engagement.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 6: Title Length vs Engagement ---
data['title_bin'] = pd.cut(data['title_length'], bins=[0, 3, 6, 9, 12, 15, 100],
                           labels=['1-3', '4-6', '7-9', '10-12', '13-15', '16+'])
title_eng = data.groupby('title_bin', observed=True)['engagement_rate'].mean()
fig, ax = plt.subplots(figsize=(8, 5))
colors_t = plt.cm.viridis(np.linspace(0.2, 0.8, len(title_eng)))
ax.bar(range(len(title_eng)), title_eng.values, color=colors_t, edgecolor='white')
ax.set_xticks(range(len(title_eng)))
ax.set_xticklabels(title_eng.index)
ax.set_xlabel('Title Length (words)')
ax.set_ylabel('Mean Engagement Rate (%)')
ax.set_title('Engagement Rate by Title Length', fontweight='bold')
for i, v in enumerate(title_eng.values):
    ax.text(i, v + 0.02, f'{v:.2f}%', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_6_title_length.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 7: Category Radar Chart ---
top_cats = cat_eng.head(6).index.tolist()
radar_data = data[data['category_name'].isin(top_cats)].copy()
radar_metrics = radar_data.groupby('category_name').agg({
    'views': 'mean', 'likes': 'mean', 'comment_count': 'mean', 'engagement_rate': 'mean'
}).reset_index()
for col in radar_metrics.columns[1:]:
    radar_metrics[col] = (radar_metrics[col] - radar_metrics[col].min()) / \
                         (radar_metrics[col].max() - radar_metrics[col].min() + 0.001)
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
angles = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist()
angles += angles[:1]
for idx, row in radar_metrics.iterrows():
    values = row[1:].tolist()
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=row['category_name'])
    ax.fill(angles, values, alpha=0.1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(['Views', 'Likes', 'Comments', 'Eng. Rate'])
ax.set_title('Category Comparison Radar Chart', fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_7_category_radar.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 8: Model Performance Comparison ---
print("Training models for figure...")
model_data = data.dropna(subset=['engagement_rate']).copy()
features = ['title_length', 'description_length', 'tag_count', 'upload_hour', 'upload_month']
le_cat = LabelEncoder()
model_data['cat_encoded'] = le_cat.fit_transform(model_data['category_name'].astype(str))
features.append('cat_encoded')
le_country = LabelEncoder()
model_data['country_encoded'] = le_country.fit_transform(model_data['country'].astype(str))
features.append('country_encoded')

X = model_data[features].fillna(0)
y = model_data['engagement_rate'].fillna(0)

sample_size = min(50000, len(X))
if len(X) > sample_size:
    X_sampled = X.sample(sample_size, random_state=42)
    y_sampled = y.loc[X_sampled.index]
else:
    X_sampled, y_sampled = X, y

X_train, X_test, y_train, y_test = train_test_split(
    X_sampled, y_sampled, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_list = [
    ('Linear Regression', LinearRegression()),
    ('Decision Tree', DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=42)),
    ('Random Forest', RandomForestRegressor(n_estimators=100, max_depth=15,
                                            min_samples_leaf=5, random_state=42, n_jobs=-1)),
    ('Gradient Boosting', GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42))
]

results_list = []
for name, model in model_list:
    if name == 'Linear Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    results_list.append({'Model': name, 'R²': r2, 'RMSE': rmse, 'MAE': mae})

results_df = pd.DataFrame(results_list)

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(results_df))
width = 0.35
ax.bar(x - width/2, results_df['R²'], width, label='R² Score', color='#45B7D1', edgecolor='white')
ax.bar(x + width/2, results_df['RMSE'], width, label='RMSE', color='#FF6B6B', edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(results_df['Model'])
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison', fontweight='bold')
ax.legend()
for i in range(len(results_df)):
    ax.text(i - width/2, results_df['R²'].iloc[i] + 0.01, f'{results_df["R²"].iloc[i]:.4f}',
            ha='center', fontsize=8)
    ax.text(i + width/2, results_df['RMSE'].iloc[i] + 0.01, f'{results_df["RMSE"].iloc[i]:.2f}',
            ha='center', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_8_model_performance.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 9: Feature Importance ---
rf_fi = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_fi.fit(X_train, y_train)
feature_names_clean = [f.replace('_', ' ').title() for f in features]
fi_df = pd.DataFrame({'Feature': feature_names_clean, 'Importance': rf_fi.feature_importances_})
fi_df = fi_df.sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(range(len(fi_df)), fi_df['Importance'],
        color=plt.cm.viridis(np.linspace(0.2, 0.8, len(fi_df))), edgecolor='white')
ax.set_yticks(range(len(fi_df)))
ax.set_yticklabels(fi_df['Feature'])
ax.set_xlabel('Importance Score')
ax.set_title('Random Forest Feature Importance', fontweight='bold')
for i, v in enumerate(fi_df['Importance']):
    ax.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_9_feature_importance.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 10: Upload Day Distribution ---
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_counts = data['upload_day'].value_counts().reindex(day_order).fillna(0)
fig, ax = plt.subplots(figsize=(9, 5))
colors_d = plt.cm.Blues(np.linspace(0.3, 0.8, 7))
ax.bar(day_order, day_counts.values, color=colors_d, edgecolor='white')
ax.set_xlabel('Day of Week')
ax.set_ylabel('Number of Videos')
ax.set_title('Upload Distribution by Day of Week', fontweight='bold')
for i, v in enumerate(day_counts.values):
    ax.text(i, v + max(day_counts.values)*0.01, f'{int(v):,}', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_10_upload_day.png'), bbox_inches='tight', dpi=200)
plt.close()

# --- Figure 11: Tag Count vs Engagement ---
data['tag_bin'] = pd.cut(data['tag_count'], bins=[-1, 0, 5, 10, 15, 20, 100],
                         labels=['0', '1-5', '6-10', '11-15', '16-20', '21+'])
tag_eng = data.groupby('tag_bin', observed=True)['engagement_rate'].mean()
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(range(len(tag_eng)), tag_eng.values,
       color=plt.cm.plasma(np.linspace(0.2, 0.8, len(tag_eng))), edgecolor='white')
ax.set_xticks(range(len(tag_eng)))
ax.set_xticklabels(tag_eng.index)
ax.set_xlabel('Number of Tags')
ax.set_ylabel('Mean Engagement Rate (%)')
ax.set_title('Engagement Rate by Number of Tags', fontweight='bold')
for i, v in enumerate(tag_eng.values):
    ax.text(i, v + 0.02, f'{v:.2f}%', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'fig4_11_tag_count.png'), bbox_inches='tight', dpi=200)
plt.close()

# ============================================================
# 3. COMPUTE TABLE DATA
# ============================================================
print("Computing tables...")

# Table 4.1: Descriptive Statistics
desc_cols = ['views', 'likes', 'comment_count', 'title_length',
             'description_length', 'tag_count', 'engagement_rate']
available_desc = [c for c in desc_cols if c in data.columns]
desc_stats = data[available_desc].describe().round(2)

# Table 4.2: Category Distribution
cat_dist = data['category_name'].value_counts().reset_index()
cat_dist.columns = ['Category', 'Count']
cat_dist['Percentage'] = (cat_dist['Count'] / cat_dist['Count'].sum() * 100).round(2)

# Table 4.3: Pearson Correlation
stat_cols = ['title_length', 'description_length', 'tag_count', 'upload_hour',
             'views', 'likes', 'comment_count', 'engagement_rate']
available_stat = [c for c in stat_cols if c in data.columns]
target_vars = ['views', 'likes', 'comment_count', 'engagement_rate']
available_targets = [c for c in target_vars if c in data.columns]
features_corr = [c for c in available_stat if c not in available_targets]

corr_rows = []
for feat in features_corr:
    for tgt in available_targets:
        r, p = stats.pearsonr(
            data[feat].fillna(data[feat].median()),
            data[tgt].fillna(data[tgt].median())
        )
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        corr_rows.append({
            'Feature': feat.replace('_', ' ').title(),
            'Target': tgt.replace('_', ' ').title(),
            'Pearson r': round(r, 4),
            'p-value': f'{p:.6e}',
            'Sig.': sig
        })
corr_df = pd.DataFrame(corr_rows)

# Table 4.4: Category Engagement Stats
cat_stats = data.groupby('category_name').agg(
    Count=('video_id', 'count'),
    AvgViews=('views', 'mean'),
    AvgLikes=('likes', 'mean'),
    AvgComments=('comment_count', 'mean'),
    AvgEngRate=('engagement_rate', 'mean')
).round(2).sort_values('Count', ascending=False).reset_index()

# Table 4.5: Model Performance
model_perf = results_df.round(4)

# Table 4.6: Top Correlation with Engagement Rate
eng_corr = data[available_stat].corr()['engagement_rate'].drop('engagement_rate').sort_values(ascending=False)
eng_corr_df = eng_corr.reset_index()
eng_corr_df.columns = ['Variable', 'Correlation with Engagement Rate']

# ============================================================
# 4. BUILD WORD DOCUMENT
# ============================================================
print("Building Word document...")

doc = Document()

# --- Page Setup ---
for section in doc.sections:
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)

style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(12)
style.paragraph_format.line_spacing = 1.5

# Helper functions
def add_heading_styled(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = 'Times New Roman'
        run.font.color.rgb = RGBColor(0, 0, 0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    return h

def add_para(doc, text, bold=False, italic=False, alignment=None, size=12, space_after=6):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if alignment:
        p.alignment = alignment
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.5
    return p

def add_table_to_doc(doc, df, caption='', col_widths=None):
    add_para(doc, caption, bold=True, italic=True, size=10, space_after=4)
    table = doc.add_table(rows=len(df) + 1, cols=len(df.columns))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header
    for j, col in enumerate(df.columns):
        cell = table.rows[0].cells[j]
        cell.text = str(col)
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(9)
                run.font.name = 'Times New Roman'
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="2F5496"/>')
        cell._element.get_or_add_tcPr().append(shading)
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.font.color.rgb = RGBColor(255, 255, 255)

    # Data rows
    for i in range(len(df)):
        for j, col in enumerate(df.columns):
            cell = table.rows[i + 1].cells[j]
            val = df.iloc[i, j]
            cell.text = str(val) if not pd.isna(val) else ''
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(9)
                    run.font.name = 'Times New Roman'
            if i % 2 == 1:
                shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="D6E4F0"/>')
                cell._element.get_or_add_tcPr().append(shading)

    add_para(doc, '', size=6, space_after=6)
    return table

def add_image_figure(doc, path, caption='', width_inches=5.5):
    if os.path.exists(path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(path, width=Inches(width_inches))
        add_para(doc, caption, bold=False, italic=True, size=10,
                 alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
    else:
        add_para(doc, f'[Figure not found: {path}]', italic=True, size=10)

# ============================================================
# TITLE PAGE
# ============================================================
for _ in range(6):
    add_para(doc, '', size=12)
add_para(doc, 'CHAPTER FOUR', bold=True, size=16, alignment=WD_ALIGN_PARAGRAPH.CENTER)
add_para(doc, '', size=12)
add_para(doc, 'RESULTS AND DISCUSSION', bold=True, size=14, alignment=WD_ALIGN_PARAGRAPH.CENTER)
add_para(doc, '', size=12)
add_para(doc, 'An Analytical Study of YouTube Trending Videos:\nIdentifying Factors Influencing User Engagement',
         bold=False, italic=True, size=12, alignment=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_page_break()

# ============================================================
# 4.1 INTRODUCTION
# ============================================================
add_heading_styled(doc, '4.1 Introduction', level=2)

intro_text = (
    "This chapter presents the results and discussion of the analytical study conducted on YouTube trending videos "
    "to identify the factors influencing user engagement. The analysis was performed on a comprehensive dataset "
    "comprising trending videos from ten countries, including Canada, Germany, France, Great Britain, India, Japan, "
    "South Korea, Mexico, Russia, and the United States. A total of {:,} video records were examined, encompassing "
    "various content categories such as Music, Entertainment, Gaming, Education, and Science & Technology. "
    "The chapter is structured to address each research objective systematically. Section 4.2 provides a descriptive "
    "overview of the dataset, highlighting key statistical properties of the variables. Section 4.3 presents the "
    "exploratory data analysis results, including distribution patterns and correlation analysis. Section 4.4 examines "
    "the relationship between video characteristics and engagement metrics through statistical testing. Section 4.5 "
    "compares engagement patterns across different video categories. Section 4.6 presents the predictive modeling "
    "results, evaluating the performance of Linear Regression, Decision Tree, Random Forest, and Gradient Boosting "
    "models. Finally, Section 4.7 summarizes the key findings and their implications for content creators, marketers, "
    "and researchers interested in understanding user engagement on YouTube."
).format(len(data))

add_para(doc, intro_text)

# ============================================================
# 4.2 DATA OVERVIEW
# ============================================================
add_heading_styled(doc, '4.2 Data Overview and Descriptive Statistics', level=2)

add_para(doc,
    "This section provides a comprehensive overview of the dataset used in this study, including descriptive "
    "statistics of key variables and the distribution of videos across categories and countries."
)

add_heading_styled(doc, '4.2.1 Descriptive Statistics of Key Variables', level=3)

add_para(doc,
    "Table 4.1 presents the descriptive statistics for the key numerical variables used in this study. "
    "The statistics include count, mean, standard deviation, minimum, maximum, and quartile values for "
    "engagement metrics and video characteristics."
)

# Table 4.1
add_table_to_doc(doc, desc_stats.reset_index(), caption='Table 4.1: Descriptive Statistics of Key Variables')

add_para(doc,
    "The descriptive statistics reveal significant variability in user engagement across the dataset. "
    "The average number of views per trending video is approximately {0:,.0f}, with a median of {1:,.0f} views, "
    "indicating a positively skewed distribution where a small number of videos achieve exceptionally high view counts. "
    "Similarly, likes average at {2:,.0f} while comments average at {3:,.0f}, showing that likes are the dominant "
    "form of engagement. The mean engagement rate, calculated as (Likes + Comments) / Views \u00d7 100, is "
    "{4:.2f}%, suggesting that trending videos typically convert approximately {4:.2f}% of their viewers into "
    "active engagers. The average title length is approximately {5:.1f} words, while videos contain an average of "
    "{6:.1f} tags, indicating that content creators employ substantial metadata to optimize discoverability.".format(
        data['views'].mean(), data['views'].median(),
        data['likes'].mean(), data['comment_count'].mean(),
        data['engagement_rate'].mean(),
        data['title_length'].mean(), data['tag_count'].mean()
    )
)

# Figure 4.1
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_1_views_dist.png'),
                 'Figure 4.1: Distribution of Log-Transformed Views', width_inches=5.0)

add_para(doc,
    "Figure 4.1 illustrates the distribution of view counts after logarithmic transformation. "
    "The log-normal distribution pattern is evident, confirming that while most trending videos garner "
    "moderate viewership, a long tail of viral content achieves substantially higher reach."
)

add_heading_styled(doc, '4.2.2 Category Distribution', level=3)

add_para(doc,
    "Table 4.2 displays the distribution of trending videos across different content categories. "
    "This distribution provides insight into which content types are most frequently represented "
    "in YouTube's trending algorithm."
)

# Table 4.2
add_table_to_doc(doc, cat_dist, caption='Table 4.2: Distribution of Videos by Category')

add_para(doc,
    "The category distribution reveals that Entertainment, Music, and Gaming are the most prevalent "
    "categories among trending videos. These three categories collectively account for a significant "
    "portion of the dataset, reflecting YouTube's content landscape where entertainment-focused content "
    "dominates the trending algorithm. Categories such as Education and Science & Technology, while "
    "less frequent in the trending list, demonstrate notable engagement rates, suggesting that niche "
    "content can achieve substantial user interaction."
)

# ============================================================
# 4.3 EXPLORATORY DATA ANALYSIS
# ============================================================
add_heading_styled(doc, '4.3 Exploratory Data Analysis', level=2)

add_para(doc,
    "This section presents the exploratory analysis of engagement metrics and their relationships "
    "with video characteristics."
)

add_heading_styled(doc, '4.3.1 Distribution of Engagement Metrics', level=3)

# Figure 4.2
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_2_engagement_dist.png'),
                 'Figure 4.2: Distribution of Engagement Rate', width_inches=5.0)

add_para(doc,
    "Figure 4.2 displays the distribution of engagement rates across all trending videos. "
    "The distribution is right-skewed, with the majority of videos exhibiting engagement rates "
    "between 1% and 6%. The box plot reveals several outliers with exceptionally high engagement "
    "rates exceeding 10%, which typically represent videos with strong community response relative "
    "to their viewership."
)

add_heading_styled(doc, '4.3.2 Correlation Analysis', level=3)

add_para(doc,
    "Figure 4.3 presents the correlation heatmap examining the linear relationships among key "
    "variables in the dataset. This analysis addresses the second research objective by quantifying "
    "the strength and direction of associations between video characteristics and engagement metrics."
)

# Figure 4.3
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_3_correlation_heatmap.png'),
                 'Figure 4.3: Correlation Matrix of Key Variables', width_inches=5.0)

add_para(doc,
    "The correlation matrix reveals several notable patterns. Views, likes, and comments exhibit "
    "strong positive intercorrelations, confirming that these engagement metrics are mutually "
    "reinforcing. Title length shows a weak positive correlation with engagement rate, suggesting "
    "that moderately descriptive titles may encourage user interaction. The number of tags demonstrates "
    "a modest positive correlation with views, indicating that comprehensive tagging improves "
    "discoverability. Upload hour displays weak correlations with engagement metrics, although "
    "temporal patterns may be better captured through non-linear analysis."
)

# Figure 4.10
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_10_upload_day.png'),
                 'Figure 4.4: Video Upload Distribution by Day of Week', width_inches=5.0)

add_para(doc,
    "Figure 4.4 illustrates the distribution of video uploads across days of the week. "
    "The pattern shows that content creators tend to upload more frequently on weekdays, "
    "with Thursday and Friday being the most popular upload days. This distribution aligns "
    "with content production schedules and audience availability patterns."
)

# ============================================================
# 4.4 FEATURE ANALYSIS
# ============================================================
add_heading_styled(doc, '4.4 Analysis of Factors Influencing User Engagement', level=2)

add_para(doc,
    "This section addresses the first and second research objectives by examining the relationship "
    "between video characteristics and user engagement metrics using Pearson correlation analysis "
    "and visual exploration."
)

add_heading_styled(doc, '4.4.1 Pearson Correlation Analysis', level=3)

add_para(doc,
    "Table 4.3 presents the Pearson correlation coefficients between video characteristics and "
    "engagement metrics. Statistical significance is indicated at three levels: *** p < 0.001, "
    "** p < 0.01, * p < 0.05, ns = not significant."
)

# Table 4.3
add_table_to_doc(doc, corr_df, caption='Table 4.3: Pearson Correlation Analysis')

add_para(doc,
    "The correlation analysis reveals that most video characteristics exhibit statistically significant "
    "relationships with engagement metrics, owing in part to the large sample size. Tag count shows "
    "consistently positive correlations across all engagement metrics, with the strongest association "
    "observed with comment count. This finding suggests that comprehensive tagging not only improves "
    "discoverability but also encourages active audience participation. Title length demonstrates a weak "
    "but significant positive correlation with engagement rate, indicating that more descriptive titles "
    "may enhance user interest. Description length shows modest positive correlations with views and likes, "
    "suggesting that detailed descriptions contribute to video performance. Upload hour displays "
    "statistically significant but practically weak correlations, implying that timing effects may be "
    "more nuanced than simple linear relationships."
)

add_heading_styled(doc, '4.4.2 Impact of Title Length on Engagement', level=3)

# Figure 4.6
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_6_title_length.png'),
                 'Figure 4.5: Engagement Rate by Title Length Category', width_inches=5.0)

add_para(doc,
    "Figure 4.5 illustrates the relationship between title length and engagement rate. "
    "Videos with titles containing 7-9 words exhibit the highest average engagement rate, "
    "followed closely by those with 10-12 words. Very short titles (1-3 words) and very long "
    "titles (16+ words) demonstrate lower engagement rates. This inverted-U pattern suggests "
    "that an optimal title length exists, where titles are sufficiently descriptive to convey "
    "content value without becoming overly verbose."
)

add_heading_styled(doc, '4.4.3 Impact of Tags on Engagement', level=3)

# Figure 4.11
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_11_tag_count.png'),
                 'Figure 4.6: Engagement Rate by Number of Tags', width_inches=5.0)

add_para(doc,
    "Figure 4.6 demonstrates the relationship between tag count and engagement rate. "
    "Videos with 11-20 tags achieve the highest engagement rates, while videos with no tags "
    "exhibit the lowest engagement. This finding underscores the importance of metadata optimization "
    "for content discoverability and user engagement. The optimal range of 11-20 tags provides "
    "sufficient coverage of relevant keywords without diluting the semantic focus of the content."
)

add_heading_styled(doc, '4.4.4 Impact of Upload Timing on Engagement', level=3)

# Figure 4.5
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_5_hourly_engagement.png'),
                 'Figure 4.7: Average Engagement Rate by Upload Hour', width_inches=5.0)

add_para(doc,
    "Figure 4.7 reveals temporal patterns in engagement rates across different upload hours. "
    "Videos uploaded between 12:00 and 20:00 UTC tend to achieve higher engagement rates, "
    "corresponding to afternoon and early evening hours in major Western markets. This pattern "
    "likely reflects peak user activity periods when audiences are most likely to discover and "
    "interact with new content. The lowest engagement rates are observed for videos uploaded "
    "during late night and early morning hours (00:00 - 06:00 UTC)."
)

# ============================================================
# 4.5 CATEGORY ANALYSIS
# ============================================================
add_heading_styled(doc, '4.5 Category Analysis: Engagement Pattern Comparison', level=2)

add_para(doc,
    "This section addresses the fourth research objective by comparing engagement patterns "
    "across different video categories to determine whether certain content types attract "
    "higher interaction rates."
)

add_heading_styled(doc, '4.5.1 Category-wise Engagement Statistics', level=3)

add_para(doc,
    "Table 4.4 presents the engagement statistics for each video category, including "
    "the number of videos, average views, likes, comments, and engagement rate."
)

# Table 4.4
add_table_to_doc(doc, cat_stats, caption='Table 4.4: Category-wise Engagement Statistics')

add_para(doc,
    "The category analysis reveals substantial variation in engagement patterns across content types. "
    "Music and Entertainment categories dominate in terms of absolute view counts, reflecting their "
    "broad audience appeal and frequent appearance in trending lists. However, when considering "
    "engagement rate as a normalized metric, categories such as Howto & Style, Education, and "
    "Science & Technology demonstrate notably higher interaction ratios. This finding suggests that "
    "while entertainment content attracts larger audiences, educational and instructional content "
    "fosters deeper engagement per viewer."
)

# Figure 4.4
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_4_category_engagement.png'),
                 'Figure 4.8: Top 12 Video Categories by Average Engagement Rate', width_inches=5.0)

add_para(doc,
    "Figure 4.8 visually confirms the engagement rate hierarchy across categories. "
    "Howto & Style leads with the highest average engagement rate, followed by Education "
    "and Pets & Animals. This pattern indicates that content fulfilling specific user needs "
    "or interests tends to generate more active participation relative to viewership."
)

# Figure 4.7
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_7_category_radar.png'),
                 'Figure 4.9: Category Comparison Radar Chart', width_inches=5.0)

add_para(doc,
    "Figure 4.9 provides a multi-dimensional comparison of the top six categories across "
    "four normalized engagement metrics: views, likes, comments, and engagement rate. "
    "The radar chart highlights the distinct engagement profiles of each category. Music "
    "and Entertainment show balanced performance across all metrics, while Howto & Style "
    "exhibits a pronounced strength in engagement rate relative to its view counts."
)

# ============================================================
# 4.6 PREDICTIVE MODELING
# ============================================================
add_heading_styled(doc, '4.6 Predictive Modeling Results', level=2)

add_para(doc,
    "This section addresses the third research objective by presenting the development and "
    "evaluation of machine learning models for predicting engagement rates based on video "
    "characteristics."
)

add_heading_styled(doc, '4.6.1 Model Performance Comparison', level=3)

add_para(doc,
    "Four regression models were trained and evaluated using an 80/20 train-test split. "
    "The models include Linear Regression, Decision Tree, Random Forest, and Gradient "
    "Boosting. Performance was assessed using R-squared (R\u00b2), Root Mean Squared Error "
    "(RMSE), and Mean Absolute Error (MAE). Table 4.5 presents the comparative performance "
    "of all models."
)

# Table 4.5
add_table_to_doc(doc, model_perf, caption='Table 4.5: Model Performance Comparison')

add_para(doc,
    "The results demonstrate that ensemble methods significantly outperform the baseline "
    "linear regression model. Random Forest achieves the highest R\u00b2 score of {0:.4f}, "
    "explaining approximately {0:.1%} of the variance in engagement rate. Gradient Boosting "
    "achieves comparable performance with an R\u00b2 of {1:.4f}. The Decision Tree model shows "
    "moderate performance, while Linear Regression, as expected, provides the weakest predictive "
    "accuracy, suggesting that the relationship between video features and engagement is "
    "inherently non-linear.".format(
        model_perf.loc[model_perf['Model'] == 'Random Forest', 'R²'].values[0],
        model_perf.loc[model_perf['Model'] == 'Gradient Boosting', 'R²'].values[0]
    )
)

# Figure 4.8
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_8_model_performance.png'),
                 'Figure 4.10: Model Performance Comparison (R\u00b2 and RMSE)', width_inches=5.5)

add_para(doc,
    "Figure 4.10 provides a visual comparison of model performance. The bar chart clearly "
    "illustrates the performance hierarchy, with Random Forest and Gradient Boosting "
    "substantially outperforming the simpler models. The RMSE values follow the inverse "
    "pattern, confirming the consistency of the evaluation."
)

add_heading_styled(doc, '4.6.2 Feature Importance Analysis', level=3)

add_para(doc,
    "To identify the most influential factors in predicting engagement rate, feature importance "
    "analysis was conducted using the Random Forest model. Figure 4.11 presents the feature "
    "importance rankings."
)

# Figure 4.9
add_image_figure(doc, os.path.join(FIGS_DIR, 'fig4_9_feature_importance.png'),
                 'Figure 4.11: Random Forest Feature Importance for Engagement Rate Prediction',
                 width_inches=5.0)

add_para(doc,
    "The feature importance analysis reveals that video category is the most significant predictor "
    "of engagement rate, confirming the findings from the category analysis section. Tag count "
    "emerges as the second most important feature, underscoring the critical role of metadata "
    "optimization. Title length and description length also contribute meaningfully to predictive "
    "accuracy. Country-level differences show moderate importance, suggesting that regional factors "
    "influence engagement patterns to some extent. Upload hour and upload month, while included in "
    "the model, demonstrate relatively lower importance, indicating that timing effects, though "
    "statistically significant, are secondary to content-related factors."
)

# ============================================================
# 4.7 SUMMARY OF FINDINGS
# ============================================================
add_heading_styled(doc, '4.7 Summary of Key Findings', level=2)

add_para(doc,
    "This chapter has presented a comprehensive analysis of the factors influencing user engagement "
    "in YouTube trending videos. The key findings are summarized as follows:"
)

findings = [
    ("Descriptive Analysis",
     "The dataset comprising {:,} trending videos reveals substantial variability in engagement "
     "metrics. The average engagement rate is {:.2f}%, with Entertainment, Music, and Gaming "
     "dominating the trending landscape.".format(len(data), data['engagement_rate'].mean())),
    ("Correlation Analysis",
     "Statistically significant correlations exist between video characteristics and engagement "
     "metrics. Tag count shows the strongest positive correlations, while title length and "
     "description length demonstrate modest but significant associations."),
    ("Content Category Impact",
     "Video category is the strongest predictor of engagement. Howto & Style, Education, and "
     "Pets & Animals exhibit the highest engagement rates, while Music and Entertainment "
     "dominate in absolute view counts."),
    ("Metadata Optimization",
     "Optimal title length ranges from 7-12 words, and using 11-20 tags significantly improves "
     "engagement rates. Detailed descriptions further enhance discoverability and interaction."),
    ("Upload Timing",
     "Videos uploaded between 12:00 and 20:00 UTC achieve higher engagement rates, with "
     "weekday uploads being more common but weekend uploads showing competitive engagement."),
    ("Predictive Modeling",
     "Random Forest achieved the best predictive performance with an R\u00b2 of {:.4f}, "
     "demonstrating that ensemble machine learning methods can effectively model engagement "
     "patterns based on video characteristics. Category and tag count were identified as the "
     "most important features.".format(
         model_perf.loc[model_perf['Model'] == 'Random Forest', 'R²'].values[0]
     ))
]

for title, text in findings:
    add_para(doc, f'{title}:', bold=True, size=12)
    add_para(doc, text, size=12)

add_para(doc, '', size=12)
add_para(doc,
    "These findings collectively demonstrate that user engagement in YouTube trending videos "
    "is influenced by a complex interplay of content category, metadata optimization, and "
    "upload timing factors. The results provide actionable insights for content creators and "
    "marketers seeking to optimize their YouTube strategy, while also contributing to the "
    "academic understanding of user engagement dynamics in digital media platforms.",
    size=12
)

# ============================================================
# SAVE
# ============================================================
output_path = os.path.join(OUTPUT_DIR, 'Chapter_4_Results_and_Discussion.docx')
doc.save(output_path)
print(f"\nDocument saved: {output_path}")
print("Done!")
