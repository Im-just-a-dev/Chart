import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import os

# ================================================================
# THEME — write config.toml BEFORE set_page_config so the next
# rerun picks up the correct base theme from disk.
# ================================================================
if "theme" not in st.session_state:
    st.session_state.theme = "dark"
if "lang" not in st.session_state:
    st.session_state.lang = "en"

# ================================================================
# TRANSLATIONS
# ================================================================
TRANSLATIONS = {
    "en": {
        "page_title": "Student Performance Dashboard",
        "app_title": "📊 Student Performance Analytics Dashboard",
        "tab_charts": "📊 Charts",
        "tab_predict": "🔮 Predict",
        "settings_header": "⚙️ Settings",
        "theme_label": "Theme",
        "theme_dark": "🌙 Dark",
        "theme_light": "☀️ Light",
        "language_label": "Language",
        "filter_header": "🔍 Filter Options",
        "filter_grades": "Select Final Grade(s)",
        "filter_stress": "Select Stress Level(s)",
        "filter_motivation": "Select Motivation Level(s)",
        "filter_hours": "Study Hours Range",
        "metrics_header": "📈 Key Metrics",
        "metric_sample": "Total Sample Size",
        "metric_score": "Avg Exam Score",
        "metric_attend": "Avg Attendance Rate",
        "metric_hours": "Avg Study Hours",
        "no_data": "No data available matching the selected filters.",
        "chart_study": "📚 Study Hours vs Exam Score",
        "chart_attend": "🎯 Attendance vs Exam Score",
        "chart_motivate": "🔥 Motivation Impact on Performance",
        "chart_corr": "🧠 Correlation Matrix Heatmap",
        "chart_importance": "⭐ Feature Importance",
        "chart_dist": "📊 Exam Score Distribution",
        "chart_box": "📦 Stress Level vs Exam Score",
        "chart_donut": "🎓 Final Grade Distribution",
        "data_preview": "📋 Filtered Data View",
        "predict_header": "🔮 Predict Exam Score",
        "slider_study": "Study Hours",
        "slider_attend": "Attendance (%)",
        "slider_motivate": "Motivation",
        "slider_stress": "Stress Level",
        "slider_assign": "Assignment Completion",
        "slider_online": "Online Courses",
        "predict_label": "PREDICTED EXAM SCORE",
        "predict_model": "Random Forest Model",
    },
    "vi": {
        "page_title": "Bảng Phân Tích Học Sinh",
        "app_title": "📊 Bảng Phân Tích Kết Quả Học Tập",
        "tab_charts": "📊 Biểu Đồ",
        "tab_predict": "🔮 Dự Đoán",
        "settings_header": "⚙️ Cài Đặt",
        "theme_label": "Giao diện",
        "theme_dark": "🌙 Tối",
        "theme_light": "☀️ Sáng",
        "language_label": "Ngôn ngữ",
        "filter_header": "� Bộ Lọc",
        "filter_grades": "Chọn Xếp Loại",
        "filter_stress": "Chọn Mức Độ Stress",
        "filter_motivation": "Chọn Mức Độ Động Lực",
        "filter_hours": "Số Giờ Học",
        "metrics_header": "📈 Chỉ Số Chính",
        "metric_sample": "Tổng Số Học Sinh",
        "metric_score": "Điểm Thi TB",
        "metric_attend": "Tỷ Lệ Chuyên Cần TB",
        "metric_hours": "Số Giờ Học TB",
        "no_data": "Không có dữ liệu phù hợp với bộ lọc.",
        "chart_study": "📚 Số Giờ Học vs Điểm Thi",
        "chart_attend": "🎯 Chuyên Cần vs Điểm Thi",
        "chart_motivate": "🔥 Ảnh Hưởng Của Động Lực",
        "chart_corr": "🧠 Ma Trận Tương Quan",
        "chart_importance": "⭐ Độ Quan Trọng Các Yếu Tố",
        "chart_dist": "📊 Phân Phối Điểm Thi",
        "chart_box": "📦 Mức Stress vs Điểm Thi",
        "chart_donut": "🎓 Tỷ Lệ Xếp Loại Học Lực",
        "data_preview": "📋 Xem Dữ Liệu",
        "predict_header": "🔮 Dự Đoán Điểm Thi",
        "slider_study": "Số Giờ Học",
        "slider_attend": "Chuyên Cần (%)",
        "slider_motivate": "Động Lực",
        "slider_stress": "Mức Độ Stress",
        "slider_assign": "Hoàn Thành Bài Tập",
        "slider_online": "Khóa Học Online",
        "predict_label": "ĐIỂM THI DỰ ĐOÁN",
        "predict_model": "Mô Hình Random Forest",
    },
}

T = TRANSLATIONS[st.session_state.lang]
is_dark = st.session_state.theme == "dark"

# ================================================================
# PAGE CONFIG
# ================================================================
st.set_page_config(
    page_title=T["page_title"],
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================================================================
# THEME — CSS injection (config.toml only loads at server start,
# so we drive theming entirely through injected CSS)
# ================================================================
if is_dark:
    card_border = "#4A90D9"
    text_sub    = "#a0b4c8"
    score_color = "#4A90D9"
    plot_theme  = "plotly_dark"
    css = """
        <style>
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
            background-color: #0e1117 !important;
            color: #fafafa !important;
        }
        [data-testid="stSidebar"] {
            background-color: #161b22 !important;
        }
        [data-testid="stSidebar"] * { color: #fafafa !important; }
        [data-testid="stHeader"] { background-color: #0e1117 !important; }
        .stTabs [data-baseweb="tab-list"] { background-color: #1e2330 !important; }
        .stTabs [data-baseweb="tab"] { color: #a0b4c8 !important; }
        .stTabs [aria-selected="true"] { background-color: #4A90D9 !important; color: white !important; }
        .stMarkdown, .stText, label, p, h1, h2, h3, h4, span { color: #fafafa !important; }
        [data-testid="metric-container"] { background-color: #1e2330 !important; border-radius: 8px; padding: 8px; }
        [data-testid="stDataFrame"] { background-color: #1e2330 !important; }
        .stSelectbox > div, .stMultiSelect > div, .stSlider > div { color: #fafafa !important; }
        [data-baseweb="select"] { background-color: #1e2330 !important; }
        [data-baseweb="popover"] { background-color: #1e2330 !important; }
        </style>
    """
else:
    card_border = "#2563eb"
    text_sub    = "#64748b"
    score_color = "#2563eb"
    plot_theme  = "plotly_white"
    css = """
        <style>
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
            background-color: #f5f7fa !important;
            color: #1e293b !important;
        }
        [data-testid="stSidebar"] {
            background-color: #e2e8f0 !important;
        }
        [data-testid="stSidebar"] * { color: #1e293b !important; }
        [data-testid="stHeader"] { background-color: #f5f7fa !important; }
        .stTabs [data-baseweb="tab-list"] { background-color: #dde4ef !important; }
        .stTabs [data-baseweb="tab"] { color: #64748b !important; }
        .stTabs [aria-selected="true"] { background-color: #2563eb !important; color: white !important; }
        .stMarkdown, .stText, label, p, h1, h2, h3, h4, span { color: #1e293b !important; }
        [data-testid="metric-container"] { background-color: #ffffff !important; border-radius: 8px; padding: 8px; border: 1px solid #e2e8f0; }
        [data-testid="stDataFrame"] { background-color: #ffffff !important; }
        [data-baseweb="select"] { background-color: #ffffff !important; }
        [data-baseweb="popover"] { background-color: #ffffff !important; }
        </style>
    """

st.markdown(css, unsafe_allow_html=True)

# ================================================================
# TITLE
# ================================================================
st.title(T["app_title"])

# ================================================================
# DATA & MODEL
# ================================================================
@st.cache_data
def load_data():
    df = pd.read_csv('student_performance.csv')
    return df[['StudyHours','Attendance','Motivation','StressLevel',
               'AssignmentCompletion','OnlineCourses','FinalGrade','ExamScore']]

try:
    df = load_data()
except FileNotFoundError:
    st.error("⚠️ 'student_performance.csv' not found.")
    st.stop()

@st.cache_resource
def train_models(data):
    features = ['StudyHours','Attendance','Motivation','StressLevel',
                'AssignmentCompletion','OnlineCourses']
    X, y = data[features], data['ExamScore']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    return rf, features

rf_model, feature_cols = train_models(df)

# ================================================================
# SIDEBAR — SETTINGS + FILTERS
# ================================================================
st.sidebar.header(T["settings_header"])

lang_choice = st.sidebar.selectbox(
    T["language_label"],
    options=["en", "vi"],
    index=0 if st.session_state.lang == "en" else 1,
    format_func=lambda x: "🇬🇧 English" if x == "en" else "🇻🇳 Tiếng Việt"
)
theme_choice = st.sidebar.radio(
    T["theme_label"],
    options=["dark", "light"],
    index=0 if st.session_state.theme == "dark" else 1,
    format_func=lambda x: T["theme_dark"] if x == "dark" else T["theme_light"],
    horizontal=True
)

if lang_choice != st.session_state.lang or theme_choice != st.session_state.theme:
    st.session_state.lang  = lang_choice
    st.session_state.theme = theme_choice
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.header(T["filter_header"])

all_grades     = sorted(df['FinalGrade'].unique())
selected_grades = st.sidebar.multiselect(T["filter_grades"],    options=all_grades,                               default=all_grades)
all_stress      = sorted(df['StressLevel'].unique())
selected_stress = st.sidebar.multiselect(T["filter_stress"],    options=all_stress,                               default=all_stress)
all_motivation  = sorted(df['Motivation'].unique())
selected_motivation = st.sidebar.multiselect(T["filter_motivation"], options=all_motivation,                      default=all_motivation)
min_hours, max_hours = int(df['StudyHours'].min()), int(df['StudyHours'].max())
selected_hours  = st.sidebar.slider(T["filter_hours"], min_hours, max_hours, (min_hours, max_hours))

filtered_df = df[
    (df['FinalGrade'].isin(selected_grades)) &
    (df['StressLevel'].isin(selected_stress)) &
    (df['Motivation'].isin(selected_motivation)) &
    (df['StudyHours'].between(selected_hours[0], selected_hours[1]))
]

# ================================================================
# TABS
# ================================================================
tab_charts, tab_predict = st.tabs([T["tab_charts"], T["tab_predict"]])

# ================================================================
# TAB 1 — CHARTS
# ================================================================
with tab_charts:
    st.subheader(T["metrics_header"])
    col1, col2, col3, col4 = st.columns(4)
    if not filtered_df.empty:
        col1.metric(T["metric_sample"], f"{len(filtered_df):,}")
        col2.metric(T["metric_score"],  f"{filtered_df['ExamScore'].mean():.1f}")
        col3.metric(T["metric_attend"], f"{filtered_df['Attendance'].mean():.1f}%")
        col4.metric(T["metric_hours"],  f"{filtered_df['StudyHours'].mean():.1f} hrs")
    else:
        st.warning(T["no_data"])

    st.markdown("---")

    if not filtered_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader(T["chart_study"])
            st.plotly_chart(px.scatter(filtered_df, x="StudyHours", y="ExamScore", color="FinalGrade",
                size="AssignmentCompletion", hover_data=["Attendance"],
                template=plot_theme, color_continuous_scale=px.colors.sequential.Viridis),
                use_container_width=True)
        with c2:
            st.subheader(T["chart_attend"])
            st.plotly_chart(px.scatter(filtered_df, x="Attendance", y="ExamScore", color="StressLevel",
                hover_data=["Motivation"], template=plot_theme,
                color_continuous_scale=px.colors.sequential.Plasma),
                use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.subheader(T["chart_motivate"])
            df_mot = filtered_df.groupby('Motivation')['ExamScore'].mean().reset_index()
            st.plotly_chart(px.bar(df_mot, x='Motivation', y='ExamScore', color='Motivation',
                template=plot_theme, color_continuous_scale=px.colors.sequential.Cividis),
                use_container_width=True)
        with c4:
            st.subheader(T["chart_corr"])
            st.plotly_chart(px.imshow(filtered_df.corr(), text_auto=".2f", aspect="auto",
                color_continuous_scale='RdBu_r', template=plot_theme),
                use_container_width=True)

        c5, c6 = st.columns(2)
        with c5:
            st.subheader(T["chart_importance"])
            imp_df = pd.DataFrame({'Feature': feature_cols,
                                   'Importance': rf_model.feature_importances_}).sort_values('Importance')
            st.plotly_chart(px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                color='Importance', template=plot_theme,
                color_continuous_scale=px.colors.sequential.Teal),
                use_container_width=True)
        with c6:
            st.subheader(T["chart_dist"])
            fig_hist = px.histogram(filtered_df, x='ExamScore', nbins=30, template=plot_theme,
                color_discrete_sequence=[score_color])
            fig_hist.update_layout(bargap=0.05)
            st.plotly_chart(fig_hist, use_container_width=True)

        c7, c8 = st.columns(2)
        with c7:
            st.subheader(T["chart_box"])
            st.plotly_chart(px.box(filtered_df, x='StressLevel', y='ExamScore', color='StressLevel',
                template=plot_theme, color_discrete_sequence=px.colors.qualitative.Set2),
                use_container_width=True)
        with c8:
            st.subheader(T["chart_donut"])
            gc = filtered_df['FinalGrade'].value_counts().reset_index()
            gc.columns = ['FinalGrade', 'Count']
            st.plotly_chart(px.pie(gc, names='FinalGrade', values='Count', hole=0.45,
                template=plot_theme, color_discrete_sequence=px.colors.qualitative.Pastel),
                use_container_width=True)

    st.markdown("---")
    st.subheader(T["data_preview"])
    st.dataframe(filtered_df, use_container_width=True)

# ================================================================
# TAB 2 — PREDICT
# ================================================================
with tab_predict:
    st.subheader(T["predict_header"])

    sliders_col, display_col = st.columns([1, 1])

    with sliders_col:
        p_study    = st.slider(T["slider_study"],    int(df['StudyHours'].min()),          int(df['StudyHours'].max()),          int(df['StudyHours'].mean()))
        p_attend   = st.slider(T["slider_attend"],   int(df['Attendance'].min()),           int(df['Attendance'].max()),           int(df['Attendance'].mean()))
        p_motivate = st.slider(T["slider_motivate"], int(df['Motivation'].min()),           int(df['Motivation'].max()),           int(df['Motivation'].mean()))
        p_stress   = st.slider(T["slider_stress"],   int(df['StressLevel'].min()),          int(df['StressLevel'].max()),          int(df['StressLevel'].mean()))
        p_assign   = st.slider(T["slider_assign"],   int(df['AssignmentCompletion'].min()), int(df['AssignmentCompletion'].max()), int(df['AssignmentCompletion'].mean()))
        p_online   = st.slider(T["slider_online"],   int(df['OnlineCourses'].min()),        int(df['OnlineCourses'].max()),        int(df['OnlineCourses'].mean()))

    rf_score = rf_model.predict(np.array([[p_study, p_attend, p_motivate, p_stress, p_assign, p_online]]))[0]

    with display_col:
        st.markdown(
            f"""
            <div style="
                display: flex; flex-direction: column;
                align-items: center; justify-content: center;
                height: 420px;
                border: 2px solid {card_border};
                border-radius: 16px;
                background: {"linear-gradient(135deg, #1a1a2e, #16213e)" if is_dark else "linear-gradient(135deg, #e8f0fe, #ffffff)"};
                box-shadow: 0 4px 24px rgba(74,144,217,0.25);
            ">
                <div style="color:{text_sub}; font-size:18px; margin-bottom:12px; letter-spacing:1px;">
                    {T["predict_label"]}
                </div>
                <div style="color:{score_color}; font-size:96px; font-weight:800; line-height:1;">
                    {rf_score:.1f}
                </div>
                <div style="color:{text_sub}; font-size:14px; margin-top:16px;">
                    {T["predict_model"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
