import html
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Agritech Dashboard Dark Theme Colors
# ---------------------------------------------------------------------------
COLORS = {
    "bg": "#0B1712",            # page background (deep green-black)
    "card": "#12231B",          # cards and input boxes
    "result_bg": "#163326",     # result card, badge, stepper hover
    "border": "#233B30",
    "input_border": "#2F4A3D",
    "green": "#34D399",         # bright mint-green for labels and accents
    "green_hover": "#2BB885",
    "amber": "#E9A23B",
    "text": "#E6F2EA",
    "muted": "#94AB9D",
}

# ---------------------------------------------------------------------------
# 2. Model & Feature Configuration (must match notebooks/crop_analysis.ipynb)
# ---------------------------------------------------------------------------
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
MODEL_PATH = Path(__file__).resolve().parent / "model" / "crop_model.joblib"

# Emoji and one-line description for each of the 22 crops in the dataset
CROP_INFO = {
    "apple": ("🍎", "Cool-temperate orchard fruit thriving in well-drained, slightly acidic soils."),
    "banana": ("🍌", "Tropical perennial crop suited to warm temperatures, high humidity, and rich potassium."),
    "blackgram": ("🫘", "Warm-season pulse crop that fixes nitrogen and adapts well to moderate moisture."),
    "chickpea": ("🧆", "Cool-season legume suited to well-drained soils with moderate rainfall."),
    "coconut": ("🥥", "Coastal tropical palm favoring warm, humid climates and sandy-loam soils."),
    "coffee": ("☕", "Shade-tolerant tropical shrub thriving in mild temperatures and well-drained acidic soil."),
    "cotton": ("☁️", "Warm-climate fiber crop suited to sunny conditions and moderate rainfall."),
    "grapes": ("🍇", "Warm-temperate vine crop performing best in well-drained soils with moderate humidity."),
    "jute": ("🌿", "Humid-tropical fiber crop flourishing in warm, wet, alluvial growing conditions."),
    "kidneybeans": ("🫘", "Cool-to-mild-season legume preferring well-drained soil and balanced nutrients."),
    "lentil": ("🥣", "Hardy cool-season pulse suited to moderate rainfall and neutral-to-slightly-acidic soil."),
    "maize": ("🌽", "Versatile cereal crop thriving in warm weather, sunlight, and nitrogen-rich soil."),
    "mango": ("🥭", "Tropical fruit tree suited to warm temperatures and distinct dry-to-wet seasonal cycles."),
    "mothbeans": ("🌱", "Drought-tolerant arid-region legume suited to warm, low-rainfall conditions."),
    "mungbean": ("🫛", "Fast-growing warm-season pulse thriving in moderate humidity and loamy soil."),
    "muskmelon": ("🍈", "Warm-season vine fruit preferring sunny weather, sandy loam, and moderate moisture."),
    "orange": ("🍊", "Subtropical citrus crop thriving in well-drained soils with balanced NPK levels."),
    "papaya": ("🥭", "Fast-growing tropical fruit crop favoring warm temperatures and high humidity."),
    "pigeonpeas": ("🫛", "Deep-rooted, resilient pulse crop suited to warm climates and varied rainfall."),
    "pomegranate": ("🍎", "Semi-arid fruit shrub thriving in warm, dry-to-moderate climates with good drainage."),
    "rice": ("🌾", "Water-loving staple cereal suited to warm temperatures, high humidity, and heavy rainfall."),
    "watermelon": ("🍉", "Warm-season cucurbit thriving in sunny conditions and well-drained sandy-loam soil."),
}

st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="wide",
)


@st.cache_resource
def load_model():
    """Load the pre-trained Random Forest model once and cache it."""
    return joblib.load(MODEL_PATH)


def render_icon_label(icon: str, text: str) -> None:
    """Render a small rounded icon chip aligned cleanly beside the input label."""
    st.markdown(
        f'<div class="field-label">'
        f'<span class="icon-chip">{icon}</span>'
        f'<span class="field-label-text">{html.escape(text)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 3. Inject Agritech Dashboard Dark Theme CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root, html, body {{
    color-scheme: dark only !important;
}}
/* Deep green-black page background with soft mint glow */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    background: radial-gradient(600px circle at 15% 10%, rgba(52, 211, 153, 0.10), transparent 60%), {COLORS["bg"]} !important;
    color: {COLORS["text"]} !important;
}}
[data-testid="stHeader"] {{
    display: none !important;
}}
#MainMenu, footer {{
    visibility: hidden;
}}
/* Default light text on dark surfaces */
.stApp p, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp div {{
    color: {COLORS["text"]} !important;
}}
/* Centered responsive layout */
[data-testid="stMainBlockContainer"], .block-container {{
    max-width: 900px !important;
    margin: 0 auto !important;
    padding: 2rem 1.5rem 3rem 1.5rem !important;
}}
/* Dark cards with 1px border, 16px radius, and deep shadow */
.hero-card, [data-testid="stForm"], .disclaimer-card {{
    background: {COLORS["card"]} !important;
    background-color: {COLORS["card"]} !important;
    border: 1px solid {COLORS["border"]} !important;
    border-radius: 16px !important;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.35) !important;
}}
.hero-card {{
    padding: 1.75rem 2rem;
    margin-bottom: 1.25rem;
}}
.hero-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    background: {COLORS["result_bg"]};
    border: 1px solid {COLORS["border"]};
    color: {COLORS["green"]} !important;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}}
.hero-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: {COLORS["amber"]};
}}
.hero-title {{
    margin: 0 0 0.4rem 0;
    font-size: 32px !important;
    font-weight: 700 !important;
    line-height: 1.2;
    color: {COLORS["text"]} !important;
    letter-spacing: -0.02em;
}}
.hero-subtitle {{
    margin: 0;
    font-size: 0.98rem;
    line-height: 1.5;
    color: {COLORS["muted"]} !important;
}}
.hero-accent-line {{
    margin-top: 1.15rem;
    height: 2px;
    width: 100%;
    background: linear-gradient(90deg, {COLORS["green"]} 0%, {COLORS["border"]} 100%);
    border-radius: 999px;
}}
[data-testid="stForm"] {{
    padding: 1.75rem 2rem 2rem 2rem !important;
}}
/* Small uppercase mint-green letter-spaced section labels */
.section-label {{
    font-size: 0.74rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: {COLORS["green"]} !important;
    margin: 0.3rem 0 0.85rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid {COLORS["border"]};
}}
/* Icon chips and labels */
.field-label {{
    display: flex;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.35rem;
    margin-top: 0.2rem;
}}
.icon-chip {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    border-radius: 7px;
    background: {COLORS["result_bg"]} !important;
    border: 1px solid {COLORS["border"]} !important;
    font-size: 13px;
    flex-shrink: 0;
}}
.field-label-text {{
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    color: {COLORS["text"]} !important;
}}
/* Dark inputs, 1px #2F4A3D border, 10px radius, mint-green focus glow */
[data-testid="stNumberInput"] div[data-baseweb="input"] {{
    background: {COLORS["card"]} !important;
    background-color: {COLORS["card"]} !important;
    border: 1px solid {COLORS["input_border"]} !important;
    border-radius: 10px !important;
    overflow: hidden !important;
    transition: all 0.2s ease !important;
}}
[data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within {{
    border: 1px solid {COLORS["green"]} !important;
    box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.25) !important;
}}
[data-testid="stNumberInput"] input {{
    background: {COLORS["card"]} !important;
    background-color: {COLORS["card"]} !important;
    color: {COLORS["text"]} !important;
    -webkit-text-fill-color: {COLORS["text"]} !important;
    font-weight: 600 !important;
}}
[data-testid="stNumberInput"] button {{
    background: {COLORS["bg"]} !important;
    background-color: {COLORS["bg"]} !important;
    color: {COLORS["text"]} !important;
    border: none !important;
    border-left: 1px solid {COLORS["input_border"]} !important;
    transition: background-color 0.2s ease !important;
}}
[data-testid="stNumberInput"] button:hover {{
    background: {COLORS["result_bg"]} !important;
    background-color: {COLORS["result_bg"]} !important;
}}
[data-testid="stNumberInput"] button svg {{
    fill: {COLORS["text"]} !important;
}}
/* Recommend Crop button */
div[data-testid="stFormSubmitButton"] button {{
    width: 100% !important;
    margin-top: 1.1rem !important;
    padding: 14px 20px !important;
    border-radius: 12px !important;
    border: none !important;
    background: #2F9E63 !important;
    background-color: #2F9E63 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    box-shadow: 0 2px 10px rgba(52, 211, 153, 0.25) !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}}
div[data-testid="stFormSubmitButton"] button p {{
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
}}
div[data-testid="stFormSubmitButton"] button:hover {{
    background: #38B26F !important;
    background-color: #38B26F !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 18px rgba(52, 211, 153, 0.35) !important;
}}
div[data-testid="stFormSubmitButton"] button:active {{
    transform: scale(0.98) !important;
}}
/* Result card with dark forest tint (#163326) */
.result-card {{
    margin-top: 1.35rem;
    padding: 1.6rem 2rem;
    background: {COLORS["result_bg"]} !important;
    background-color: {COLORS["result_bg"]} !important;
    border: 1px solid {COLORS["border"]} !important;
    border-radius: 16px !important;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.35) !important;
}}
.result-crop {{
    font-size: 2rem;
    font-weight: 700;
    margin: 0.2rem 0 0.4rem 0;
    color: {COLORS["text"]} !important;
}}
.result-desc {{
    margin: 0;
    font-size: 0.95rem;
    color: {COLORS["muted"]} !important;
}}
[data-testid="stProgress"] > div > div > div > div {{
    background: {COLORS["green"]} !important;
}}
/* Subtle bordered disclaimer card */
.disclaimer-card {{
    margin-top: 1.35rem;
    padding: 0.95rem 1.35rem;
    font-size: 0.84rem;
    line-height: 1.5;
    color: {COLORS["muted"]} !important;
}}
.disclaimer-card strong {{
    color: {COLORS["text"]} !important;
}}
.app-footer {{
    margin-top: 0.9rem;
    text-align: center;
    font-size: 0.8rem;
    color: {COLORS["muted"]} !important;
}}
@media (max-width: 640px) {{
    [data-testid="stMainBlockContainer"], .block-container {{
        padding: 1rem 0.9rem 2rem 0.9rem !important;
    }}
    .hero-card, [data-testid="stForm"], .result-card {{
        padding: 1.2rem 1.1rem !important;
    }}
    .hero-title {{
        font-size: 26px !important;
    }}
}}
</style>"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 4. Header Card
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge"><span class="hero-dot"></span> Precision Agriculture ML</div>
        <h1 class="hero-title">🌱 Crop Recommendation System</h1>
        <p class="hero-subtitle">
            Enter your soil nutrient levels and local weather conditions below to receive a
            machine learning crop recommendation.
        </p>
        <div class="hero-accent-line"></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(
        f"Model file not found at `{MODEL_PATH}`. "
        "Please run `notebooks/crop_analysis.ipynb` first to generate `crop_model.joblib`."
    )
    st.stop()

model = load_model()

# ---------------------------------------------------------------------------
# 5. Input Form (preserves exact 7 inputs, defaults, limits, and feature order)
# ---------------------------------------------------------------------------
with st.form("crop_input_form"):
    st.markdown('<div class="section-label">Soil Nutrients</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_icon_label("🌿", "Nitrogen (N)")
        nitrogen = st.number_input(
            "Nitrogen (N)", min_value=0, max_value=200, value=90, step=1, label_visibility="collapsed"
        )
    with col2:
        render_icon_label("🧬", "Phosphorus (P)")
        phosphorus = st.number_input(
            "Phosphorus (P)", min_value=0, max_value=200, value=42, step=1, label_visibility="collapsed"
        )
    with col3:
        render_icon_label("🔋", "Potassium (K)")
        potassium = st.number_input(
            "Potassium (K)", min_value=0, max_value=250, value=43, step=1, label_visibility="collapsed"
        )
    with col4:
        render_icon_label("🧪", "Soil pH")
        ph = st.number_input(
            "Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1, label_visibility="collapsed"
        )

    st.markdown('<div class="section-label">Weather Conditions</div>', unsafe_allow_html=True)
    col5, col6, col7 = st.columns(3)
    with col5:
        render_icon_label("🌡️", "Temperature (°C)")
        temperature = st.number_input(
            "Temperature (°C)", min_value=0.0, max_value=55.0, value=21.0, step=0.5, label_visibility="collapsed"
        )
    with col6:
        render_icon_label("💧", "Humidity (%)")
        humidity = st.number_input(
            "Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, step=1.0, label_visibility="collapsed"
        )
    with col7:
        render_icon_label("☔", "Rainfall (mm)")
        rainfall = st.number_input(
            "Rainfall (mm)", min_value=0.0, max_value=500.0, value=200.0, step=5.0, label_visibility="collapsed"
        )

    submitted = st.form_submit_button("Recommend Crop", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# 6. Prediction & Result Area
# ---------------------------------------------------------------------------
if submitted:
    with st.spinner("Analyzing soil conditions..."):
        input_df = pd.DataFrame(
            [[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]],
            columns=FEATURE_COLUMNS,
        )
        prediction = model.predict(input_df)[0]

    crop_key = str(prediction).strip().lower()
    crop_emoji, crop_desc = CROP_INFO.get(
        crop_key,
        ("🌱", "Recommended based on your submitted soil nutrient and weather profile."),
    )
    predicted_crop = html.escape(str(prediction).title())

    st.markdown(
        f"""
        <div class="result-card">
            <div class="section-label">Recommended Crop</div>
            <div class="result-crop">{crop_emoji} {predicted_crop}</div>
            <p class="result-desc">{html.escape(crop_desc)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        top_indices = probs.argsort()[::-1][:3]
        st.markdown('<div class="section-label">Top 3 Model Confidence Scores</div>', unsafe_allow_html=True)
        for idx in top_indices:
            c_key = str(model.classes_[idx]).strip().lower()
            c_emoji = CROP_INFO.get(c_key, ("🌱", ""))[0]
            crop_name = str(model.classes_[idx]).title()
            confidence = float(probs[idx])
            st.write(f"{c_emoji} **{crop_name}** — {confidence * 100:.1f}%")
            st.progress(confidence)

# ---------------------------------------------------------------------------
# 7. Disclaimer Card
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="disclaimer-card">
        <strong>Disclaimer:</strong> Recommendations generated by this application are indicative
        and should be validated with local agricultural expertise before making farming decisions.
    </div>
    <div class="app-footer">Built with Python, scikit-learn &amp; Streamlit</div>
    """,
    unsafe_allow_html=True,
)
