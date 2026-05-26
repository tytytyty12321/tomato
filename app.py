import streamlit as st
import pandas as pd
import joblib
import time

# 1. 페이지 설정 (제목, 아이콘, 레이아웃)
st.set_page_config(
    page_title="SmartFarm AI Predictor",
    page_icon="🌱",
    layout="wide"
)

# 2. 커스텀 CSS로 스타일링 (버튼, 배경, 폰트 등)
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #2E7D32;
        color: white;
        font-weight: bold;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 15px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. 모델 불러오기 함수
@st.cache_resource
def load_my_model():
    return joblib.load("tomato_model.pkl")

rf_model = load_my_model()

# --- 사이드바: 프로젝트 정보 ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2164/2164832.png", width=100)
    st.title("Project Info")
    st.info("""
    **스마트팜 착과율 예측 시스템**
    - **Model:** Random Forest Regressor
    - **Target:** 방울토마토 착과율 (%)
    - **Variables:** 온도, 습도, CO2
    """)
    st.divider()
    st.caption("© 2024 SmartFarm AI Lab")

# --- 메인 화면 ---
st.title("🌱 SmartFarm Precision Agriculture")
st.markdown("#### 센서 데이터를 입력하여 실시간 **착과율(Fruit Set Rate)**을 예측하세요.")

st.divider()

# 입력 구역을 3개 컬럼으로 나누어 배치
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🌡️ Temperature")
    temp = st.slider("내부 온도 (°C)", -10.0, 50.0, 25.0, step=0.1)

with col2:
    st.markdown("### 💧 Humidity")
    humidity = st.slider("내부 습도 (%)", 0.0, 100.0, 60.0, step=0.1)

with col3:
    st.markdown("### 💨 Carbon Dioxide")
    co2 = st.number_input("내부 CO2 (ppm)", 0, 2000, 400, step=10)

st.write("") # 공백 추가

# 데이터 프레임 변환
input_data = pd.DataFrame([[temp, humidity, co2]], columns=['내부온도', '내부습도', '내부CO2'])

# 예측 버튼 및 결과 출력
if st.button("🚀 실시간 착과율 예측 실행"):
    with st.spinner('AI 모델이 데이터를 분석 중입니다...'):
        time.sleep(1) # 시각적 효과를 위한 짧은 대기
        predicted = rf_model.predict(input_data)
        
    # 결과 섹션 디자인
    st.balloons()
    st.markdown("---")
    
    res_col1, res_col2 = st.columns([1, 2])
    
    with res_col1:
        st.metric(label="📊 예상 착과율", value=f"{predicted[0]:.1f}%")
        
    with res_col2:
        if predicted[0] >= 80:
            st.success("✅ **생육 환경 매우 우수:** 현재 환경이 토마토 결실에 최적화되어 있습니다.")
        elif predicted[0] >= 50:
            st.warning("⚠️ **주의 필요:** 환경 최적화를 통해 착과율을 더 높일 수 있습니다.")
        else:
            st.error("🚨 **위험 수준:** 내부 환경(온도/습도/CO2) 조절이 즉시 필요합니다.")

# 하단 가이드
with st.expander("ℹ️ 데이터 입력 가이드"):
    st.write("""
    - **내부온도:** 토마토는 야간 15-18도, 주간 25-28도에서 가장 잘 자랍니다.
    - **내부습도:** 60-80% 사이를 유지하는 것이 착과에 유리합니다.
    - **내부CO2:** 광합성을 위해 400-1000ppm 사이의 농도가 권장됩니다.
    """)