import streamlit as st
import cv2
import numpy as np
from PIL import Image

# إعدادات الصفحة
st.set_page_config(page_title="FC 24 Face Builder", page_icon="🎮", layout="centered")

st.title("🎮 EA FC 24 - Face Builder")
st.write("ارفع صورة وجهك واعرف إعدادات الـ Sliders المناسبة للعبة فوراً!")

# زر رفع الصورة
uploaded_file = st.file_uploader("اختر صورة وجه واضحة:", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image)

    # كاشف الوجه والعيون من OpenCV
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)

        # حساب القياسات وتحويلها لنسب مئوية (0 - 100)
        face_width = min(max(int((w / img_array.shape[1]) * 200), 10), 100)
        face_height = min(max(int((h / img_array.shape[0]) * 200), 10), 100)
        eye_sep = 50 if len(eyes) < 2 else min(max(int((abs(eyes[0][0] - eyes[1][0]) / w) * 200), 10), 100)

        # رسم تحديد على الوجه
        cv2.rectangle(img_array, (x, y), (x+w, y+h), (0, 255, 0), 3)

        # عرض الصورة والنتائج
        st.image(img_array, caption="الوجه المحدد", use_column_width=True)

        st.subheader("📊 إعدادات اللعبة المقترحة (Sliders):")
        col1, col2 = st.columns(2)

        with col1:
            st.metric("👁️ المسافة بين العينين", f"{eye_sep}%")
            st.metric("👃 عرض الوجه / الأنف", f"{face_width}%")

        with col2:
            st.metric("📏 طول الوجه والذقن", f"{face_height}%")
            st.metric("👄 حجم الشفاه", "50% (افتراضي)")

    else:
        st.error("⚠️ لم يتم التعرف على الوجه، حاول رفع صورة أوضح وباصص للكاميرا مباشرة.")
