import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# تحميل الموديل
model = tf.keras.models.load_model("final_chest_xray.keras")

# أسماء الفئات والألوان
class_names = ["COVID" , "Normal", "Pneumonia" ]
class_colors = {"COVID": "red","Normal": "green", "Pneumonia": "gold", }  # أخضر / أصفر / أحمر

# إعداد واجهة Streamlit
st.title("🩻 Chest X-Ray Classification")
st.write("نظام لتصنيف صور الأشعة (COVID /Normal / Pneumonia  ) باستخدام VGG16")

# رفع صورة
uploaded_file = st.file_uploader("ارفع صورة X-ray", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # عرض الصورة
    st.image(uploaded_file, caption="الصورة المدخلة", use_column_width=True)

    # تجهيز الصورة للتنبؤ
    img = image.load_img(uploaded_file, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # التنبؤ
    prediction = model.predict(img_array)[0]
    class_idx = np.argmax(prediction)
    class_name = class_names[class_idx]
    confidence = prediction[class_idx] * 100

    # عرض النتيجة الرئيسية باللون المناسب
    st.markdown(
        f"<h3 style='color:{class_colors[class_name]};'>Predicted: {class_name} ({confidence:.2f}%)</h3>",
        unsafe_allow_html=True
    )

    # عرض احتمالية كل فئة مع اللون
    st.write("احتمالية كل فئة:")
    for i, name in enumerate(class_names):
        st.markdown(
            f"<span style='color:{class_colors[name]};'>{name}: {prediction[i]*100:.2f}%</span>",
            unsafe_allow_html=True
        )
