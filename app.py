import streamlit as st
import pandas as pd
import pickle

# Load trained models
with open("model_pipeline.pkl", "rb") as f:
    preprocessor, le, views_model, engage_model = pickle.load(f)

# Streamlit app title
st.set_page_config(page_title="Brand Performance Predictor", page_icon="🎯")
st.title("🎯 Brand Collaboration Performance Predictor")
st.markdown("Predict **Views** and **Engagement Rate** based on your advertisement details.")

# User inputs
category = st.selectbox(
    "Category",
    ["Education", "Entertainment", "People & Blogs"]
)

likes = st.number_input("Expected Likes", min_value=0, step=10)
comments = st.number_input("Expected Comments", min_value=0, step=1)
duration = st.number_input("Expected Duration (in seconds)", min_value=0, step=5)
day = st.selectbox(
    "Day of Week",
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)

# Predict button
if st.button("🔍 Predict"):
    category_map = {
        'education': 'Education',
        'entertainment': 'Entertainment',
        'people & blogs': 'People & Blogs',
        'people and blogs': 'People & Blogs'
    }

    mapped_category = category_map.get(category.lower(), 'Education')

    if mapped_category in le.classes_:
        encoded_category = le.transform([mapped_category])[0]
    else:
        encoded_category = le.transform([le.classes_[0]])[0]

    # Create DataFrame for input
    new_data = pd.DataFrame([{
        'category_name': encoded_category,
        'likes': likes,
        'comments_count': comments,
        'duration_sec': duration,
        'day_of_week': day
    }])

    # Preprocess input
    new_processed = preprocessor.transform(new_data)

    # Predictions
    pred_views = views_model.predict(new_processed)[0]
    pred_engage = engage_model.predict(new_processed)[0]

    # Results
    st.success("🎬 **Predicted Brand Performance**")
    st.metric(label="Predicted Views", value=f"{pred_views:,.0f}")
    st.metric(label="Predicted Engagement Rate", value=f"{pred_engage:.4f}")
