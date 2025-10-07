import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset
df = pd.read_csv("new_dataset.csv")

# Convert duration if needed
if 'duration_sec' not in df.columns and 'duration_min_sec' in df.columns:
    def time_to_seconds(t):
        try:
            mins, secs = str(t).split(':')
            return int(mins) * 60 + int(secs)
        except:
            return np.nan
    df['duration_sec'] = df['duration_min_sec'].apply(time_to_seconds)

# Extract day of week
if 'day_of_week' not in df.columns:
    date_col = 'published_at' if 'published_at' in df.columns else 'date'
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df['day_of_week'] = df[date_col].dt.day_name()

# Drop missing values
df = df.dropna(subset=['category_name', 'views', 'likes', 'comments_count',
                       'engagement_rate', 'duration_sec', 'day_of_week'])

# Define features and targets
features = ['category_name', 'likes', 'comments_count', 'duration_sec', 'day_of_week']
target_views = 'views'
target_engage = 'engagement_rate'

X = df[features].copy()
y_views = df[target_views]
y_engage = df[target_engage]

# Encode categories
le = LabelEncoder()
X['category_name'] = le.fit_transform(X['category_name'].astype(str))

categorical_features = ['day_of_week']
numerical_features = ['category_name', 'likes', 'comments_count', 'duration_sec']

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

X_processed = preprocessor.fit_transform(X)

# Split data
X_train, X_test, yv_train, yv_test = train_test_split(X_processed, y_views, test_size=0.2, random_state=42)
_, _, ye_train, ye_test = train_test_split(X_processed, y_engage, test_size=0.2, random_state=42)

# Train models
views_model = RandomForestRegressor(random_state=42)
engage_model = RandomForestRegressor(random_state=42)

views_model.fit(X_train, yv_train)
engage_model.fit(X_train, ye_train)

# Evaluate
print("📊 Model Performance:")
print("Views  -> R²:", round(r2_score(yv_test, views_model.predict(X_test)), 3))
print("Engage -> R²:", round(r2_score(ye_test, engage_model.predict(X_test)), 3))
print("MAE (Views):", round(mean_absolute_error(yv_test, views_model.predict(X_test)), 2))
print("MAE (Engage):", round(mean_absolute_error(ye_test, engage_model.predict(X_test)), 4))

# Save models
with open("model_pipeline.pkl", "wb") as f:
    pickle.dump((preprocessor, le, views_model, engage_model), f)

print("✅ Model pipeline saved successfully!")
