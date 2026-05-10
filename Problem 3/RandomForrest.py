import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import re # For cleaning text
from datetime import datetime

# Load the dataset
try:
    df = pd.read_csv('Quotes.csv')
except FileNotFoundError:
    print("Error: 'Quotes.csv' not found. Please ensure the file is in the correct directory.")
    exit()

# --- Data Cleaning and Preprocessing --- 
# Select relevant columns
required_cols = ['Quote', 'Tacgia', 'Namsinh'] # Reverted to birth_date
if not all(col in df.columns for col in required_cols):
    print(f"Error: The CSV must contain the columns: {', '.join(required_cols)}.")
    exit()

df = df[required_cols].copy()
df.dropna(subset=['Tacgia', 'Quote', 'Namsinh'], inplace=True)

# Feature Engineering: Extract birth year
def extract_year(date_str):
    if pd.isna(date_str) or not isinstance(date_str, str):
        return np.nan
    match = re.search(r'\b(\d{4})\b', date_str) # Look for a 4-digit year
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return np.nan
    return np.nan

df['Namsinh'] = df['Namsinh'].apply(extract_year)

# Define feature columns
feature_columns = ['Quote', 'Namsinh']

# Filter authors: Keep only authors with at least 1 quote # MODIFIED COMMENT
author_counts = df['Tacgia'].value_counts()
authors_to_keep = author_counts[author_counts >= 2].index # MODIFIED LINE
df = df[df['Tacgia'].isin(authors_to_keep)]

# Drop rows where birth_year could not be extracted after filtering
df.dropna(subset=['Namsinh'], inplace=True)
df['Namsinh'] = df['Namsinh'].astype(int)

if df.shape[0] < 10:
    print("Error: Not enough data after filtering and processing. Need more data for reliable modeling.")
    exit()

# Define features (X) and target (y)
X = df[feature_columns]
y = df['Tacgia']

# Encode the target variable
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# --- Feature Extraction and Transformation --- 

# Text feature extraction: TF-IDF
text_transformer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1, 2),
    min_df=3, # Adjusted min_df
    max_df=0.9, # Adjusted max_df
    max_features=10000,
    lowercase=True
)


# Numerical feature transformer: Impute NaNs and scale
numerical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Create a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('text_features', text_transformer, 'Quote'),
        ('num_features', numerical_transformer, ['Namsinh'])
    ],
    remainder='drop'
)

# --- Model Training and Evaluation --- 

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=16, class_weight='balanced'))
])

# Split data
if len(np.unique(y_encoded)) > 1:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.25, random_state=16, stratify=y_encoded
    )
else:
    print("Warning: Only one class present. Cannot stratify or train a meaningful classifier.")
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.25, random_state=42)
    if len(np.unique(y_train)) < 2:
        print("Exiting: Training set has less than 2 classes.")
        exit()

model_to_evaluate = model_pipeline
model_to_evaluate.fit(X_train, y_train)
y_pred = model_to_evaluate.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f'\nModel Accuracy: {accuracy:.3f}')

print('\nClassification Report:')
unique_labels_in_eval = np.unique(np.concatenate((y_test, y_pred)))
target_names_for_report = [label_encoder.classes_[i] for i in unique_labels_in_eval if i < len(label_encoder.classes_)]

report = classification_report(
    y_test, 
    y_pred, 
    labels=unique_labels_in_eval, 
    target_names=target_names_for_report,
    zero_division=0
)
print(report)

# --- Show predictions on some Test Data Samples ---
print("\n--- Sample Predictions on Test Data ---")
true_authors_on_test = label_encoder.inverse_transform(y_test)
predicted_authors_on_test = label_encoder.inverse_transform(y_pred)

num_samples_to_show = min(10, len(X_test)) # Show up to 5 samples
if num_samples_to_show > 0:
    for i in range(num_samples_to_show):
        original_text_data = X_test.iloc[i]['Quote'] 
        original_birth_year = X_test.iloc[i]['Namsinh']
        true_author = true_authors_on_test[i]
        predicted_author = predicted_authors_on_test[i]
        
        print(f"\nSample {i+1}:")
        print(f"  Text: \"{original_text_data}\"")
        print(f"  Birth Year: {original_birth_year}")
        print(f"  True Author: {true_author}")
        print(f"  Predicted Author: {predicted_author}")
else:
    print("No samples in the test set to display.")

# Summary
print("\n=== SUMMARY ===")
print("=" * 30)
valid_authors = df['Tacgia'].unique().tolist()
print(f"Total authors: {len(valid_authors)}")
print(f"Total quotes: {len(df)}")
print(f"Model accuracy: {accuracy:.4f}")
# print(f"TF-IDF features: {X_tfidf.shape[1]}")

if accuracy < 0.5:
    print("\nLow accuracy suggestions:")
    print("- Try collecting more quotes per author")
    print("- Use longer text passages")
    print("- Filter authors with very few quotes")
