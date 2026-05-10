import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np # Used for np.nan if needed, though fillna handles it

# --- Configuration ---
INPUT_CSV_FILE = 'Quotes.csv'
OUTPUT_CSV_FILE = 'tfidf_extracting.csv'
TEXT_COLUMN = 'Quote' # Column containing the text to vectorize

# --- TF-IDF Vectorizer Parameters (can be tuned) ---
TFIDF_PARAMS = {
    'stop_words': 'english',
    'ngram_range': (1, 2),      # Consider unigrams and bigrams
    'min_df': 2,                # Ignore terms that appear in less than 3 documents
    'max_df': 0.95,              # Ignore terms that appear in more than 90% of documents
    'max_features': 5000,       # Limit the number of features to the top 5000
    'sublinear_tf': True,       # Apply sublinear TF scaling (e.g., replace tf with 1 + log(tf))
    'lowercase': True     # Convert all text to lowercase
}

def main():
    # --- 1. Load the Dataset ---
    try:
        print(f"Loading dataset from '{INPUT_CSV_FILE}'...")
        df = pd.read_csv(INPUT_CSV_FILE)
    except FileNotFoundError:
        print(f"Error: '{INPUT_CSV_FILE}' not found. Please ensure the file is in the correct directory.")
        return
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # --- 2. Data Preprocessing ---
    # Ensure the text column exists
    if TEXT_COLUMN not in df.columns:
        print(f"Error: The CSV must contain the column: '{TEXT_COLUMN}'.")
        return

    # Handle missing values in the text column (e.g., fill with an empty string)
    # TF-IDF Vectorizer will handle empty strings appropriately (they won't generate features)
    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna('')
    print(f"Preprocessing complete. Found {len(df)} quotes.")

    # --- 3. TF-IDF Feature Extraction ---
    print("Initializing TF-IDF Vectorizer...")
    tfidf_vectorizer = TfidfVectorizer(**TFIDF_PARAMS)

    print(f"Fitting TF-IDF to the '{TEXT_COLUMN}' column...")
    # Fit the vectorizer and transform the text data
    tfidf_matrix = tfidf_vectorizer.fit_transform(df[TEXT_COLUMN])
    
    # Get the feature names (the words/n-grams that form the columns)
    feature_names = tfidf_vectorizer.get_feature_names_out()
    print(f"TF-IDF extraction complete. Number of features: {len(feature_names)}")

    # --- 4. Convert to DataFrame ---
    # The tfidf_matrix is a sparse matrix. Convert it to a dense DataFrame.
    # This can be memory-intensive for very large datasets and many features.
    print("Converting TF-IDF matrix to DataFrame...")
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names)

    # Optional: Add an ID column or other relevant columns from the original DataFrame if needed
    # For example, if you want to keep the original index or an ID:
    # tfidf_df.insert(0, 'original_index', df.index)
    # Or if you have a unique quote ID:
    # if 'quote_id' in df.columns:
    #     tfidf_df.insert(0, 'quote_id', df['quote_id'])

    # --- 5. Save to CSV ---
    try:
        print(f"Saving TF-IDF features to '{OUTPUT_CSV_FILE}'...")
        tfidf_df.to_csv(OUTPUT_CSV_FILE, index=False)
        print(f"Successfully saved TF-IDF features to '{OUTPUT_CSV_FILE}'.")
    except Exception as e:
        print(f"Error saving TF-IDF features to CSV: {e}")

if __name__ == '__main__':
    main()
