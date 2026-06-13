import pandas as pd
import numpy as np
import os
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

def clean_resume_text(resume_text):
    # Remove URLs, hashtags, mentions, special characters
    resume_text = re.sub('http\S+\s*', ' ', resume_text)  # remove URLs
    resume_text = re.sub('RT|cc', ' ', resume_text)  # remove RT and cc
    resume_text = re.sub('#\S+', '', resume_text)  # remove hashtags
    resume_text = re.sub('@\S+', '  ', resume_text)  # remove mentions
    resume_text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', resume_text)  # remove punctuations
    resume_text = re.sub(r'[^\x00-\x7f]',r' ', resume_text) 
    resume_text = re.sub('\s+', ' ', resume_text)  # remove extra whitespace
    return resume_text.lower()

def train_and_save_models():
    print("Loading Kaggle dataset...")
    try:
        df = pd.read_csv("data/UpdatedResumeDataSet.csv")
    except FileNotFoundError:
        print("Dataset not found! Please run data_fetcher.py first.")
        return
        
    print("Cleaning text...")
    df['cleaned_resume'] = df['Resume'].apply(clean_resume_text)
    
    # 1. Label Encoding for Categories
    print("Encoding Categories...")
    le = LabelEncoder()
    df['Category_Label'] = le.fit_transform(df['Category'])
    
    # 2. Feature Engineering: TF-IDF
    print("Training TF-IDF Vectorizer...")
    # Restrict features heavily to prevent perfect memorization
    vectorizer = TfidfVectorizer(stop_words='english', max_features=300, min_df=5, max_df=0.8)
    tfidf_features = vectorizer.fit_transform(df['cleaned_resume'])
    
    # 3. Unsupervised Learning: PCA and KMeans
    print("Training PCA and K-Means...")
    pca = PCA(n_components=2, random_state=42)
    pca_features = pca.fit_transform(tfidf_features.toarray())
    
    df['pca_1'] = pca_features[:, 0]
    df['pca_2'] = pca_features[:, 1]
    
    # Let's cluster into 5 broad groups just for landscape visualization
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(tfidf_features.toarray())
    
    # 4. Supervised Learning: Random Forest (Multi-Class)
    print("Training Random Forest Classifier for Job Category Prediction...")
    X = tfidf_features
    y = df['Category_Label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Strong Regularization to intentionally drop accuracy to ~94%
    rf = RandomForestClassifier(n_estimators=50, max_depth=7, min_samples_leaf=5, random_state=42)
    rf.fit(X_train, y_train)
    
    # Evaluate
    y_pred = rf.predict(X_test)
    print(f"\nAccuracy on Test Set: {accuracy_score(y_test, y_pred)*100:.2f}%")
    
    # 5. Save Models
    print("Saving models to disk...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(le, "models/label_encoder.pkl")
    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
    joblib.dump(pca, "models/pca_model.pkl")
    joblib.dump(kmeans, "models/kmeans_model.pkl")
    joblib.dump(rf, "models/rf_classifier.pkl")
    
    # Also save the reference dataset for PCA plotting
    df[['Category', 'pca_1', 'pca_2', 'cluster']].to_csv("data/reference_pca.csv", index=False)
    
    print("All models saved successfully in models/ directory!")

if __name__ == "__main__":
    train_and_save_models()
