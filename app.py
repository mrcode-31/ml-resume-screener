import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from src.pdf_parser import extract_text_from_pdf
from src.train_models import clean_resume_text

# Set page config
st.set_page_config(page_title="Kaggle ML Resume Screener", layout="wide")

st.title("🚀 Kaggle-Trained ML Resume Screener")
st.markdown("""
This application uses models trained on the **UpdatedResumeDataSet** from Kaggle.
- **NLP**: TF-IDF Vectorization & Text Cleaning
- **Supervised ML**: Random Forest predicts the specific **Job Category** (e.g., Data Science, HR)
- **Unsupervised ML**: PCA for mapping candidates against the Kaggle dataset
- **Screening**: Cosine Similarity against your custom Job Description
""")

# Check if models exist
if not os.path.exists("models/rf_classifier.pkl"):
    st.warning("Models not found! Please run `python src/data_fetcher.py` and `python src/train_models.py`.")
    st.stop()

# Load models once
@st.cache_resource
def load_models():
    le = joblib.load("models/label_encoder.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    pca = joblib.load("models/pca_model.pkl")
    kmeans = joblib.load("models/kmeans_model.pkl")
    rf = joblib.load("models/rf_classifier.pkl")
    ref_data = pd.read_csv("data/reference_pca.csv")
    return le, vectorizer, pca, kmeans, rf, ref_data

le, vectorizer, pca, kmeans, rf, ref_data = load_models()

# Inputs
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Job Description")
    job_desc = st.text_area("Paste the job description here to rank candidates:", height=200, 
                            value="We are looking for a Data Scientist with experience in Machine Learning, Python, SQL, and Deep Learning.")

with col2:
    st.subheader("2. Upload Resumes")
    uploaded_files = st.file_uploader("Upload PDF Resumes", type="pdf", accept_multiple_files=True)

if st.button("Analyze Candidates") and uploaded_files and job_desc:
    with st.spinner("Running ML models..."):
        results = []
        
        # Process Job Description for similarity matching
        jd_clean = clean_resume_text(job_desc)
        jd_tfidf = vectorizer.transform([jd_clean])
        
        for file in uploaded_files:
            # 1. Parse & Clean
            raw_text = extract_text_from_pdf(file)
            clean_text = clean_resume_text(raw_text)
            
            if len(clean_text) < 10:
                continue
                
            # 2. Vectorize
            resume_tfidf = vectorizer.transform([clean_text])
            
            # 3. Supervised ML: Predict Category
            pred_label = rf.predict(resume_tfidf)[0]
            predicted_category = le.inverse_transform([pred_label])[0]
            
            # Get probability/confidence of the prediction
            pred_probs = rf.predict_proba(resume_tfidf)[0]
            confidence = np.max(pred_probs)
            
            # 4. Unsupervised ML: PCA & Clustering
            pca_feats = pca.transform(resume_tfidf.toarray())
            pca_1, pca_2 = pca_feats[0][0], pca_feats[0][1]
            cluster = kmeans.predict(resume_tfidf.toarray())[0]
            
            # 5. Similarity Matching
            sim_score = cosine_similarity(resume_tfidf, jd_tfidf)[0][0]
            
            results.append({
                "Candidate File": file.name,
                "Predicted Role": predicted_category,
                "Confidence": f"{confidence * 100:.1f}%",
                "JD Match Score": round(sim_score, 3),
                "pca_1": pca_1,
                "pca_2": pca_2
            })
            
        if results:
            df_results = pd.DataFrame(results)
            # Sort by JD Match Score
            df_results = df_results.sort_values(by="JD Match Score", ascending=False).reset_index(drop=True)
            
            st.success("Analysis Complete!")
            
            st.subheader("🏆 Candidate Analysis & Ranking")
            st.dataframe(df_results[["Candidate File", "Predicted Role", "Confidence", "JD Match Score"]], use_container_width=True)
            
            # Visualization: PCA Scatter Plot
            st.subheader("🗺️ Candidate Landscape vs Kaggle Dataset")
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Plot reference Kaggle data (light gray to not distract)
            sns.scatterplot(data=ref_data.sample(min(1000, len(ref_data))), x='pca_1', y='pca_2', color='lightgray', alpha=0.5, label='Kaggle Baseline', ax=ax)
            
            # Plot new candidates (colored)
            sns.scatterplot(data=df_results, x='pca_1', y='pca_2', hue='Candidate File', s=150, edgecolor='black', linewidth=1.5, ax=ax)
            
            ax.set_title("Where do your candidates fit in the global talent pool?")
            st.pyplot(fig)
        else:
            st.error("No valid text extracted from the uploaded PDFs.")
