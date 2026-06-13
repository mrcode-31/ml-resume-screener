# 🚀 ML-Centric Resume Screener

An end-to-end Machine Learning application that automatically screens, categorizes, and ranks applicant resumes based on a given Job Description. 

This project was fine-tuned on the famous **Kaggle UpdatedResumeDataSet** (containing nearly 1,000 real-world resumes across 25 different job categories) to provide highly accurate, real-world predictions.

## ✨ Key Features
- **Job Role Prediction (Supervised ML):** Uses a highly optimized Multi-Class Random Forest Classifier to predict the specific job category of an uploaded resume (e.g., Data Science, HR, Web Designer) with over 93% accuracy.
- **Job Description Matching:** Calculates the Cosine Similarity between the uploaded resume and your custom Job Description using TF-IDF vectorization.
- **Candidate Landscape Visualization (Unsupervised ML):** Uses Principal Component Analysis (PCA) and K-Means Clustering to visually map your uploaded candidates against the global talent pool of 900+ real Kaggle applicants on a 2D scatter plot.
- **Automated Text Cleaning:** Built-in NLP pipeline that automatically strips URLs, hashtags, mentions, and special characters from messy PDF resumes.

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **Machine Learning:** Scikit-Learn (Random Forest, K-Means, PCA, TF-IDF)
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **PDF Parsing:** PyPDF2

---

## 💻 How to Run Locally

Follow these steps to run the application on your own machine.

### 1. Clone the Repository
```bash
git clone https://github.com/mrcode-31/ml-resume-screener.git
cd ml-resume-screener
```

### 2. Install Dependencies
Make sure you have Python installed. Then, install the required packages:
```bash
pip install -r requirements.txt
```

### 3. Fetch the Dataset & Train the Models
Before starting the app, you need to download the Kaggle data and train the Machine Learning models locally.
```bash
# Download the Kaggle dataset
python src/data_fetcher.py

# Train the ML models (TF-IDF, PCA, K-Means, Random Forest)
python src/train_models.py
```
*(Note: Training usually takes less than 10 seconds. You only need to run these commands once!)*

### 4. Start the Application
Launch the Streamlit web interface:
```bash
streamlit run app.py
```
The app will automatically open in your default web browser at `http://localhost:8501`.

---

## 🧪 How to Use the App
1. Paste a custom **Job Description** into the text box.
2. Upload one or more **PDF Resumes** using the file uploader.
3. Click **"Analyze Candidates"**.
4. The app will extract the text, predict the candidate's exact job role, score them against your JD, and plot them on the clustering map!
