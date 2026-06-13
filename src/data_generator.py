import pandas as pd
import numpy as np
import os

def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    
    # We will define a standard job description for a "Data Scientist"
    job_description = "We are looking for a Data Scientist with experience in Machine Learning, Python, SQL, and Deep Learning. Must know scikit-learn, pandas, and AWS."
    
    # Generate mock resumes
    skills_pool = [
        "Python", "SQL", "Machine Learning", "Deep Learning", "scikit-learn", 
        "pandas", "AWS", "Java", "C++", "React", "Node.js", "Docker", "Kubernetes",
        "Excel", "Tableau", "PowerBI", "Marketing", "Sales", "Management", "Agile"
    ]
    
    resumes = []
    labels = []
    
    for _ in range(num_samples):
        # Pick 5-10 random skills for a resume
        num_skills = np.random.randint(5, 11)
        resume_skills = np.random.choice(skills_pool, size=num_skills, replace=False)
        resume_text = "Experienced professional skilled in " + ", ".join(resume_skills)
        
        # Determine if they get an interview based on overlap with job description
        # Keywords from job description:
        target_keywords = {"Machine Learning", "Python", "SQL", "Deep Learning", "scikit-learn", "pandas", "AWS"}
        overlap = len(set(resume_skills).intersection(target_keywords))
        
        # If they have 4 or more overlapping skills, they have a high chance of interview
        if overlap >= 4:
            interview = np.random.choice([1, 0], p=[0.8, 0.2])
        elif overlap >= 2:
            interview = np.random.choice([1, 0], p=[0.3, 0.7])
        else:
            interview = np.random.choice([1, 0], p=[0.05, 0.95])
            
        resumes.append(resume_text)
        labels.append(interview)
        
    df = pd.DataFrame({
        "resume_text": resumes,
        "job_description": [job_description] * num_samples,
        "interview_call": labels
    })
    
    # Save to data directory
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/synthetic_resumes.csv", index=False)
    print(f"Generated {num_samples} synthetic resumes. Saved to data/synthetic_resumes.csv")

if __name__ == "__main__":
    generate_synthetic_data()
