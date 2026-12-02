# Resume vs JD Matcher

Upload your resume (PDF or DOCX) and paste a job description. The app shows a skill match percentage, which skills you already have, which skills are missing, and a text similarity score.

## Features
- Upload a resume as PDF or DOCX (up to 10 MB) and preview it in a popup
- Skill Match %: how many of the skills asked in the JD are found in the resume
- Matched skills, missing skills, and AI skills worth learning
- Text similarity score using TF-IDF and cosine similarity

## How it works
1. **Text cleaning:** lowercase, remove punctuation and stopwords
2. **TF-IDF:** written from scratch in plain Python (no scikit-learn)
3. **Cosine similarity:** written from scratch to compare the resume and the JD
4. **Skill matching:** a list of about 28 AI and software skills with aliases (for example, "ml" means Machine Learning)

## Tech stack
Python, Streamlit, pypdf, python-docx, PyMuPDF

## Run locally
```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Limitations and future work
- Matching is keyword based, so it does not understand meaning. I plan to add sentence embeddings.
- The skill list is fixed and can be extended.
