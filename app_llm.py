# app_llm.py
import os
import re
import sqlite3
from typing import List, Dict, Tuple
import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI


# ---------- CONFIG ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

DB_PATH = "resumes.db"

# ---------- CANONICAL SKILLS ----------
CANONICAL_SKILLS = [
    "Python", "Java", "C++", "C", "JavaScript", "React", "Node.js",
    "SQL", "MongoDB", "AWS", "Docker", "Kubernetes", "HTML", "CSS",
    "TensorFlow", "PyTorch", "Git", "Linux"
]

# ---------- STREAMLIT PAGE SETUP ----------
st.set_page_config(page_title="AI Resume Screener (LLM)", page_icon="📄", layout="centered")
st.markdown("""
    <style>
        .css-18e3th9 { padding-top: 2rem; }
        .stTextArea textarea { font-size: 16px; }
        .stFileUploader > div { border-radius: 10px; padding: 10px; }
        .stDataFrame { border-radius: 10px; }
    </style>
""", unsafe_allow_html=True)

st.title("📄 AI Resume Screener — LLM Enhanced")
st.write("Upload resumes (PDF) and a job description. The app extracts structured fields, stores parsed results, and uses an LLM to score and justify matches (1–10).")

# ---------- UTIL: PDF TEXT EXTRACTION ----------
def extract_text_from_pdf(file) -> str:
    pdf = PdfReader(file)
    text = ""
    for page in pdf.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

# ---------- UTIL: CLEANING ----------
def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\r\n|\r', '\n', text)
    text = re.sub(r'\n{2,}', '\n', text)
    text = re.sub(r'\s+', ' ', text)  # collapse whitespace
    return text.strip()

# ---------- SIMPLE STRUCTURED PARSING ----------
SKILLS_PATTERNS = [
    r"skills[:\-]?\s*(.+)", 
    r"technical skills[:\-]?\s*(.+)",
    r"skills and technologies[:\-]?\s*(.+)"
]

EDU_PATTERNS = [
    r"(B\.?Tech|M\.?Tech|Bachelor|Master|Bachelors|MBA|B\.Sc|M\.Sc|University|College|Graduat)",
    r"(degree|graduat.*|cgpa|percentage)"
]

EXP_PATTERNS = [
    r"(experience[:\-]?\s*(.+))",
    r"(internship[:\-]?\s*(.+))",
    r"(worked at[:\-]?\s*(.+))",
    r"(projects[:\-]?\s*(.+))"
]

def extract_sections(text: str) -> Dict[str, List[str]]:
    text_low = text.lower()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    skills = []
    education = []
    experience = []

    # --- Skills extraction ---
    for ln in lines:
        for pat in SKILLS_PATTERNS:
            m = re.search(pat, ln, re.I)
            if m:
                found = m.group(1)
                tokens = re.split(r'[,\|;/•\t]', found)
                tokens = [t.strip() for t in tokens if len(t.strip()) > 1]
                skills.extend(tokens)

    for skill in CANONICAL_SKILLS:
        if re.search(rf"\b{skill.lower()}\b", text_low):
            skills.append(skill)

    skills = sorted(list(dict.fromkeys([s.strip().capitalize() for s in skills])))

    # --- Education extraction ---
    degrees = ["B.Tech", "M.Tech", "Bachelor", "Master", "MBA", "B.Sc", "M.Sc", "University", "College"]
    for ln in lines:
        for degree in degrees:
            if degree.lower() in ln.lower():
                education.append(ln.strip())
                break
    education = sorted(list(dict.fromkeys(education)))

    # --- Experience extraction ---
    exp_keywords = ["intern", "developer", "engineer", "worked at", "project", "experience"]
    for ln in lines:
        for kw in exp_keywords:
            if kw.lower() in ln.lower():
                experience.append(ln.strip())
                break
    experience = sorted(list(dict.fromkeys(experience)))

    return {"skills": skills[:30], "education": education[:10], "experience": experience[:10]}

# ---------- LLM MATCHING (OpenAI) ----------
def build_llm_prompt(job_description: str, resume_text: str) -> str:
    prompt = f"""You are an HR assistant. Compare the resume to the job description below.
Task:
1) Rate the candidate's fit for this role from 1 to 10 (10 = perfect fit). Return only "Score: X" on one line where X is integer 1-10.
2) Then provide a short justification: list matched skills, missing skills or gaps, and a brief recommendation.
Return the response in this exact format:

Score: <integer 1-10>
Justification:
- Matched: ...
- Gaps: ...
- Recommendation: ...

Job Description:
{job_description}

Resume:
{resume_text}
"""
    return prompt

def call_llm_get_score_and_justification(job_description: str, resume_text: str) -> Tuple[int, str]:
    if not client:
        baseline_score = int(min(10, max(1, round(10 * tfidf_similarity_score(job_description, resume_text)))))
        justification = "LLM API key not provided. Provided baseline TF-IDF similarity as score."
        return baseline_score, justification

    prompt_text = build_llm_prompt(job_description, resume_text)
    try:
        resp = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt_text}],
            max_tokens=400,
            temperature=0.0
        )
        content = resp.choices[0].message.content.strip()
    except Exception as e:
        try:
            resp = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt_text}],
                max_tokens=400,
                temperature=0.0
            )
            content = resp.choices[0].message.content.strip()
        except Exception as e2:
            baseline_score = int(min(10, max(1, round(10 * tfidf_similarity_score(job_description, resume_text)))))
            justification = f"LLM call failed: {e2}. Returning baseline TF-IDF score."
            return baseline_score, justification

    # Extract score from response
    score_match = re.search(r"Score\s*:\s*([0-9]+)", content, re.I)
    if score_match:
        score_val = int(score_match.group(1))
    else:
        num_match = re.search(r"\b([1-9]|10)\b", content)
        score_val = int(num_match.group(1)) if num_match else int(min(10, max(1, round(10 * tfidf_similarity_score(job_description, resume_text)))))

    return score_val, content

# ---------- TF-IDF baseline ----------
def tfidf_similarity_score(job_description: str, resume_text: str) -> float:
    docs = [job_description, resume_text]
    vectorizer = TfidfVectorizer().fit_transform(docs)
    sims = cosine_similarity(vectorizer[0:1], vectorizer[1:2]).flatten()
    return float(sims[0])

# ---------- DB UTIL ----------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS resumes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT,
        skills TEXT,
        education TEXT,
        experience TEXT,
        raw_text TEXT,
        llm_score INTEGER,
        llm_justification TEXT,
        tfidf_score REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    conn.close()

def save_to_db(record: Dict):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO resumes (filename, skills, education, experience, raw_text, llm_score, llm_justification, tfidf_score)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record.get("filename"),
        ", ".join(record.get("skills", [])),
        " | ".join(record.get("education", [])),
        " | ".join(record.get("experience", [])),
        record.get("raw_text"),
        record.get("llm_score"),
        record.get("llm_justification"),
        record.get("tfidf_score")
    ))
    conn.commit()
    conn.close()

# ---------- UI INPUTS ----------
st.subheader("📝 Job Description")
job_description = st.text_area("Enter job description here...", height=180)

st.subheader("📂 Upload Resumes (PDF)")
uploaded_files = st.file_uploader("Upload multiple PDF files", type=["pdf"], accept_multiple_files=True)

# Init DB
init_db()

# ---------- PROCESSING ----------
if uploaded_files and job_description:
    st.subheader("📊 Analyzing resumes (LLM + Baseline)")
    with st.spinner("Processing..."):
        results_list = []
        for file in uploaded_files:
            raw_text = extract_text_from_pdf(file)
            raw_text = clean_text(raw_text)
            sections = extract_sections(raw_text)
            tfidf_score = tfidf_similarity_score(job_description, raw_text)

            llm_score, llm_justification = call_llm_get_score_and_justification(job_description, raw_text)

            record = {
                "filename": file.name,
                "skills": sections.get("skills", []),
                "education": sections.get("education", []),
                "experience": sections.get("experience", []),
                "raw_text": raw_text[:10000],
                "llm_score": llm_score,
                "llm_justification": llm_justification,
                "tfidf_score": tfidf_score
            }
            save_to_db(record)
            results_list.append(record)

        results_df = pd.DataFrame(results_list)
        results_df = results_df.sort_values(by=["llm_score", "tfidf_score"], ascending=False)

    # Display results
    for _, row in results_df.iterrows():
        st.markdown(f"### 📌 {row['filename']}")
        st.metric(label="LLM Match Score (1-10)", value=int(row['llm_score']))
        st.write(f"**TF-IDF baseline (0-1):** {row['tfidf_score']:.3f}")

        with st.expander("See justification and extracted sections"):
            st.write("**LLM Justification:**")
            st.write(row['llm_justification'])
            st.write("---")

            st.write("**Extracted Skills:**")
            st.write(", ".join(row['skills']) if row['skills'] else "None found")

            st.write("**Education snippets:**")
            if row['education']:
                for edu in row['education']:
                    st.markdown(f"- {edu}")
            else:
                st.write("None found")

            st.write("**Experience snippets:**")
            if row['experience']:
                for exp in row['experience']:
                    st.markdown(f"- {exp}")
            else:
                st.write("None found")

    # Show summary table & download
    df_out = results_df[["filename", "llm_score", "tfidf_score"]].rename(columns={"filename":"Resume","llm_score":"LLM_Score","tfidf_score":"TFIDF_Score"})
    st.subheader("Summary Table")
    st.dataframe(df_out)

    st.download_button(
        label="📥 Download Results as CSV",
        data=df_out.to_csv(index=False).encode("utf-8"),
        file_name="resume_rankings_llm.csv",
        mime="text/csv"
    )

else:
    st.info("Upload at least one PDF resume and enter a job description to start analysis.")
