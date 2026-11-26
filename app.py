import re
import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer, util

# Skill bank for automated gap detection
SKILL_BANK = {
    "python", "java", "c++", "sql", "javascript", "html", "css", "react",
    "node.js", "git", "github", "docker", "aws", "azure", "machine learning",
    "deep learning", "nlp", "data analysis", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "tableau", "power bi", "excel", "mongodb",
    "postgresql", "mysql", "rest api", "flask", "fastapi", "django", "streamlit",
    "data structures", "algorithms", "linux", "spark", "hadoop"
}

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()

def calculate_semantic_score(resume_text, jd_text):
    resume_emb = model.encode(resume_text, convert_to_tensor=True)
    jd_emb = model.encode(jd_text, convert_to_tensor=True)
    similarity = util.cos_sim(resume_emb, jd_emb).item()
    return round(max(0.0, min(100.0, similarity * 100)), 2)

def extract_skills(text):
    cleaned = re.sub(r"[^a-z0-9+#.\s]", " ", text.lower())
    found = set()
    for skill in SKILL_BANK:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, cleaned):
            found.add(skill)
    return found

# --- User Interface ---
st.set_page_config(page_title="Semantic AI ATS Matcher", layout="centered")
st.title("Semantic AI Resume & Job Matcher")
st.caption("Evaluate resume alignment using Transformer embeddings and skill-gap analysis.")

col1, col2 = st.columns(2)
with col1:
    uploaded_resume = st.file_uploader("1. Upload Resume (PDF)", type=["pdf"])
with col2:
    target_role = st.text_input("2. Target Role Title (Optional)", placeholder="e.g., Data Analyst Intern")

job_description = st.text_area("3. Paste Job Description", height=220, placeholder="Paste the full job description here...")

if st.button("Analyze Resume", type="primary"):
    if uploaded_resume is None or not job_description.strip():
        st.warning("Please upload a PDF resume and paste a job description.")
    else:
        with st.spinner("Encoding documents & analyzing skill gaps..."):
            resume_text = extract_text_from_pdf(uploaded_resume)
            
            if not resume_text:
                st.error("Could not extract text from this PDF. Ensure it is not a scanned image.")
            else:
                score = calculate_semantic_score(resume_text, job_description)
                resume_skills = extract_skills(resume_text)
                jd_skills = extract_skills(job_description)
                
                matched_skills = sorted(resume_skills.intersection(jd_skills))
                missing_skills = sorted(jd_skills - resume_skills)

                st.divider()
                st.subheader(f"Semantic Match Score: {score}%")
                st.progress(int(score))

                if score >= 75:
                    st.success("Strong alignment with the job description.")
                elif score >= 50:
                    st.warning("Moderate alignment. Adding missing keywords and tailoring bullet points will improve your score.")
                else:
                    st.error("Low alignment. Significant domain or skill gap detected.")

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Matched Skills**")
                    if matched_skills:
                        for s in matched_skills:
                            st.write(f"- {s.upper()}")
                    else:
                        st.write("No exact technical skill overlaps found.")

                with c2:
                    st.markdown("**Missing Skills (Add if applicable)**")
                    if missing_skills:
                        for s in missing_skills:
                            st.write(f"- {s.upper()}")
                    else:
                        st.write("All detected JD skills are present!")

                report_text = (
                    f"ATS SEMANTIC ANALYSIS REPORT\n"
                    f"Target Role: {target_role or 'Not Specified'}\n"
                    f"Semantic Match Score: {score}%\n\n"
                    f"Matched Skills: {', '.join(matched_skills) if matched_skills else 'None'}\n"
                    f"Missing Skills: {', '.join(missing_skills) if missing_skills else 'None'}\n"
                )
                st.download_button(
                    label="Download Analysis Report (.txt)",
                    data=report_text,
                    file_name="ats_analysis_report.txt",
                    mime="text/plain"
                )