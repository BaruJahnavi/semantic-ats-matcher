# Semantic AI Resume & Job Matcher (ATS Analyzer)

An NLP-powered web application that evaluates resume-to-job-description compatibility using Transformer embeddings (`all-MiniLM-L6-v2`) and automated technical skill-gap detection.

## Features
- **Semantic Similarity Scoring:** Uses dense vector embeddings and Cosine Similarity to capture contextual alignment beyond exact keyword matching.
- **Automated Skill-Gap Extraction:** Identifies overlapping and missing technical skills between the candidate's resume and job description.
- **Downloadable Audit Report:** Exports a summary report for quick resume tailoring.

## Tech Stack
- Python, Streamlit, Sentence-Transformers (PyTorch), PyPDF2