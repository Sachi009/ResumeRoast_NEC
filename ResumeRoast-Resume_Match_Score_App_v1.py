"""
ResumeRoast - Resume Match Score App (v1)
-------------------------------------------
Simple Streamlit app to compare a resume and a job description and
produce:
- Overall match score (0–100)
- Text similarity score
- Keyword coverage score
- Found and missing keywords

Run with:
    streamlit run resume_match_app.py
"""

# ============================================================
# 1. IMPORTS
# ============================================================

import re
from typing import List, Dict, Tuple

import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 2. TEXT PREPROCESSING
# ============================================================

def clean_text(text: str) -> str:
    """
    Basic text cleaning:
    - Lowercase
    - Collapse multiple spaces/newlines
    """
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# 3. CORE MATCHING LOGIC
# ============================================================

def get_text_similarity(resume: str, job: str) -> float:
    """
    TF-IDF + cosine similarity between resume and job description.
    Returns a value between 0 and 1.
    """
    docs = [resume, job]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(docs)
    sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return float(sim)


def extract_keywords(job_text: str, top_n: int = 25) -> List[str]:
    """
    Simple keyword extractor using TF-IDF across sentences.
    """
    if not job_text:
        return []

    sentences = re.split(r"[.!?\n]", job_text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        sentences = [job_text]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform(sentences)

    scores = np.asarray(tfidf.sum(axis=0)).ravel()
    terms = np.array(vectorizer.get_feature_names_out())

    top_idx = scores.argsort()[::-1][:top_n]
    keywords = terms[top_idx]

    # Filter out very short or numeric tokens
    keywords = [k for k in keywords if len(k) > 2 and not k.isdigit()]
    return keywords


def keyword_coverage(resume_text: str, keywords: List[str]) -> Dict:
    """
    Check what fraction of job keywords appear in the resume.
    """
    resume = resume_text.lower()
    found = []
    missing = []

    for kw in keywords:
        pattern = r"\b" + re.escape(kw.lower()) + r"\b"
        if re.search(pattern, resume):
            found.append(kw)
        else:
            missing.append(kw)

    coverage = (len(found) / len(keywords)) if keywords else 0.0
    return {
        "coverage": coverage,
        "found_keywords": found,
        "missing_keywords": missing,
    }


def compute_match(resume_raw: str, job_raw: str) -> Dict:
    """
    - Cleans text
    - Calculates text similarity (0–1)
    - Extracts keywords & coverage
    - Combines into final score (0–100)
    """
    resume = clean_text(resume_raw)
    job = clean_text(job_raw)

    similarity = get_text_similarity(resume, job)
    keywords = extract_keywords(job, top_n=25)
    kw_stats = keyword_coverage(resume, keywords)

    # UPDATED WEIGHTS:
    # Give more weight to keyword coverage so that
    # "all keywords present" feels like a strong match.
    weight_similarity = 0.4
    weight_keywords = 0.6

    final_score = weight_similarity * similarity + weight_keywords * kw_stats["coverage"]

    return {
        "similarity": similarity,
        "keyword_coverage": kw_stats["coverage"],
        "final_score": round(final_score * 100, 1),
        "found_keywords": kw_stats["found_keywords"],
        "missing_keywords": kw_stats["missing_keywords"],
    }


# ============================================================
# 4. INTERPRETATION LOGIC
# ============================================================

def interpret_score(similarity: float, coverage: float, final_score: float) -> Tuple[str, str, str]:
    """
    Return (label, message, style) given the scores.
    style is one of: 'success', 'info', 'warning', 'error'
    """
    sim_pct = similarity * 100
    cov_pct = coverage * 100
    score = final_score

    # Special case: all keywords covered but low similarity
    if cov_pct == 100 and sim_pct < 50:
        label = "Good skills match, wording can be improved"
        msg = (
            "You cover all the key skills from the job description, which is great. "
            "However, the phrasing in your resume is still quite different from the job post. "
            "Try mirroring some of the language and structure used in the job description."
        )
        return label, msg, "info"

    if score >= 85:
        label = "Excellent match"
        msg = (
            "Your resume is highly aligned with this job. Both the overall wording and the "
            "specific skills look very strong. You’re ready to apply."
        )
        style = "success"
    elif score >= 70:
        label = "Strong match"
        msg = (
            "This is a strong fit. You match most of the important skills and the language is "
            "reasonably close. A few small tweaks could make this resume outstanding for this role."
        )
        style = "info"
    elif score >= 55:
        label = "Moderate match"
        msg = (
            "You’re in the ballpark, but there’s clear room for improvement. "
            "Either some key skills are missing or the resume doesn’t closely reflect how the "
            "job description is written. Tailor bullets and add concrete achievements."
        )
        style = "warning"
    else:
        label = "Low match"
        msg = (
            "Right now this resume is not a strong fit for this job. Consider rewriting sections "
            "to highlight the required skills, add missing tools/technologies where genuine, and "
            "align your experience more clearly to the role."
        )
        style = "error"

    return label, msg, style


# ============================================================
# 5. STREAMLIT UI (IMPROVED LAYOUT)
# ============================================================

def build_ui():
    st.set_page_config(
        page_title="ResumeRoast – Match Analyzer",
        page_icon="🔥",
        layout="wide",
    )

    # Sidebar with instructions
    with st.sidebar:
        st.title("🔥 ResumeRoast")
        st.markdown(
            """
            **How to use**
            1. Paste your resume on the left.  
            2. Paste a job description on the right.  
            3. Click **“Analyze Match”** to get:
               - Overall match score  
               - Text similarity  
               - Keyword coverage  
               - Found vs missing skills  

            **Tip:**  
            Use real job descriptions from LinkedIn, Indeed, etc., and keep personal
            details out of the resume text for privacy.
            """
        )

    # Main title
    st.markdown(
        "<h1 style='text-align: center;'>🔥 ResumeRoast – Resume vs Job Match</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align: center; color: gray;'>Get an honest, data-backed view of how well your resume fits a specific job.</p>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Input columns
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("✍️ Paste Your Resume")
        resume_text = st.text_area(
            "",
            height=320,
            placeholder="Paste your resume text here (you can omit personal details).",
        )

    with col2:
        st.subheader("📌 Paste the Job Description")
        job_text = st.text_area(
            "",
            height=320,
            placeholder="Paste the full job description here from LinkedIn / Indeed / company site.",
        )

    st.markdown("")
    analyze = st.button("🔍 Analyze Match", use_container_width=True)

    if analyze:
        if not resume_text.strip() or not job_text.strip():
            st.warning("Please paste both resume and job description before analyzing.")
            return

        results = compute_match(resume_text, job_text)

        similarity_pct = results["similarity"] * 100
        coverage_pct = results["keyword_coverage"] * 100
        final_score = results["final_score"]

        # Summary section
        st.markdown("---")
        st.subheader("✅ Overall Match Score")

        col_main, col_side = st.columns([2, 1])

        with col_main:
            st.metric("Match Score", f"{final_score} / 100")
            st.progress(min(max(final_score / 100, 0), 1))

        # Interpretation
        label, msg, style = interpret_score(results["similarity"],
                                            results["keyword_coverage"],
                                            final_score)

        with col_side:
            st.markdown(f"**Verdict:** {label}")
            if style == "success":
                st.success(msg)
            elif style == "info":
                st.info(msg)
            elif style == "warning":
                st.warning(msg)
            else:
                st.error(msg)

        # Detailed scores
        st.markdown("### 📊 Score Breakdown")
        c1, c2 = st.columns(2)
        with c1:
            st.write(f"**Text Similarity:** {similarity_pct:.1f} / 100")
            st.caption(
                "How similar the overall wording and content of your resume is to the job description."
            )
        with c2:
            st.write(f"**Keyword Coverage:** {coverage_pct:.1f} / 100")
            st.caption(
                "What percentage of the most important job keywords appear in your resume."
            )

        # Tabs for keywords and details
        tab_keywords, tab_details = st.tabs(["🔑 Keywords", "ℹ️ Details"])

        with tab_keywords:
            st.subheader("✅ Keywords Found in Your Resume")
            if results["found_keywords"]:
                found_unique = sorted(set(results["found_keywords"]))
                st.write(", ".join(found_unique))
            else:
                st.write("_No relevant job keywords found in your resume._")

            st.subheader("🚫 Missing / Weak Keywords")
            if results["missing_keywords"]:
                missing_unique = sorted(set(results["missing_keywords"]))
                st.write(", ".join(missing_unique))
                st.info(
                    "Try incorporating some of these skills/keywords into your resume "
                    "where they genuinely apply (avoid keyword stuffing)."
                )
            else:
                st.write("_Great! You cover all of the key terms extracted from the job description._")

        with tab_details:
            st.markdown("**Debug / Raw Values (for data nerds):**")
            st.write(f"- Raw similarity score: `{results['similarity']:.4f}`")
            st.write(f"- Raw keyword coverage: `{results['keyword_coverage']:.4f}`")
            st.write(
                "- Final score formula: `0.4 * similarity + 0.6 * keyword_coverage`, "
                "then scaled to 0–100."
            )


# ============================================================
# 6. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    build_ui()
