import os

import streamlit as st
from agentic_profile_matching.matching_agent import compare_candidates, generate_interview_questions, run_matching_agent

st.set_page_config(page_title="Agentic Profile Matching", layout="wide")

st.title("Agentic Resume Matching Agent")

with st.sidebar:
    st.header("Settings")
    openai_api_key = st.text_input("OpenAI API Key", type="password")
    st.write("This app currently uses a heuristic local search and can be extended with OpenAI for deeper parsing.")

if openai_api_key:
    os.environ["OPENAI_API_KEY"] = openai_api_key

job_description = st.text_area(
    "Job Description",
    height=260,
    placeholder="Try: Find me candidates with React and 3+ years experience",
)
feedback = st.text_area("Human Feedback", height=130, placeholder="Refine the ranking, e.g. prioritize Java or AWS experience")

if st.button("Run Matching Agent"):
    if not job_description.strip():
        st.error("Please enter a job description first.")
    else:
        state = run_matching_agent(job_description, feedback)
        st.subheader("Extracted Requirements")
        st.json(state.extracted_requirements)

        st.subheader("Conversation History")
        if state.conversation_history:
            for item in state.conversation_history:
                st.write(f"- {item}")
        else:
            st.info("No prior conversation recorded yet.")

        st.subheader("Top Candidates")
        if state.shortlisted_candidates:
            for candidate in state.shortlisted_candidates:
                st.markdown(f"**{candidate['id']}** — score: {candidate['match_score']}")
                st.write(candidate["snippet"])
                st.write("---")
        else:
            st.info("No candidates found. Add resumes to data/resumes and retry.")

        st.subheader("Match Report")
        st.json(state.reports)

        top_candidate_ids = [candidate["id"] for candidate in state.shortlisted_candidates[:3]]
        if len(top_candidate_ids) >= 2:
            comparison = compare_candidates(top_candidate_ids)
            st.subheader("Candidate Comparison")
            st.json(comparison["comparison_table"])
            st.write(comparison["reasoning"])

        st.subheader("Reasoning Trace")
        for item in state.reasoning_trace:
            st.write(f"- {item}")

        if state.shortlisted_candidates:
            candidate_id = state.shortlisted_candidates[0]["id"]
            questions = generate_interview_questions(candidate_id)
            st.subheader("Interview Questions")
            st.write("### Technical")
            for q in questions["technical"]:
                st.write(f"- {q}")
            st.write("### Behavioral")
            for q in questions["behavioral"]:
                st.write(f"- {q}")
            st.write("### Scenario")
            for q in questions["scenario"]:
                st.write(f"- {q}")
