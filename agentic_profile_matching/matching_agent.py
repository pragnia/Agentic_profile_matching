from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from langgraph.constants import END
from langgraph.graph import StateGraph
from pydantic import BaseModel, Field
from PyPDF2 import PdfReader
from docx import Document as DocxDocument

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

RESUME_DIR = Path(__file__).resolve().parents[1] / "data" / "resumes"


class AgentState(BaseModel):
    conversation_history: list[str] = Field(default_factory=list)
    job_description: str = ""
    extracted_requirements: dict[str, Any] = Field(default_factory=dict)
    search_results: list[dict[str, Any]] = Field(default_factory=list)
    shortlisted_candidates: list[dict[str, Any]] = Field(default_factory=list)
    ranking_scores: dict[str, float] = Field(default_factory=dict)
    reports: dict[str, Any] = Field(default_factory=dict)
    user_feedback: str = ""
    current_round: int = 0
    reasoning_trace: list[str] = Field(default_factory=list)


def _load_resume_text(file_path: Path) -> str:
    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if file_path.suffix.lower() == ".docx":
        doc = DocxDocument(file_path)
        return "\n".join(paragraph.text for paragraph in doc.paragraphs)
    return file_path.read_text(encoding="utf-8", errors="ignore")


def _load_resumes(resume_dir: Path = RESUME_DIR) -> list[dict[str, Any]]:
    resumes = []
    for path in sorted(resume_dir.glob("*")):
        if path.suffix.lower() not in {".pdf", ".docx", ".txt"}:
            continue
        resumes.append({"id": path.stem, "path": path, "text": _load_resume_text(path)})
    return resumes


def extract_requirements(jd: str) -> dict[str, Any]:
    logger.info("Extracting requirements from JD")
    text = jd.lower()
    must_have = []
    nice_to_have = []
    skills = []
    experience = ""
    education = ""

    candidates = ["python", "java", "react", "node", "sql", "aws", "azure", "docker", "kubernetes", "ml", "data science"]
    for skill in candidates:
        if skill in text:
            skills.append(skill)
            if any(token in text for token in ["must", "required", "with", "have", "looking for", "needs"]):
                must_have.append(skill)
            else:
                nice_to_have.append(skill)

    if "years" in text or "year" in text:
        parts = text.replace("years", "year").split()
        for idx, part in enumerate(parts):
            if part.isdigit() and idx + 1 < len(parts) and parts[idx + 1] == "year":
                experience = f"{part} years"
                break
            if part in {"3+", "4+", "5+", "6+"} and idx + 1 < len(parts) and parts[idx + 1] == "years":
                experience = f"{part} years"
                break

    if "bachelor" in text or "master" in text or "phd" in text:
        if "phd" in text:
            education = "PhD"
        elif "master" in text:
            education = "Master's"
        elif "bachelor" in text:
            education = "Bachelor's"

    if must_have and nice_to_have:
        nice_to_have = [s for s in nice_to_have if s not in must_have]

    if not must_have and skills:
        must_have = skills[:1]

    if not experience and any(token in text for token in ["3+", "4+", "5+", "6+", "three", "four", "five", "six"]):
        experience = "3+ years"

    return {
        "must_have": sorted(set(must_have)),
        "nice_to_have": sorted(set(nice_to_have)),
        "experience": experience,
        "education": education,
        "skills": sorted(set(skills)),
    }


def search_resumes(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    logger.info("Searching resumes for query: %s", query)
    resumes = _load_resumes()
    results = []
    for resume in resumes:
        score = sum(query.lower().count(token) for token in resume["text"].split())
        results.append({"id": resume["id"], "score": float(score), "snippet": resume["text"][:400]})
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]


def compare_candidates(candidate_ids: list[str]) -> dict[str, Any]:
    logger.info("Comparing candidates: %s", candidate_ids)
    table = {}
    for candidate_id in candidate_ids:
        resume = next((item for item in _load_resumes() if item["id"] == candidate_id), None)
        if not resume:
            table[candidate_id] = {"skills": [], "experience": "", "education": "", "score": 0.0}
            continue

        text = resume["text"].lower()
        skills = [skill for skill in ["python", "java", "react", "aws", "docker", "sql", "ml"] if skill in text]
        experience = ""
        for token in ["7 years", "6 years", "5 years", "4 years", "3 years", "2 years", "1 year"]:
            if token in text:
                experience = token
                break
        education = ""
        if "master" in text:
            education = "Master's"
        elif "bachelor" in text:
            education = "Bachelor's"
        score = sum(1 for skill in skills if skill in {"python", "java", "react", "aws", "docker", "sql", "ml"})
        table[candidate_id] = {"skills": skills, "experience": experience, "education": education, "score": float(score)}

    winner = max(candidate_ids, key=lambda item: table[item]["score"], default="") if candidate_ids else ""
    reasoning = "Top candidate selected by matching the strongest skills and experience signals in the resume content."
    return {"comparison_table": table, "winner": winner, "reasoning": reasoning}


def generate_interview_questions(candidate_id: str) -> dict[str, list[str]]:
    logger.info("Generating interview questions for %s", candidate_id)
    return {
        "technical": [f"Describe a project where you used Python and AI for {candidate_id}.", "How do you ensure model explainability in production?"],
        "behavioral": ["Tell me about a time you handled conflicting stakeholder expectations.", "Describe how you learned a new technology quickly."],
        "scenario": ["How would you prioritize screening candidates for a hard-to-fill AI role?", "Given an ambiguous job description, how do you balance fit and speed?"],
    }


def rank_candidates(state: AgentState) -> dict[str, Any]:
    logger.info("Ranking candidates")
    ranked = []
    requirements = state.extracted_requirements
    required_skills = set(requirements.get("must_have", [])) | set(requirements.get("skills", []))
    for result in state.search_results:
        snippet = result["snippet"].lower()
        relevance = float(result["score"])
        extra = 0.0
        if requirements.get("education") and requirements["education"].lower() in snippet:
            extra += 1.0
        skill_hits = sum(1 for skill in required_skills if skill.lower() in snippet)
        extra += 0.5 * skill_hits
        if requirements.get("experience"):
            if "years" in requirements["experience"].lower() and "years" in snippet:
                extra += 0.5
        total = relevance + extra
        ranked.append({**result, "match_score": round(total, 2)})
    ranked.sort(key=lambda item: item["match_score"], reverse=True)
    state.shortlisted_candidates = ranked
    state.ranking_scores = {item["id"]: item["match_score"] for item in ranked}
    state.reasoning_trace.append("Ranked candidates using heuristic match scoring.")
    return state


def build_report(state: AgentState) -> dict[str, Any]:
    logger.info("Building match report")
    candidate_reports = []
    for candidate in state.shortlisted_candidates[:5]:
        snippet = candidate["snippet"]
        strengths = [skill for skill in state.extracted_requirements.get("must_have", []) if skill.lower() in snippet.lower()]
        gaps = [skill for skill in state.extracted_requirements.get("must_have", []) if skill.lower() not in snippet.lower()]
        candidate_reports.append({
            "candidate_id": candidate["id"],
            "score": candidate["match_score"],
            "strengths": strengths,
            "gaps": gaps,
            "improvement_suggestion": "Highlight relevant project experience and quantify impact in the next round." if gaps else "Candidate already aligns well with the stated requirements.",
        })

    recommendation = "hire"
    if not candidate_reports:
        recommendation = "no-hire"
    elif len(candidate_reports) < 3:
        recommendation = "review"

    report = {
        "top_candidate": state.shortlisted_candidates[0]["id"] if state.shortlisted_candidates else "",
        "scores": state.ranking_scores,
        "requirements": state.extracted_requirements,
        "feedback": state.user_feedback,
        "candidate_reports": candidate_reports,
        "screening_rounds": [
            "Initial screen: top 10 candidates from the resume corpus",
            "Second round: deep review of the highest-ranked candidates",
            "Final round: hire/review/no-hire recommendation",
        ],
        "recommendation": recommendation,
    }
    state.reports = report
    state.reasoning_trace.append("Generated match report.")
    return state


def parse_jd_node(state: AgentState) -> dict[str, Any]:
    logger.info("parse_jd_node")
    if state.job_description:
        state.conversation_history.append(f"User request: {state.job_description}")
    return {"job_description": state.job_description}


def extract_requirements_node(state: AgentState) -> dict[str, Any]:
    logger.info("extract_requirements_node")
    requirements = extract_requirements(state.job_description)
    state.extracted_requirements = requirements
    state.reasoning_trace.append("Extracted requirements from job description.")
    return {"extracted_requirements": requirements}


def resume_search_node(state: AgentState) -> dict[str, Any]:
    logger.info("resume_search_node")
    query = " ".join(state.extracted_requirements.get("must_have", []) + state.extracted_requirements.get("skills", []))
    state.search_results = search_resumes(query)
    state.reasoning_trace.append("Search results collected.")
    return {"search_results": state.search_results}


def candidate_ranking_node(state: AgentState) -> dict[str, Any]:
    logger.info("candidate_ranking_node")
    rank_candidates(state)
    return {
        "shortlisted_candidates": state.shortlisted_candidates,
        "ranking_scores": state.ranking_scores,
    }


def report_generation_node(state: AgentState) -> dict[str, Any]:
    logger.info("report_generation_node")
    build_report(state)
    return {"reports": state.reports}


def human_feedback_node(state: AgentState) -> dict[str, Any]:
    logger.info("human_feedback_node")
    state.current_round += 1
    if state.user_feedback:
        state.conversation_history.append(f"Feedback: {state.user_feedback}")
        state.reasoning_trace.append(f"Received feedback: {state.user_feedback}")
    return {"current_round": state.current_round}


def rerank_node(state: AgentState) -> dict[str, Any]:
    logger.info("rerank_node")
    if not state.user_feedback:
        return {}
    feedback = state.user_feedback.lower()
    if state.search_results:
        filtered = []
        for result in state.search_results:
            snippet = result["snippet"].lower()
            if any(token in snippet for token in ["java", "python", "react", "aws", "docker", "sql"] if token in feedback):
                filtered.append(result)
        if filtered:
            state.shortlisted_candidates = filtered
            state.ranking_scores = {item["id"]: item["score"] for item in filtered}
            state.reasoning_trace.append("Reran candidates based on the latest feedback.")
    return {"shortlisted_candidates": state.shortlisted_candidates, "ranking_scores": state.ranking_scores}


def build_agent_graph() -> StateGraph[AgentState, dict[str, Any], AgentState, AgentState]:
    graph = StateGraph(state_schema=AgentState, context_schema=dict)
    graph.add_node(parse_jd_node)
    graph.add_node(extract_requirements_node)
    graph.add_node(resume_search_node)
    graph.add_node(candidate_ranking_node)
    graph.add_node(report_generation_node)
    graph.add_node(human_feedback_node)
    graph.add_node(rerank_node)

    graph.set_entry_point("parse_jd_node")
    graph.add_edge("parse_jd_node", "extract_requirements_node")
    graph.add_edge("extract_requirements_node", "resume_search_node")
    graph.add_edge("resume_search_node", "candidate_ranking_node")
    graph.add_edge("candidate_ranking_node", "report_generation_node")
    graph.add_edge("report_generation_node", "human_feedback_node")
    graph.add_conditional_edges(
        "human_feedback_node",
        lambda state: bool(state.user_feedback),
        path_map={True: "rerank_node", False: END},
    )
    graph.add_edge("rerank_node", END)
    return graph


def run_matching_agent(job_description: str, feedback: str = "") -> AgentState:
    state = AgentState(job_description=job_description, user_feedback=feedback)
    graph = build_agent_graph().compile()
    result = graph.invoke(state)
    if isinstance(result, dict):
        return AgentState.model_validate(result)
    return result


def run_from_command_line() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the Agentic Profile Matching workflow.")
    parser.add_argument("--jd", required=True, help="Job description text")
    parser.add_argument("--feedback", default="", help="Human feedback for reranking")
    args = parser.parse_args()

    state = run_matching_agent(args.jd, args.feedback)
    print(json.dumps(state.model_dump(), indent=2))
