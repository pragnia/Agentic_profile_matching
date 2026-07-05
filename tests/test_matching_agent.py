import tempfile
from pathlib import Path

from agentic_profile_matching.matching_agent import AgentState, build_agent_graph, extract_requirements, run_matching_agent


def test_extract_requirements_simple():
    jd = "Senior Python engineer with 5 years experience, AWS, Docker required."
    result = extract_requirements(jd)
    assert "python" in result["skills"]
    assert result["experience"] == "5 years"
    assert "aws" in result["skills"]
    assert result["education"] == ""


def test_extract_requirements_from_natural_language_query():
    jd = "Find me candidates with React and 3+ years experience"
    result = extract_requirements(jd)
    assert "react" in result["must_have"]
    assert result["experience"] == "3+ years"


def test_agent_state_model():
    state = AgentState()
    assert state.job_description == ""
    assert isinstance(state.conversation_history, list)
    assert state.current_round == 0


def test_run_matching_agent_empty_jd():
    state = run_matching_agent("", "")
    assert state.job_description == ""
    assert isinstance(state.search_results, list)


def test_build_agent_graph_compile():
    graph = build_agent_graph().compile()
    assert graph is not None


def test_run_matching_agent_builds_explainable_report():
    state = run_matching_agent("Senior Python engineer with AWS and 5 years experience", "")
    assert "candidate_reports" in state.reports
    assert "screening_rounds" in state.reports
    assert state.reports["recommendation"] in {"hire", "review", "no-hire"}
