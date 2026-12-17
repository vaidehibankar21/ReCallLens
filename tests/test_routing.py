"""Fast, LLM-free unit tests for routing logic."""
import pytest

from src.agent.graph import route_after_grade, route_after_parse


def test_route_after_parse_with_product():
    state = {"product_info": {"brand": None, "product": "stroller", "model": None, "date": None}}
    assert route_after_parse(state) == "retrieve"


def test_route_after_parse_with_brand():
    state = {"product_info": {"brand": "Graco", "product": None, "model": None, "date": None}}
    assert route_after_parse(state) == "retrieve"


def test_route_after_parse_empty():
    state = {"product_info": {"brand": None, "product": None, "model": None, "date": None}}
    assert route_after_parse(state) == "ask_for_info"


def test_route_after_parse_invalid_dict():
    state = {"product_info": {"unexpected": "x"}}
    assert route_after_parse(state) == "ask_for_info"


def test_route_after_grade_relevant():
    state = {"retrieval_relevant": True, "retrieval_attempts": 1}
    assert route_after_grade(state) == "judge"


def test_route_after_grade_irrelevant_retry():
    state = {"retrieval_relevant": False, "retrieval_attempts": 1}
    assert route_after_grade(state) == "rewrite_query"


def test_route_after_grade_max_retries():
    state = {"retrieval_relevant": False, "retrieval_attempts": 2}
    assert route_after_grade(state) == "judge"