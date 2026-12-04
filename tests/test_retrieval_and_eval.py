import json

import pytest

from evaluation.run_eval import QUESTIONS_PATH, load_questions, run, to_markdown
from rag.embeddings import HashEmbeddings
from rag.forest import load_forest
from rag.index import article_documents, build_store, forest_documents
from rag.laws import in_force, load_laws
from rag.retriever import LawRetriever


def test_index_sizes():
    assert len(article_documents(load_laws())) == 161
    assert len(forest_documents(load_forest())) == len(load_forest().trees)


def test_forest_hit_returns_the_whole_tree():
    store = build_store(forest_documents(load_forest()), HashEmbeddings(), "test_forest_hit")
    try:
        hits = LawRetriever("forest", store, k=1).search("特別休假沒休完，年度終結要折發工資嗎")
    finally:
        store.delete_collection()
    assert hits[0].id == "annual_leave"
    assert {"法38", "細則24-1", "法79"} <= hits[0].article_ids
    assert "《勞動基準法施行細則》第24條之1" in hits[0].text


def test_article_hit_returns_one_article():
    store = build_store(article_documents(load_laws()), HashEmbeddings(), "test_article_hit")
    try:
        hits = LawRetriever("articles", store, k=5).search("雇主不得預扣勞工工資作為違約金或賠償費用")
    finally:
        store.delete_collection()
    assert hits[0].id == "法26" and hits[0].article_ids == {"法26"} and len(hits) == 5


def test_eval_questions_are_well_formed():
    questions = load_questions()
    live = in_force(load_laws())
    assert len(questions) >= 50
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert q["gold"] and set(q["gold"]) <= set(live), q["id"]


def test_eval_questions_do_not_copy_the_trees_example_questions():
    examples = {x for t in load_forest().trees for x in t.questions}
    assert not examples & {q["question"] for q in load_questions()}


def test_eval_runs_end_to_end_with_the_offline_embedding():
    questions = load_questions()
    results = run(questions, HashEmbeddings())
    assert set(results) >= {"一條一段 k=5", "forest k=2"}
    for r in results.values():
        assert 0 <= r["complete"] <= r["hit"] <= 1 and len(r["rows"]) == len(questions)
    assert "完整率" in to_markdown(results, questions)
    assert json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"] == questions


def test_forest_can_embed_statute_text_too(monkeypatch):
    from rag.index import documents

    scenario_only = {d.metadata["id"]: d.page_content for d in documents("forest")}
    monkeypatch.setenv("FOREST_EMBED", "full")
    full = {d.metadata["id"]: d.page_content for d in documents("forest")}

    assert "雇主應發給工資" not in scenario_only["annual_leave"]
    assert full["annual_leave"].startswith(scenario_only["annual_leave"])
    assert "雇主應發給工資" in full["annual_leave"] and "（罰則）" in full["annual_leave"]
