import json

import pytest

from evaluation.run_eval import QUESTIONS_PATH, load_questions, run, to_markdown
from rag.embeddings import HashEmbeddings
from rag.forest import load_forest
from rag.index import article_documents, build_store, forest_documents
from rag.laws import in_force, load_laws
from rag.retriever import LawRetriever, within_gap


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
    sweep = results.pop("_gap_sweep")
    assert set(results) >= {"一條一段 k=5", "forest k=2"}
    # 門檻越寬, 帶回第二棵樹的題數越多; 門檻夠寬時和固定取 2 棵樹相同
    singles = [r["single_tree"] for r in sweep["rows"]]
    assert singles == sorted(singles, reverse=True)
    assert within_gap([0.3, 0.9], 10.0) == 2 and within_gap([0.3, 0.9], 0.1) == 1 and within_gap([0.3, 0.9], None) == 2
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


def test_far_second_tree_is_dropped():
    store = build_store(forest_documents(load_forest()), HashEmbeddings(), "test_gap")
    try:
        query = "特別休假沒休完，年度終結要折發工資嗎"
        both = LawRetriever("forest", store, k=2).search(query)
        first_only = LawRetriever("forest", store, k=2, max_gap=0.0).search(query)
        wide = LawRetriever("forest", store, k=2, max_gap=2.0).search(query)
    finally:
        store.delete_collection()
    assert len(both) == 2 and both[0].distance <= both[1].distance
    assert [h.id for h in first_only] == [both[0].id]
    assert [h.id for h in wide] == [h.id for h in both]


def test_gap_can_be_set_or_switched_off_from_the_environment(monkeypatch):
    from rag.retriever import get_retrieval_max_gap

    monkeypatch.delenv("RETRIEVAL_MAX_GAP", raising=False)
    assert get_retrieval_max_gap("forest") is None  # 測試用的 hash embedding 沒有量過門檻, 預設不篩選
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.delenv("OLLAMA_EMBEDDING_MODEL", raising=False)
    assert get_retrieval_max_gap("forest") == 0.05  # bge-m3 量過
    assert get_retrieval_max_gap("articles") is None
    monkeypatch.setenv("OLLAMA_EMBEDDING_MODEL", "some-other-model")
    assert get_retrieval_max_gap("forest") is None
    monkeypatch.setenv("RETRIEVAL_MAX_GAP", "0.05")
    assert get_retrieval_max_gap("forest") == 0.05
    monkeypatch.setenv("RETRIEVAL_MAX_GAP", "off")
    assert get_retrieval_max_gap("forest") is None
