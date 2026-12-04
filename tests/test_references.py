import pytest

from rag.laws import in_force, load_laws
from rag.references import extract_edges, neighbours, zh_to_int


@pytest.fixture(scope="module")
def graph():
    articles = load_laws()
    edges = extract_edges(articles)
    out, inn = neighbours(edges)
    return articles, edges, out, inn


def test_statute_counts():
    articles = load_laws()
    assert sum(a.short == "法" for a in articles.values()) == 98
    assert sum(a.short == "細則" for a in articles.values()) == 70
    assert sorted(a.id for a in articles.values() if a.deleted) == sorted(
        ["細則4-1", "細則8", "細則14", "細則23", "細則28", "細則48", "細則49"]
    )
    assert len(in_force(articles)) == 161


@pytest.mark.parametrize(
    "text, expected",
    [("八十四", 84), ("十", 10), ("十一", 11), ("二十", 20), ("一百零八", 108), ("三", 3), ("30", 30)],
)
def test_zh_to_int(text, expected):
    assert zh_to_int(text) == expected


def test_article_with_sub_number(graph):
    _, _, out, _ = graph
    assert out["法30-1"] == {"法3", "法30", "法49"}  # 「前條」= 第30條, 「第三條」, 「第四十九條」


def test_range_reference(graph):
    _, _, out, _ = graph
    assert {"法36", "法37", "法38"} <= out["法40"]  # 「第三十六條至第三十八條」


def test_rules_citing_the_act(graph):
    _, _, out, _ = graph
    assert out["細則24-3"] == {"法37", "法38", "法39"}  # 同一分句裡「本法」延續到第二個條號
    assert out["細則20-1"] == {"法30", "法30-1", "法36"}


def test_rules_citing_themselves(graph):
    _, _, out, _ = graph
    assert out["細則24"] == {"法38", "細則5"}  # 分號之後的「第五條」是細則自己的
    assert out["細則37"] == {"法70", "細則22-1"}  # 逗號之後的「第二十二條之一」是細則自己的, 不是母法的
    assert out["細則24-1"] == {"法38", "細則24", "細則9"}  # 「前條」與「第九條」


def test_other_statutes_are_not_linked(graph):
    _, _, out, _ = graph
    assert "細則11" not in out["細則29-1"]  # 「勞工退休金條例第十一條」不是施行細則第 11 條


def test_penalties_point_at_obligations(graph):
    _, edges, _, inn = graph
    assert "法79" in inn["法38"] and "法77" in inn["法42"] and "法78" in inn["法26"]
    assert all(e.kind == "penalty" for e in edges if e.src == "法79")


def test_no_edge_to_deleted_or_missing_articles(graph):
    articles, edges, _, _ = graph
    live = in_force(articles)
    assert all(e.src in live and e.dst in live and e.src != e.dst for e in edges)
