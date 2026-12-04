import pytest

from rag.forest import load_forest, penalty_excerpts, tree_article_ids, tree_text, validate
from rag.laws import load_laws
from rag.references import extract_edges


@pytest.fixture(scope="module")
def ctx():
    articles = load_laws()
    return articles, extract_edges(articles), load_forest()


def test_forest_is_valid_and_covers_every_article_in_force(ctx):
    articles, edges, forest = ctx
    report = validate(forest, articles, edges)
    assert report["errors"] == []
    assert report["covered"] == report["articles_in_force"] == 161


def test_tree_text_puts_act_before_rules_before_penalties(ctx):
    articles, edges, forest = ctx
    text = tree_text(forest.by_id()["annual_leave"], articles, edges)
    act, rule, penalty = text.index("《勞動基準法》第38條"), text.index("《勞動基準法施行細則》第24條之1"), text.index("（罰則）")
    assert act < rule < penalty


def test_penalty_excerpt_keeps_only_relevant_items(ctx):
    articles, edges, forest = ctx
    excerpt = "\n".join(penalty_excerpts(forest.by_id()["annual_leave"], articles, edges))
    assert "第三十四條至第四十一條" in excerpt  # 第 79 條第 1 項第 1 款涵蓋第 38 條
    assert "加重其罰鍰" in excerpt  # 接續前幾項的加重規定一併保留
    assert "第七條、第九條第一項" not in excerpt  # 第 79 條第 3 項與特別休假無關


def test_penalties_are_visible_without_being_members(ctx):
    articles, edges, forest = ctx
    tree = forest.by_id()["overtime"]
    assert "法79" not in tree.members
    assert {"法77", "法79"} <= tree_article_ids(tree, articles, edges)


def test_hub_articles_are_shared_between_trees(ctx):
    _, _, forest = ctx
    holding = [t.id for t in forest.trees if "法39" in t.members]
    assert {"weekly_rest", "holidays", "annual_leave"} <= set(holding)
