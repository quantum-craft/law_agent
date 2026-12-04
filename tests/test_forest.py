import pytest

from rag.forest import Forest, derive_parents, load_forest, penalty_excerpts, tree_article_ids, tree_text, validate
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


def test_every_article_reaches_the_model_verbatim(ctx):
    articles, edges, forest = ctx
    for tree in forest.trees:
        text = tree_text(tree, articles, edges)
        assert all(articles[m].text in text for m in tree.members), tree.id


def test_rules_are_laid_out_under_the_act_article_they_supplement(ctx):
    articles, edges, forest = ctx
    tree = forest.by_id()["annual_leave"]
    assert tree.parents["細則24-1"] == "法38"
    text = tree_text(tree, articles, edges)
    assert "《勞動基準法》第38條（主要條文）" in text
    assert "└ 《勞動基準法施行細則》第24條之1（補充勞基法第38條；另引用" in text
    assert "　└ 《勞動基準法施行細則》第5條（施行細則第24條所引用）" in text  # 第二層
    assert text.index("《勞動基準法》第38條") < text.index("《勞動基準法施行細則》第24條之1") < text.index("（罰則）")


def test_hand_placed_articles_are_labelled_as_related(ctx):
    articles, edges, forest = ctx
    tree = forest.by_id()["overtime"]
    assert tree.parents["法42"] == "法32"  # 第 42 條沒有寫條號, 由人指定掛在第 32 條下面
    assert "└ 《勞動基準法》第42條（與勞基法第32條相關）" in tree_text(tree, articles, edges)


def test_derivation_keeps_hand_placed_parents_and_never_builds_a_cycle(ctx):
    articles, edges, forest = ctx
    for tree in forest.trees:
        assert derive_parents(tree, articles, edges) == tree.parents, tree.id
    scope = forest.by_id()["scope"]
    assert scope.parents["細則50"] == "法84" and "法84" not in scope.parents


def test_validation_rejects_a_cycle(ctx):
    articles, edges, forest = ctx
    broken = Forest.model_validate(forest.model_dump())
    tree = broken.by_id()["annual_leave"]
    tree.parents["細則24"] = "細則5"  # 細則5 原本就掛在細則24 下面
    assert any("循環" in e for e in validate(broken, articles, edges)["errors"])
