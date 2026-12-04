import importlib.util
from pathlib import Path

from rag.forest import validate
from rag.laws import in_force, load_laws
from rag.references import PENALTY_CHAPTER, extract_edges

_spec = importlib.util.spec_from_file_location(
    "propose_forest", Path(__file__).resolve().parent.parent / "scripts" / "propose_forest.py"
)
propose_forest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(propose_forest)


class OneTreePerChapter:
    """假模型: 每一章回一棵樹, 把 prompt 裡列出的條文全部放進去."""

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, prompt):
        ids = [line[1 : line.index("]")] for line in prompt.splitlines() if line.startswith("[")]
        tree = propose_forest.ProposedTree(title="t", scenario="s", root=ids[:1], members=ids)
        return self.schema(trees=[tree])


def test_every_article_is_handed_to_the_model_once_or_more():
    articles = load_laws()
    groups = propose_forest.chapter_groups(articles, extract_edges(articles))
    handed = {i for ids in groups.values() for i in ids}
    expected = {a.id for a in in_force(articles).values() if not (a.short == "法" and a.chapter == PENALTY_CHAPTER)}
    assert handed == expected
    assert "監督及檢查" not in groups  # 細則的章名併入母法的「監督與檢查」


def test_proposal_is_assembled_into_a_valid_forest():
    articles = load_laws()
    edges = extract_edges(articles)
    forest = propose_forest.propose(OneTreePerChapter(), articles, edges)
    assert validate(forest, articles, edges)["errors"] == []
