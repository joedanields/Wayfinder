from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from wayfinder.cli import main as cli_main
from wayfinder.config import (
    OntologyConfig,
    PriorConfig,
    SkillGraphConfig,
    TitleConfig,
    TransitionGraphConfig,
)
from wayfinder.graph import (
    SkillGraph,
    TransitionGraph,
    make_node_fn,
    moves_from_positions,
    title_node,
)
from wayfinder.ingest.onet import OnetIR
from wayfinder.ontology.skills import SkillOntology
from wayfinder.ontology.titles import TitleResolver
from wayfinder.priors.profiles import occupation_profiles

# Three occupations. a and b are used by exactly the same two; c overlaps a in one.
PROFILES = pd.DataFrame(
    {
        "onet_soc_code": ["o1", "o2", "o1", "o2", "o2", "o3"],
        "skill_id": ["a", "a", "b", "b", "c", "c"],
        "tf": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    }
)
VOCABULARY = pd.DataFrame(
    {
        "skill_id": ["a", "b", "c", "d"],  # d appears in no profile: an isolated node
        "name": ["A", "B", "C", "D"],
        "kind": ["example"] * 4,
        "domain": ["technology"] * 4,
        "granule": ["specific"] * 4,
    }
)


def skill_graph(**kwargs) -> SkillGraph:
    return SkillGraph.build(PROFILES, VOCABULARY, SkillGraphConfig(**kwargs))


def edge_set(graph: SkillGraph) -> set[tuple[str, str]]:
    return {tuple(sorted(e)) for e in graph.graph.edges}


# ------------------------------------------------------------------ skill graph


def test_npmi_keeps_only_better_than_chance_pairs() -> None:
    graph = skill_graph(min_support=1)
    # a and b occur in the same two of three occupations: npmi is exactly 1.
    assert edge_set(graph) == {("a", "b")}
    assert graph.graph["a"]["b"]["weight"] == pytest.approx(1.0)
    assert graph.graph["a"]["b"]["support"] == 2
    # a and c share one occupation, which is *less* than chance: negative npmi, dropped.


def test_cosine_keeps_weaker_pairs_npmi_rejects() -> None:
    graph = skill_graph(weighting="cosine", min_support=1)
    assert edge_set(graph) == {("a", "b"), ("a", "c"), ("b", "c")}
    assert graph.graph["a"]["b"]["weight"] == pytest.approx(1.0)
    assert graph.graph["a"]["c"]["weight"] == pytest.approx(0.5)


def test_min_support_prunes_thinly_evidenced_edges() -> None:
    graph = skill_graph(weighting="cosine", min_support=2)
    assert edge_set(graph) == {("a", "b")}  # a-c and b-c rest on one occupation each


def test_top_k_limits_each_skills_own_picks() -> None:
    graph = skill_graph(weighting="cosine", min_support=1, top_k=1)
    # Every node keeps its single best neighbour; the union can still give a node two.
    assert edge_set(graph) == {("a", "b"), ("a", "c")}


def test_every_vocabulary_skill_is_a_node_even_when_isolated() -> None:
    graph = skill_graph(min_support=1)
    assert set(graph.graph.nodes) == set(VOCABULARY["skill_id"])
    assert graph.graph.degree("d") == 0
    assert graph.meta["isolated_nodes"] == 2  # c has no positive npmi edge, d no profile
    assert graph.graph.nodes["a"]["name"] == "A"


def test_neighbours_are_sorted_and_unknown_skills_are_empty() -> None:
    graph = skill_graph(weighting="cosine", min_support=1)
    weights = [w for _, w in graph.neighbours("a")]
    assert weights == sorted(weights, reverse=True)
    assert graph.neighbours("a", k=1) == [("b", pytest.approx(1.0))]
    assert graph.neighbours("nonexistent") == []


def test_unknown_weighting_is_rejected() -> None:
    with pytest.raises(ValueError):
        SkillGraphConfig(weighting="pmi")


def test_skill_graph_roundtrip(tmp_path: Path) -> None:
    graph = skill_graph(weighting="cosine", min_support=1)
    graph.save(tmp_path)
    for name in ("nodes.parquet", "edges.parquet", "graph.json"):
        assert (tmp_path / name).is_file()
    back = SkillGraph.load(tmp_path)
    for original, loaded in zip(graph.to_frames(), back.to_frames(), strict=True):
        pd.testing.assert_frame_equal(original, loaded)
    assert back.meta == graph.meta


def test_skill_graph_on_the_fixture_ontology(onet_ir: OnetIR) -> None:
    ontology = SkillOntology.build(onet_ir, OntologyConfig())
    profiles = occupation_profiles(onet_ir, ontology, PriorConfig())
    graph = SkillGraph.build(profiles, ontology.vocabulary, SkillGraphConfig(min_support=1))
    assert set(graph.graph.nodes) == set(ontology.vocabulary["skill_id"])
    _, edges = graph.to_frames()
    assert (edges["source"] < edges["target"]).all()  # canonical, undirected, no duplicates
    assert edges["weight"].between(-1.0, 1.0).all()
    # Python and SQL are listed by exactly the same fixture occupations.
    assert dict(graph.neighbours("tx:python"))["tx:structured-query-language-sql"] == pytest.approx(
        1.0
    )


# ------------------------------------------------------------- transition graph

POSITIONS = pd.DataFrame(
    {
        "person_id": ["a", "a", "a", "b", "b", "c", "c"],
        "title": [
            "Software Engineer", "Data Scientist", "Management Consultant",
            "Software Engineer", "Sr. Software Engineer",
            "Registered Nurse", "Staff Nurse",
        ],
        "start_date": pd.to_datetime(
            ["2010-01-01", "2013-01-01", "2016-01-01", "2011-01-01", "2014-01-01",
             "2012-01-01", "2015-01-01"]
        ),
    }
)  # fmt: skip
CUTOFF = pd.Timestamp("2018-01-01")


@pytest.fixture
def moves() -> pd.DataFrame:
    return moves_from_positions(POSITIONS, CUTOFF)


def transition_graph(moves: pd.DataFrame, node_of=title_node, **kwargs) -> TransitionGraph:
    return TransitionGraph.build(moves, node_of, CUTOFF, TransitionGraphConfig(**kwargs))


def test_moves_from_positions_pairs_consecutive_roles(moves: pd.DataFrame) -> None:
    assert list(moves.columns) == ["person_id", "from_title", "to_title", "move_date"]
    assert len(moves) == 4
    assert (moves["move_date"] < CUTOFF).all()
    early = moves_from_positions(POSITIONS, pd.Timestamp("2014-01-01"))
    assert set(early["to_title"]) == {"Data Scientist"}


def test_build_refuses_moves_at_or_after_the_cutoff(moves: pd.DataFrame) -> None:
    late = moves.assign(move_date=moves["move_date"] + pd.Timedelta(days=5000))
    with pytest.raises(ValueError, match="must never see them"):
        transition_graph(late)


def test_title_nodes_and_probabilities(moves: pd.DataFrame) -> None:
    graph = transition_graph(moves)
    assert graph.successors("software engineer") == [
        ("data scientist", pytest.approx(0.5)),
        ("senior software engineer", pytest.approx(0.5)),
    ]
    assert graph.probability("software engineer", "data scientist") == pytest.approx(0.5)
    assert graph.probability("software engineer", "registered nurse") == 0.0
    assert graph.successors("nonexistent") == []
    assert graph.meta["moves_within_one_node"] == 0


def test_occupation_nodes_turn_promotions_into_self_moves(
    moves: pd.DataFrame, onet_ir: OnetIR
) -> None:
    """The D-019 trade-off, made visible: Software Engineer -> Senior Software Engineer is
    an edge between titles but a self-move between occupations."""
    resolver = TitleResolver.from_ir(onet_ir, TitleConfig())
    node_of = make_node_fn(TransitionGraphConfig(node="occupation"), resolver)
    graph = TransitionGraph.build(moves, node_of, CUTOFF, TransitionGraphConfig())
    assert graph.graph.nodes["15-1252.00"]["self_moves"] == 1
    assert graph.successors("15-1252.00") == [("15-2051.00", pytest.approx(1.0))]
    assert graph.meta["moves_within_one_node"] == 2  # also Registered Nurse -> Staff Nurse
    assert graph.graph.nodes["15-1252.00"]["n_titles"] == 2


def test_min_count_drops_thin_edges(moves: pd.DataFrame) -> None:
    graph = transition_graph(moves, min_count=2)
    assert graph.graph.number_of_edges() == 0
    assert graph.meta["edges_below_min_count"] == 4
    assert graph.meta["n_nodes"] == 6  # nodes survive, so the roles are still known


def test_unresolvable_titles_are_dropped_and_counted(moves: pd.DataFrame) -> None:
    extra = pd.DataFrame(
        [{"person_id": "z", "from_title": "...", "to_title": "Data Scientist",
          "move_date": pd.Timestamp("2015-01-01")}]
    )  # fmt: skip
    graph = transition_graph(pd.concat([moves, extra], ignore_index=True))
    assert graph.meta["moves_unresolved"] == 1
    assert graph.meta["moves"] == 5


def test_transition_graph_roundtrip(moves: pd.DataFrame, tmp_path: Path) -> None:
    graph = transition_graph(moves)
    graph.save(tmp_path)
    back = TransitionGraph.load(tmp_path)
    for original, loaded in zip(graph.to_frames(), back.to_frames(), strict=True):
        pd.testing.assert_frame_equal(original, loaded)
    assert back.meta == graph.meta
    assert back.successors("software engineer") == graph.successors("software engineer")


def test_occupation_nodes_need_a_resolver() -> None:
    with pytest.raises(ValueError, match="needs a title resolver"):
        make_node_fn(TransitionGraphConfig(node="occupation"))


# ------------------------------------------------------------------------ CLI


@pytest.fixture
def graph_config(tmp_path: Path, onet_fixture_dir: Path) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "paths:\n"
        f"  onet_raw: {onet_fixture_dir.as_posix()}\n"
        f"  onet_interim: {(tmp_path / 'interim').as_posix()}\n"
        f"  artifacts: {(tmp_path / 'artifacts').as_posix()}\n"
        "graph:\n  skill:\n    min_support: 1\n",
        encoding="utf-8",
    )
    return cfg


def test_cli_build_skill_graph(graph_config: Path, tmp_path: Path, capsys) -> None:
    assert cli_main(["--config", str(graph_config), "build-skill-graph"]) == 0
    written = list((tmp_path / "artifacts" / "graphs" / "skill").glob("*/graph.json"))
    assert len(written) == 1
    assert "skill graph [npmi]" in capsys.readouterr().out


def test_cli_build_transition_graph(graph_config: Path, tmp_path: Path, capsys) -> None:
    positions = tmp_path / "positions.csv"
    POSITIONS.assign(start_date=POSITIONS["start_date"].dt.date).to_csv(positions, index=False)
    code = cli_main(
        ["--config", str(graph_config), "build-transition-graph",
         "--positions", str(positions), "--cutoff", "2018-01-01"]
    )  # fmt: skip
    assert code == 0
    written = list((tmp_path / "artifacts" / "graphs" / "transition").glob("*/graph.json"))
    assert len(written) == 1
    assert "transition graph [occupation, cutoff 2018-01-01]" in capsys.readouterr().out
