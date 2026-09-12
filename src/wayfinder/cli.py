"""Command-line entry point: ``wayfinder <command>`` or ``python -m wayfinder <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from wayfinder.config import WayfinderConfig, config_digest, load_config
from wayfinder.ingest.schema import SchemaError


def _load_ir(cfg: WayfinderConfig):
    from wayfinder.ingest import onet

    return onet.load_ir(cfg.paths.onet_raw, cfg.paths.onet_interim)


def _cmd_ingest(args: argparse.Namespace, cfg: WayfinderConfig) -> int:
    from wayfinder.ingest import onet

    raw = args.raw or cfg.paths.onet_raw
    out = args.out or cfg.paths.onet_interim
    ir = onet.load_ir(raw, out, force=args.force)
    print(f"O*NET IR at {out} (release: {ir.manifest.get('onet_release') or 'unknown'})")
    for name, n in ir.manifest.get("row_counts", {}).items():
        print(f"  {name:<22} {n:>8,} rows")
    warnings = ir.manifest.get("warnings", [])
    if warnings:
        print(f"  {len(warnings)} warning(s); see {Path(out) / 'manifest.json'}")
    return 0


def _cmd_resolve_title(args: argparse.Namespace, cfg: WayfinderConfig) -> int:
    from wayfinder.ontology.titles import TitleResolver

    res = TitleResolver.from_ir(_load_ir(cfg), cfg.titles).resolve(args.title)
    detail = f" via {res.matched_alias!r}" if res.matched_alias else ""
    if res.coverage is not None:
        detail += f" (coverage {res.coverage:.2f})"
    print(f"{args.title!r} -> {res.method}{detail}")
    for m in res.matches:
        print(f"  {m.weight:6.3f}  {m.onet_soc_code}  {m.title}")
    return 0


def _cmd_resolve_skill(args: argparse.Namespace, cfg: WayfinderConfig) -> int:
    from wayfinder.ontology.skills import SkillOntology

    ontology = SkillOntology.build(_load_ir(cfg), cfg.ontology)
    resolved = ontology.resolve(args.skill)
    print(f"{args.skill!r} -> {len(resolved)} skill(s) [{cfg.ontology.granularity}]")
    for skill_id, weight in resolved:
        print(f"  {weight:6.3f}  {skill_id:<40} {ontology.name(skill_id)}")
    return 0


def _cmd_prior(args: argparse.Namespace, cfg: WayfinderConfig) -> int:
    from wayfinder.priors.title_prior import TitlePrior

    dist = TitlePrior.build(_load_ir(cfg), cfg).skill_distribution(args.title, top_k=args.top)
    res = dist.resolution
    print(f"{args.title!r} -> {res.method} [{dist.weighting}, {cfg.ontology.granularity}]")
    for m in res.matches:
        print(f"  occupation {m.weight:5.3f}  {m.onet_soc_code}  {m.title}")
    if not dist.skills:
        print("  no skill distribution: the title did not resolve to any occupation")
        return 0
    for rank, s in enumerate(dist.skills, start=1):
        print(f"  {rank:>3}. {s.share:6.3f}  {s.skill_id:<40} {s.name}")
    return 0


def _cmd_build_prior(args: argparse.Namespace, cfg: WayfinderConfig) -> int:
    from wayfinder.priors.title_prior import TitlePrior

    out = Path(cfg.paths.artifacts) / "priors" / config_digest(cfg)
    TitlePrior.build(_load_ir(cfg), cfg).save(out)
    print(f"title prior artefact written to {out}")
    return 0


def _cmd_build_skill_graph(args: argparse.Namespace, cfg: WayfinderConfig) -> int:
    from wayfinder.graph import SkillGraph
    from wayfinder.ontology.skills import SkillOntology
    from wayfinder.priors.profiles import occupation_profiles

    ir = _load_ir(cfg)
    ontology = SkillOntology.build(ir, cfg.ontology)
    profiles = occupation_profiles(ir, ontology, cfg.priors)
    source = {
        "onet_release": ir.manifest.get("onet_release"),
        "ontology": cfg.ontology.model_dump(mode="json"),
        "priors": cfg.priors.model_dump(mode="json"),
    }
    graph = SkillGraph.build(profiles, ontology.vocabulary, cfg.graph.skill, source)
    out = Path(cfg.paths.artifacts) / "graphs" / "skill" / config_digest(cfg)
    graph.save(out)
    meta = graph.meta
    print(
        f"skill graph [{cfg.graph.skill.weighting}]: {meta['n_nodes']} nodes, "
        f"{meta['n_edges']} edges, {meta['isolated_nodes']} isolated"
    )
    print(f"written to {out}")
    return 0


def _cmd_build_transition_graph(args: argparse.Namespace, cfg: WayfinderConfig) -> int:
    import pandas as pd

    from wayfinder.graph import TransitionGraph, make_node_fn, moves_from_positions
    from wayfinder.ingest.transitions import load_positions

    cutoff = pd.Timestamp(args.cutoff)
    moves = moves_from_positions(load_positions(args.positions), cutoff)
    resolver = None
    if cfg.graph.transition.node == "occupation":
        from wayfinder.ontology.titles import TitleResolver

        resolver = TitleResolver.from_ir(_load_ir(cfg), cfg.titles)
    graph = TransitionGraph.build(
        moves,
        make_node_fn(cfg.graph.transition, resolver),
        cutoff,
        cfg.graph.transition,
        {"positions": str(args.positions)},
    )
    out = (
        Path(cfg.paths.artifacts)
        / "graphs"
        / "transition"
        / f"{config_digest(cfg)}_{cutoff.date().isoformat()}"
    )
    graph.save(out)
    meta = graph.meta
    print(
        f"transition graph [{cfg.graph.transition.node}, cutoff {meta['cutoff']}]: "
        f"{meta['n_nodes']} nodes, {meta['n_edges']} edges, "
        f"{meta['moves_unresolved']} move(s) with an unresolvable title"
    )
    print(f"written to {out}")
    return 0


def _cmd_profile(args: argparse.Namespace, cfg: WayfinderConfig) -> int:
    from wayfinder.graph import SkillGraph
    from wayfinder.priors.title_prior import TitlePrior
    from wayfinder.profile import ProfileBuilder

    prior = TitlePrior.build(_load_ir(cfg), cfg)
    graph = None
    if not args.no_graph:
        graph = SkillGraph.build(prior.profiles, prior.ontology.vocabulary, cfg.graph.skill)
    profile = ProfileBuilder(prior.ontology, prior, cfg.profile, graph).build(
        args.skill, args.title
    )
    e = profile.evidence
    print(
        f"profile: title={args.title!r} ({e.title_method}), "
        f"{e.n_skill_strings} skill string(s), {e.n_resolved_strings} resolved"
    )
    if e.unresolved_skills:
        print(f"  unresolved: {', '.join(e.unresolved_skills)}")
    mass = ", ".join(f"{tier}={value:.2f}" for tier, value in e.mass.items())
    print(
        f"  evidence score {e.score:.3f} "
        f"(confidence {e.confidence:.3f}, support {e.support:.2f}); mass {mass}"
    )
    for rank, (skill_id, value) in enumerate(profile.top(args.top), start=1):
        provenance = " ".join(
            f"{tier[0]}={contribution:.2f}"
            for tier, contribution in sorted(profile.provenance[skill_id].items())
        )
        name = prior.ontology.name(skill_id)
        print(f"  {rank:>3}. {value:6.3f}  {skill_id:<40} {name}  [{provenance}]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wayfinder", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    parser.add_argument(
        "--config", type=Path, default=None, help="YAML config (default: configs/default.yaml)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="validate O*NET text files and cache the IR to parquet")
    p.add_argument("--raw", type=Path, default=None, help="default: paths.onet_raw")
    p.add_argument("--out", type=Path, default=None, help="default: paths.onet_interim")
    p.add_argument("--force", action="store_true", help="rebuild even if the cache is fresh")
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("resolve-title", help="map a job title to O*NET occupations")
    p.add_argument("title")
    p.set_defaults(func=_cmd_resolve_title)

    p = sub.add_parser("resolve-skill", help="map a raw skill string to canonical skills")
    p.add_argument("skill")
    p.set_defaults(func=_cmd_resolve_skill)

    p = sub.add_parser("prior", help="ranked skill distribution for a job title")
    p.add_argument("title")
    p.add_argument("--top", type=int, default=20, help="how many skills to show")
    p.set_defaults(func=_cmd_prior)

    p = sub.add_parser("build-prior", help="write the title prior artefact to artifacts/")
    p.set_defaults(func=_cmd_build_prior)
    p = sub.add_parser("build-skill-graph", help="write the skill co-occurrence graph")
    p.set_defaults(func=_cmd_build_skill_graph)

    p = sub.add_parser("build-transition-graph", help="write the role transition graph")
    p.add_argument("--positions", type=Path, required=True, help="positions CSV or parquet")
    p.add_argument("--cutoff", required=True, help="YYYY-MM-DD; later moves are refused")
    p.set_defaults(func=_cmd_build_transition_graph)

    p = sub.add_parser("profile", help="evidence-tiered skill vector for a person")
    p.add_argument("--title", default=None, help="current job title")
    p.add_argument("--skill", action="append", default=[], help="repeatable raw skill string")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--no-graph", action="store_true", help="drop the graph-adjacent tier")
    p.set_defaults(func=_cmd_profile)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args, load_config(args.config))
    except (FileNotFoundError, SchemaError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
