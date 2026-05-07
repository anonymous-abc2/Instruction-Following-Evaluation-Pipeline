"""Build a networkx DiGraph from a ConstraintGraph and validate all 8 invariants."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx

from eval_harness.models import (
    ConstraintGraph,
    EdgeType,
    NodeType,
)


class GraphValidationError(Exception):
    """Raised when the constraint graph violates a structural invariant."""

    def __init__(self, violations: list[str]):
        self.violations = violations
        super().__init__(
            "Graph validation failed:\n" + "\n".join(f"  - {v}" for v in violations)
        )


def build_graph(cg: ConstraintGraph) -> nx.DiGraph:
    """Convert a ConstraintGraph model into a networkx DiGraph.

    Each node stores its full Constraint data as attributes.
    Each edge stores its EdgeType.
    """
    G = nx.DiGraph()

    node_map = {c.id: c for c in cg.constraints}
    for c in cg.constraints:
        G.add_node(c.id, **c.model_dump())

    for e in cg.edges:
        if e.source not in node_map:
            raise GraphValidationError(
                [f"Edge references unknown source node: {e.source}"]
            )
        if e.target not in node_map:
            raise GraphValidationError(
                [f"Edge references unknown target node: {e.target}"]
            )
        G.add_edge(e.source, e.target, type=e.type.value)

    return G


def validate_graph(G: nx.DiGraph) -> list[str]:
    """Run all 8 invariant checks. Returns list of violation messages (empty = valid)."""
    violations: list[str] = []

    depends_on_sub = G.edge_subgraph(
        [(u, v) for u, v, d in G.edges(data=True) if d["type"] == EdgeType.DEPENDS_ON.value]
    ).copy()

    if not nx.is_directed_acyclic_graph(depends_on_sub):
        cycles = list(nx.simple_cycles(depends_on_sub))
        for cyc in cycles[:3]:
            violations.append(f"[INV-1 DAG] Cycle in DEPENDS_ON: {' → '.join(cyc)}")

    for nid, attrs in G.nodes(data=True):
        if attrs["node_type"] == NodeType.BRANCH.value:
            incoming_cond = [
                u
                for u, _, d in G.in_edges(nid, data=True)
                if d["type"] == EdgeType.CONDITIONS.value
            ]
            if len(incoming_cond) == 0:
                violations.append(
                    f"[INV-2 Parentage] Branch node {nid} has no incoming CONDITIONS edge (orphan branch)"
                )
            elif len(incoming_cond) > 1:
                violations.append(
                    f"[INV-2 Parentage] Branch node {nid} has multiple incoming CONDITIONS edges: {incoming_cond}"
                )

    for nid, attrs in G.nodes(data=True):
        if attrs["node_type"] == NodeType.CONDITION.value:
            outgoing_cond = [
                v
                for _, v, d in G.out_edges(nid, data=True)
                if d["type"] == EdgeType.CONDITIONS.value
            ]
            if len(outgoing_cond) < 1:
                violations.append(
                    f"[INV-3 Fanout] Condition node {nid} has no outgoing CONDITIONS edges"
                )

    bg_to_cond: dict[str, set[str]] = defaultdict(set)
    for nid, attrs in G.nodes(data=True):
        if attrs["node_type"] == NodeType.BRANCH.value and attrs.get("branch_group"):
            parents = [
                u
                for u, _, d in G.in_edges(nid, data=True)
                if d["type"] == EdgeType.CONDITIONS.value
            ]
            for p in parents:
                bg_to_cond[attrs["branch_group"]].add(p)
    for bg, conds in bg_to_cond.items():
        if len(conds) > 1:
            violations.append(
                f"[INV-4 BG Consistency] branch_group {bg} has branches from multiple condition nodes: {conds}"
            )

    for u, v in G.edges():
        if u == v:
            violations.append(f"[INV-5 Self-loop] Node {u} has an edge to itself")

    for nid, attrs in G.nodes(data=True):
        nt = attrs["node_type"]
        if nt == NodeType.CONDITION.value:
            bad_out = [
                (nid, v, d["type"])
                for _, v, d in G.out_edges(nid, data=True)
                if d["type"] == EdgeType.DEPENDS_ON.value
            ]
            if bad_out:
                violations.append(
                    f"[INV-6 EdgeType] Condition node {nid} has outgoing DEPENDS_ON edges: {bad_out}"
                )
        elif nt == NodeType.ACTION.value:
            bad_out = [
                (nid, v, d["type"])
                for _, v, d in G.out_edges(nid, data=True)
                if d["type"] == EdgeType.CONDITIONS.value
            ]
            if bad_out:
                violations.append(
                    f"[INV-6 EdgeType] Action node {nid} has outgoing CONDITIONS edges: {bad_out}"
                )

    bg_members: dict[str, list[str]] = defaultdict(list)
    for nid, attrs in G.nodes(data=True):
        bg = attrs.get("branch_group")
        if bg:
            bg_members[bg].append(nid)

    for bg, members in bg_members.items():
        member_set = set(members)
        for m in members:
            for _, v, d in G.out_edges(m, data=True):
                if d["type"] == EdgeType.DEPENDS_ON.value and v in member_set:
                    violations.append(
                        f"[INV-7 MutualExcl] Branch {m} has DEPENDS_ON edge to sibling branch {v} in group {bg}"
                    )
            for u, _, d in G.in_edges(m, data=True):
                if d["type"] == EdgeType.DEPENDS_ON.value and u in member_set:
                    violations.append(
                        f"[INV-7 MutualExcl] Branch {m} has incoming DEPENDS_ON from sibling branch {u} in group {bg}"
                    )

    for nid in G.nodes():
        incoming_branches: dict[str, list[str]] = defaultdict(list)
        for u, _, d in G.in_edges(nid, data=True):
            if d["type"] == EdgeType.DEPENDS_ON.value:
                u_attrs = G.nodes[u]
                bg = u_attrs.get("branch_group")
                if bg:
                    incoming_branches[bg].append(u)

        for bg, sources in incoming_branches.items():
            expected = set(bg_members.get(bg, []))
            actual = set(sources)
            if actual != expected and len(actual) > 0:
                missing = expected - actual
                if missing:
                    violations.append(
                        f"[INV-8 FanIn] Node {nid} depends on branches {actual} of group {bg} "
                        f"but is missing dependencies from: {missing}"
                    )

    return violations
