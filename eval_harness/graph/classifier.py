"""Derive structure labels and constraint counts purely from graph topology."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx

from eval_harness.models import (
    ClassificationResult,
    ConstraintCounts,
    EdgeType,
    NodeType,
)
from eval_harness.models.graph import StructureLabel


def classify(G: nx.DiGraph) -> ClassificationResult:
    """Classify structure labels and compute constraint counts from a validated graph."""

    labels: list[StructureLabel] = []

    has_depends_on = any(
        d["type"] == EdgeType.DEPENDS_ON.value for _, _, d in G.edges(data=True)
    )
    has_conditions = any(
        d["type"] == EdgeType.CONDITIONS.value for _, _, d in G.edges(data=True)
    )

    action_nodes = [
        nid for nid, a in G.nodes(data=True) if a["node_type"] == NodeType.ACTION.value
    ]
    branch_nodes = [
        nid for nid, a in G.nodes(data=True) if a["node_type"] == NodeType.BRANCH.value
    ]
    evaluable_nodes = action_nodes + branch_nodes
    total_constraints = len(evaluable_nodes)

    num_edges = sum(
        1
        for _, _, d in G.edges(data=True)
        if d["type"] in (EdgeType.DEPENDS_ON.value, EdgeType.CONDITIONS.value)
    )

    if total_constraints <= 2 and num_edges == 0:
        labels.append(StructureLabel.SIMPLE)

    if has_depends_on:
        labels.append(StructureLabel.CHAIN)

    if has_conditions:
        labels.append(StructureLabel.CONDITIONAL)

    undirected = G.to_undirected()
    num_wcc = nx.number_connected_components(undirected)
    if num_wcc >= 2 and total_constraints >= 3:
        labels.append(StructureLabel.PARALLEL)

    always_active = len(action_nodes)

    conditional_groups: dict[str, list[str]] = defaultdict(list)
    for nid in branch_nodes:
        bg = G.nodes[nid].get("branch_group")
        if bg:
            conditional_groups[bg].append(nid)

    max_evaluable = always_active + len(conditional_groups)
    min_evaluable = always_active

    counts = ConstraintCounts(
        total_constraints=total_constraints,
        always_active=always_active,
        conditional_groups=dict(conditional_groups),
        max_evaluable=max_evaluable,
        min_evaluable=min_evaluable,
    )

    if not labels:
        labels.append(StructureLabel.SIMPLE)

    return ClassificationResult(structure_labels=labels, counts=counts)
