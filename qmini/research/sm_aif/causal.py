from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Mapping

import torch


@dataclass(frozen=True)
class FiniteCausalModel:
    """Exact finite discrete DAG by explicit conditional probability tables.

    Nodes must be listed in a topological order. For node i, its CPT shape is
    (*cardinalities[parent_1], ..., cardinalities[parent_k], cardinality_i).
    Exact enumeration is exponential in node count and intended for tiny
    causal examples and counterfactual unit tests, not large model inference.
    """

    cardinalities: tuple[int, ...]
    parents: tuple[tuple[int, ...], ...]
    conditional_tables: tuple[torch.Tensor, ...]
    max_joint_states: int = 1_000_000

    def __post_init__(self) -> None:
        n = len(self.cardinalities)
        if n < 1 or len(self.parents) != n or len(self.conditional_tables) != n:
            raise ValueError("A causal model requires matching non-empty node, parent and CPT lists.")
        if any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in self.cardinalities):
            raise ValueError("Node cardinalities must be positive integers.")
        if (
            isinstance(self.max_joint_states, bool)
            or not isinstance(self.max_joint_states, int)
            or self.max_joint_states < 1
        ):
            raise ValueError("max_joint_states must be a positive integer.")
        if math.prod(self.cardinalities) > self.max_joint_states:
            raise ValueError(
                f"Exact enumeration requires {math.prod(self.cardinalities)} states, "
                f"exceeding max_joint_states={self.max_joint_states}."
            )
        reference = self.conditional_tables[0]
        if not isinstance(reference, torch.Tensor) or reference.dtype not in (torch.float32, torch.float64):
            raise TypeError("CPTs must be float32/float64 tensors.")
        for node, (parents, table) in enumerate(zip(self.parents, self.conditional_tables)):
            if len(set(parents)) != len(parents):
                raise ValueError(f"Node {node} has duplicate parents.")
            if any(isinstance(p, bool) or not isinstance(p, int) or p < 0 or p >= node for p in parents):
                raise ValueError(f"Parents for node {node} must be distinct earlier topological indices.")
            expected = tuple(self.cardinalities[p] for p in parents) + (self.cardinalities[node],)
            if not isinstance(table, torch.Tensor) or table.shape != expected:
                raise ValueError(f"CPT for node {node} must have shape {expected}.")
            if (
                table.dtype != reference.dtype
                or table.device != reference.device
                or not torch.isfinite(table).all()
                or bool((table < 0).any().detach().cpu())
            ):
                raise ValueError(f"CPT for node {node} must be finite, non-negative and share dtype/device.")
            row_sums = table.sum(dim=-1)
            if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6, rtol=1e-6):
                raise ValueError(f"Every conditional row of node {node} must sum to one.")

    @property
    def num_nodes(self) -> int:
        return len(self.cardinalities)

    def joint(self, interventions: Mapping[int, int] | None = None) -> torch.Tensor:
        """Return the joint distribution after hard interventions do(X_i=x)."""
        state_count = math.prod(self.cardinalities)
        if state_count > self.max_joint_states:
            raise ValueError(
                f"Exact enumeration requires {state_count} states, "
                f"exceeding max_joint_states={self.max_joint_states}."
            )
        interventions = dict(interventions or {})
        for node, state in interventions.items():
            if isinstance(node, bool) or not isinstance(node, int) or not 0 <= node < self.num_nodes:
                raise ValueError(f"Unknown intervention node: {node!r}.")
            if isinstance(state, bool) or not isinstance(state, int) or not 0 <= state < self.cardinalities[node]:
                raise ValueError(f"Intervention state is invalid for node {node}.")

        assignments = torch.tensor(
            list(product(*(range(size) for size in self.cardinalities))),
            device=self.conditional_tables[0].device,
            dtype=torch.long,
        )
        probabilities = torch.ones(
            assignments.shape[0],
            device=assignments.device,
            dtype=self.conditional_tables[0].dtype,
        )
        for node, (parents, table) in enumerate(zip(self.parents, self.conditional_tables)):
            if node in interventions:
                probabilities = probabilities * (assignments[:, node] == interventions[node]).to(probabilities.dtype)
            else:
                indices = tuple(assignments[:, parent] for parent in parents) + (assignments[:, node],)
                probabilities = probabilities * table[indices]
        return probabilities.reshape(self.cardinalities)

    def marginal(
        self,
        query_node: int,
        *,
        interventions: Mapping[int, int] | None = None,
    ) -> torch.Tensor:
        """Return p(X_query | do(interventions)) by exact enumeration."""
        if isinstance(query_node, bool) or not isinstance(query_node, int) or not 0 <= query_node < self.num_nodes:
            raise ValueError("query_node is out of range.")
        joint = self.joint(interventions)
        reduction_dims = tuple(index for index in range(self.num_nodes) if index != query_node)
        return joint.sum(dim=reduction_dims) if reduction_dims else joint

    def posterior(
        self,
        query_node: int,
        evidence: Mapping[int, int],
        *,
        interventions: Mapping[int, int] | None = None,
    ) -> torch.Tensor:
        """Return p(X_query | evidence, do(interventions)) by exact enumeration."""
        if isinstance(query_node, bool) or not isinstance(query_node, int) or not 0 <= query_node < self.num_nodes:
            raise ValueError("query_node is out of range.")
        joint = self.joint(interventions)
        conditioned = joint
        for node, state in evidence.items():
            if isinstance(node, bool) or not isinstance(node, int) or not 0 <= node < self.num_nodes:
                raise ValueError(f"Unknown evidence node: {node!r}.")
            if isinstance(state, bool) or not isinstance(state, int) or not 0 <= state < self.cardinalities[node]:
                raise ValueError(f"Evidence state is invalid for node {node}.")
            shape = [1] * self.num_nodes
            shape[node] = self.cardinalities[node]
            states = torch.arange(self.cardinalities[node], device=joint.device).reshape(shape)
            conditioned = torch.where(states == state, conditioned, torch.zeros_like(conditioned))
        evidence_mass = conditioned.sum()
        if not torch.isfinite(evidence_mass) or float(evidence_mass.detach().cpu()) <= 0:
            raise ValueError("Evidence has zero probability under the specified intervention.")
        conditioned = conditioned / evidence_mass
        reduction_dims = tuple(index for index in range(self.num_nodes) if index != query_node)
        return conditioned.sum(dim=reduction_dims) if reduction_dims else conditioned
