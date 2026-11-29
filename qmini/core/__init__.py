"""Q-Mini-LDL cognitive integration modules.

This package is an opt-in architecture extension. It does not replace the
stable Q2-v2 QMiniMoE baseline in :mod:\`qmini.model\`.
"""
from .hyper_connect import (
    ManifoldHyperConnections,
    StreamCollapse,
    StreamExpand,
    project_birkhoff,
)
from .workspace_bridge import GlobalWorkspaceBridge, sparsemax
from .sparse_ffn import EventSparseReLU2FFN, SinkhornSharedRoutedMoE
from .silent_loop import (
    LoopLoRAGuard,
    PortHamiltonianField,
    SilentThinkingEngine,
    compute_lyapunov_ftle,
)
from .qmini_ldl import MemoryBlockProtocol, QMiniLDL, QMiniLDLBlock, QMiniLDLConfig

__all__ = [
    "EventSparseReLU2FFN",
    "GlobalWorkspaceBridge",
    "LoopLoRAGuard",
    "ManifoldHyperConnections",
    "MemoryBlockProtocol",
    "PortHamiltonianField",
    "QMiniLDL",
    "QMiniLDLBlock",
    "QMiniLDLConfig",
    "SilentThinkingEngine",
    "SinkhornSharedRoutedMoE",
    "StreamCollapse",
    "StreamExpand",
    "compute_lyapunov_ftle",
    "project_birkhoff",
    "sparsemax",
]
