"""Q-Mini numerical stability, causal routing, and training safeguards."""
from .safe_math import (
    ProgressiveReZeroGate,
    apply_doc_boundary_reset,
    output_z_loss,
    safe_arccosh,
    safe_exp,
    safe_l2_normalize,
    safe_log,
    safe_norm,
    smooth_state_ceiling,
    softcap_logits,
)
from .causal_router import (
    CausalRouterState,
    CausalRoutingOutput,
    CausalSinkhornRouter,
)
from .grad_shield import (
    LossSpikeCircuitBreaker,
    TaskFirstGradShield,
    trust_region_clip_update,
)
from .collapse_guard import (
    DormantNeuronReviver,
    LossGatedCurriculum,
    vicreg_anti_collapse_loss,
)
from .preflight_auditor import PreFlightAuditor

__all__ = [
    "CausalRouterState",
    "CausalRoutingOutput",
    "CausalSinkhornRouter",
    "DormantNeuronReviver",
    "LossGatedCurriculum",
    "LossSpikeCircuitBreaker",
    "PreFlightAuditor",
    "ProgressiveReZeroGate",
    "TaskFirstGradShield",
    "apply_doc_boundary_reset",
    "output_z_loss",
    "safe_arccosh",
    "safe_exp",
    "safe_l2_normalize",
    "safe_log",
    "safe_norm",
    "smooth_state_ceiling",
    "softcap_logits",
    "trust_region_clip_update",
    "vicreg_anti_collapse_loss",
]
