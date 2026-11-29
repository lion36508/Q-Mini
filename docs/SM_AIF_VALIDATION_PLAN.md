# SM-AIF staged validation plan for Q-Mini

This plan turns the submitted synthesis into testable milestones. All work remains on the research branch until results justify any integration. The existing Q-Mini model, Q2-v2 format, tokenizer, training path, and default inference behavior remain unchanged.

## Experimental rules

- No external pretrained weights. Initialize all experimental modules from their own configuration and recorded seed.
- Keep the existing attention-free Q-Mini model as a baseline.
- Keep experiments opt-in and independently removable.
- Every claim must name the tested configuration, hardware, dtype, context length, data split, seed, and measurement method.
- Separate a mathematical invariant test from a task-capability result and from a hardware-performance result.
- A CI smoke test is not evidence of general intelligence, assistant quality, a complexity-class separation, or energy superiority.

## Stage 0 — mathematical invariants (first implementation)

The initial Python reference modules expose the finite-dimensional algebra before any model integration.

Acceptance tests:
1. Sheaf edge discrepancies match hand-computed restriction-map examples.
2. Hodge Laplacians are symmetric positive-semidefinite within numerical tolerance.
3. Supplied adjacent coboundary maps satisfy delta_k delta_(k-1)=0.
4. Projected GENERIC operators satisfy L^T=-L, M^T=M, M positive-semidefinite, L grad(S)=0, and M grad(E)=0.
5. The resulting vector field satisfies dE/dt=0 and dS/dt>=0 within declared floating-point tolerances.
6. The one-constraint safety projection is the closest feasible point in Euclidean norm and rejects an infeasible zero-normal constraint.

These tests establish only the finite-dimensional algebra. They do not prove the Jacobi identity for a learned state-dependent Poisson tensor, persistent cohomology, or nonlinear closed-loop safety.

## Stage 1 — toy dynamics and ablations

Implement reproducible 2D/3D and then 16D synthetic benchmarks:
- conservative-only flow: L grad(E), measure energy drift and reversibility error;
- dissipative-only flow: M grad(S), measure entropy monotonicity and energy conservation;
- combined metriplectic flow: compare Euler, midpoint, and structure-preserving integrators;
- ablate the projection, skew symmetry, and PSD factorization to demonstrate which invariant each condition supplies;
- sweep step size, dtype, gradient norms, and near-degenerate states.

Acceptance: report maximum and RMS energy drift, minimum entropy increment, solver error, wall-clock time, and all failed seeds. Do not report machine-precision invariants for an ordinary Euler integrator without measured results.

## Stage 2 — small structured reasoning experiments

Use deterministic synthetic data with frozen train/validation/test splits:
- permutation composition and S5 word tracking;
- Boolean formula evaluation with increasing formula depth;
- finite-state tracking under long input sequences;
- causal recall and state-reset tests;
- counterfactual toy environments with known structural causal models.

Compare:
1. current Q-Mini baseline;
2. Q-Mini plus a recurrent state update only;
3. Q-Mini plus sheaf consistency features;
4. Q-Mini plus an explicit iterative controller;
5. a small event-triggered variant, only after its event cost is measurable.

Report exact accuracy, length/depth scaling, calibration, tokens/second, peak memory, and ablation deltas. Use paired seeds and confidence intervals. These experiments can compare systems; they cannot prove TC0 != NC1.

## Stage 3 — learning and memory

Only after Stages 0–2:
- define an explicit generative model p(o,s) and variational family q(s);
- define the exact free-energy estimator and policy objective, including preference/risk and epistemic terms;
- compare full BPTT, e-prop, and truncated/local alternatives on a small recurrent task;
- measure gradient cosine similarity, learning curves, stability, and forgetting;
- define a bounded, opt-in test-time adaptation state; do not mutate the published base checkpoint;
- test VSA retrieval error as a function of dimension, bundle size, nesting depth, and noise;
- add MERA only with a concrete tensor-network parameterization and a matched-quality compression experiment.

Acceptance: an ablation must show a reproducible improvement over the same-size baseline without silently increasing compute, memory, or training data.

## Stage 4 — control and safety

Specify the controlled state, action, dynamics, safe set, and disturbances. Then test:
- CBF feasibility across all tested states;
- safe-set forward invariance from safe initial states;
- robustness to bounded model error;
- action-bound compliance;
- solver failure and fallback behavior;
- adversarial and out-of-distribution inputs.

A language-model response policy is not itself a control-affine physical system. Any mapping from model output to actions needs a typed tool boundary, permissions, and human confirmation for consequential actions.

## Stage 5 — hardware and energy

Begin with reproducible CPU/GPU software profiling, then use available edge hardware only after correctness passes:
- PyTorch reference implementation;
- optional compiled CPU kernels;
- event-driven/sparse backend only when it avoids more work than it introduces;
- report power from an appropriate external meter or documented device telemetry, not FLOP-count extrapolation alone;
- measure energy per token and per completed task at matched quality;
- measure ADC/DAC, sensor, memory, communication, and control overhead if analog/photonic/neuro-inspired hardware is ever used.

A phone benchmark must include sustained thermal behavior and peak resident memory. A short synthetic kernel benchmark is not an end-to-end device result.

## Decision gates

- **Research-only:** algebraic primitives pass tests, but no end-to-end accuracy/efficiency gain is established.
- **Experimental integration:** a module has a clear interface and reproducible improvement on held-out tasks with matched compute.
- **Default integration:** improvement survives multiple seeds, failure analysis, numerical stress tests, and device/resource benchmarks without breaking existing Q-Mini acceptance tests.

Until those gates are met, keep SM-AIF an isolated research branch rather than replacing the baseline architecture.
