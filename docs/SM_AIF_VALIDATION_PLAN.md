# SM-AIF staged validation plan for Q-Mini

This plan turns the SM-AIF proposal into isolated experiments. All code remains on the research branch until its mathematical and empirical gates pass. The production Q-Mini model, Q2-v2 format, tokenizer, training loop and inference behavior remain unchanged.

## Experimental rules

- No external pretrained weights.
- Keep the existing attention-free Q-Mini model as the baseline.
- Keep all SM-AIF experiments opt-in and removable.
- Name the configuration, dtype, seed, data split, device, and measurement method for every result.
- Separate mathematical invariants, task accuracy, and hardware measurements.
- A passing unit test is evidence only for the tested assertion, not for a complete theory or a capability claim.

## Stage 0 — finite-dimensional mathematical components

Current reference coverage:
1. Graph-sheaf edge discrepancies and global-section residuals.
2. Euclidean and weighted Hodge Laplacian symmetry/self-adjointness, positive-semidefiniteness, and the cochain condition.
3. Projected GENERIC skew/symmetric/PSD and degeneracy residuals; continuous energy/entropy rates.
4. Categorical variational-free-energy posterior identity and one declared risk/ambiguity EFE decomposition.
5. Finite discrete Sinkhorn marginals, transport coupling and convergence diagnostic.
6. Discrete DAG joint/marginal/posterior computations and hard interventions.
7. Finite categorical Bayesian disintegration, zero-mass observation masks and prior-compatible lens composition.
8. Bipolar VSA binding, bundling, permutation and retrieval.
9. Finite-activity Esscher-tilted compound-Poisson mark law, bounded event allocation and terminal jump-diffusion sample.
10. One-neuron LIF eligibility and three-factor update.
11. One/multi affine half-space projection.

Acceptance: all repository tests pass; edge cases for shape, dtype, non-finite input, impossible probability mass, malformed constraints and non-convergence are tested. Passing this stage does not establish a Jacobi-valid Poisson tensor, persistent cohomology, exact W2, or nonlinear closed-loop safety.

## Stage 1 — structure-preserving dynamical systems

Next implement a discrete-gradient or other structure-preserving time integrator. Test:
- conservative-only flow and reversibility error;
- dissipative-only flow and monotone entropy;
- combined metriplectic flow with exact energy conservation and non-negative entropy increment;
- Euler/midpoint/structure-preserving method comparison;
- step-size, precision, near-degenerate gradient and long-horizon stress tests.

Acceptance: publish max/RMS energy drift, minimum entropy increment, solver residual, convergence rate and all failed seeds. Do not claim machine-precision invariants for ordinary Euler integration.

## Stage 2 — structured reasoning and causal interventions

Use frozen generated datasets:
- S5 permutation-word tracking;
- Boolean formula evaluation at increasing depth;
- finite-state tracking at increasing sequence length;
- state-reset and causal-recall tests;
- counterfactual tasks with known discrete structural causal models.

Compare current Q-Mini, explicit recurrent-state baselines, sheaf-augmented features, and iterative controllers at matched data/parameters/compute. Report accuracy by sequence length/depth, calibration, confidence intervals, throughput and peak memory. These comparisons cannot prove TC0 != NC1.

## Stage 3 — full Active Inference and metric learning

Specify:
- the generative model p(o,s), variational family q(s), and exact estimator;
- preferences and the risk/ambiguity/epistemic decomposition;
- temporal policy posterior and state transition model;
- the role and update rules of metacognitive state.

Compare Sinkhorn-regularized transport against exact small LP reference results to quantify regularization bias. Do not identify entropy-regularized transport with exact W2. Derive any TUR information statement independently.

## Stage 4 — VSA and MERA memory

Measure retrieval error versus vector dimension, number of bundled items, noise, and nesting depth. Implement MERA only after selecting a concrete tensor-network topology, isometry/disentangler constraints, contraction order and objective. Compare against a matched baseline on held-out data; do not assume a fixed compression ratio.

## Stage 5 — online learning and jump dynamics

Extend single-neuron e-prop tests to a recurrent multi-neuron SNN. Compare eligibility updates with full BPTT on small tasks using gradient cosine similarity, loss curves, stability, and memory use. Validate the tilted finite-activity sampler against analytic jump-count and mark-distribution moments before considering infinite-activity Lévy processes.

Any test-time adaptation must be opt-in, bounded, separately checkpointed, and evaluated for forgetting and drift. It must not mutate released model weights during ordinary chat.

## Stage 6 — safety

Specify the controlled state, action, dynamics, safe set, constraints and disturbances. Then test:
- feasibility and solver residuals;
- safe-set forward invariance from safe initial states;
- robustness to bounded model error;
- action bounds and constraint priority;
- infeasible constraints and fail-safe behavior;
- adversarial/out-of-distribution states.

A language-model output is not itself a control-affine physical system. Model outputs require typed tool boundaries, permissions, and confirmation for consequential actions.

## Stage 7 — Q-Mini integration and hardware

Only integrate a primitive after it demonstrates a repeatable held-out improvement. Keep integration behind feature flags and preserve a baseline checkpoint. Then measure:
- quality under fixed data and compute;
- prefill and autoregressive decode separately;
- peak RSS/VRAM and memory bandwidth;
- joules/token and joules/completed task;
- event detection, routing, memory traffic, ADC/DAC and readout overhead;
- sustained thermal performance on actual hardware.

A small synthetic operator benchmark is not an end-to-end handset or energy result.

## Decision gates

- **Research-only:** mathematical component tests pass, but no end-to-end quality or efficiency advantage is established.
- **Experimental integration:** the component has a stable interface and a measured, reproducible improvement on held-out tasks.
- **Default integration:** improvements survive multi-seed, numerical, stress, ablation and device tests without regressing Q-Mini acceptance criteria.

Until those gates pass, SM-AIF remains an isolated research package rather than a replacement for Q-Mini's sequence mixer.
