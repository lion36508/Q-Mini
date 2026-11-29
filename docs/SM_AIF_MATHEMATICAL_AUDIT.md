# SM-AIF mathematical audit and implementation boundary

**Status: research hypothesis / experimental synthesis.** The submitted SM-AIF description combines several established mathematical tools, but it does not yet define one closed, fully specified theory or demonstrate the claimed end-to-end capabilities. This audit records which identities are valid, which conclusions require extra assumptions, and what the first code prototype does and does not implement.

## Executive assessment

The defensible route is to treat SM-AIF as a modular research programme. Start with operators whose invariants can be checked exactly, then test learning and task performance, and only then make complexity or energy claims. The current Q-Mini forward path is deliberately left unchanged in this branch.

The repository baseline is already an attention-free causal-convolution plus diagonal state-space model with sparse Top-1 experts and Q2-v2 deployment weights. Its recurrent state is a compressed learned state, not a lossless transcript, and its weights are not modified during ordinary inference. SM-AIF experiments therefore live under qmini.research.sm_aif and are opt-in.

## 1. Circuit complexity: the central claim is not proved

There are formal results showing that certain fixed-depth, log-precision Transformer families can be simulated by uniform constant-depth threshold circuits, giving a TC0 upper bound for the language-recognition setting studied. Separate results connect tracking non-solvable finite automata (including S5-type examples) to the open separation between TC0 and NC1. These are conditional lower bounds for carefully specified computational models, not a theorem that every modern language model, recurrent system, tool-using agent, or iterative decoder is incapable of such tasks.

Three distinctions must remain explicit:

1. A fixed-depth, single-pass model is not the same computational object as an autoregressive system that performs a number of serial decode steps growing with input length.
2. A finite-dimensional non-commutative flow does not, by itself, prove an NC1 lower bound or a TC0 separation. The precision, state encoding, time discretization, number of iterations, and input/output maps all matter.
3. The conjecture TC0 != NC1 remains unproved. Any SM-AIF claim of exceeding TC0 needs a formal machine/circuit model and a reduction or a reproducible empirical result on a clearly specified task.

The S5 word problem and Boolean formula value problem are useful stress tests, but benchmark success alone is not a proof of a complexity-class separation.

Reference: [Merrill, Sabharwal & Smith (2022), Saturated Transformers are Constant-Depth Threshold Circuits](https://aclanthology.org/2022.tacl-1.49/).

## 2. GENERIC / metriplectic dynamics: the algebraic core

For a finite-dimensional state z, the GENERIC form is

\[
\dot z = L(z)\nabla E(z) + M(z)\nabla S(z),
\]

with the structural conditions

\[
L^T=-L,\qquad M^T=M\succeq 0,\qquad
L\nabla S=0,\qquad M\nabla E=0.
\]

They imply

\[
\frac{dE}{dt}=\nabla E^T\dot z=0,
\qquad
\frac{dS}{dt}=\nabla S^T\dot z
=\nabla S^T M\nabla S\geq 0.
\]

For the first identity, the skew term contributes zero and the dissipative term vanishes by M grad(E)=0. For the second, the reversible term vanishes by L grad(S)=0 and positive-semidefiniteness gives the inequality.

A constructive finite-dimensional parameterization is

\[
P_f^\perp=I-\frac{\nabla f\nabla f^T}{\|\nabla f\|^2},
\quad
L=P_S^\perp A P_S^\perp,
\quad
M=P_E^\perp GG^T P_E^\perp,
\]

where A is skew-symmetric and G is an arbitrary real matrix. On a domain where both gradients are nonzero, this guarantees the algebraic degeneracy conditions and M positive-semidefinite, up to numerical precision.

**Important qualification:** skew-symmetry alone does not make a state-dependent L a valid Poisson tensor. A Poisson structure must also satisfy the Jacobi identity (and the appropriate regularity/Leibniz conditions). The projected construction above is an algebraic GENERIC prototype; it does not prove Jacobi for a general learned A(z). If the gradients approach zero, the projector also becomes ill-conditioned and requires an explicitly designed degenerate-state treatment.

Likewise, symplecticity and volume preservation do not follow from an arbitrary skew matrix field. They require the appropriate non-degenerate Poisson/symplectic structure and flow assumptions. A Lie-Poisson system can be degenerate and does not generally preserve ordinary Euclidean volume.

References: [GENERIC formulation and degeneracy conditions](https://www.sciencedirect.com/science/article/pii/S0378437115007712); [nonequilibrium statistical mechanics overview](https://doi.org/10.1515/jnet-2020-0068).

## 3. Landauer accounting: reversible is not zero-energy hardware

At 300 K, the single-bit Landauer heat scale is

\[
k_B T\ln 2 \approx 2.871\times 10^{-21}\;\mathrm{J}.
\]

This is a lower bound for logically irreversible erasure in the appropriate thermodynamic setting, not a universal energy-per-FLOP bound. Multiplying it by 50 to obtain a notional FLOP cost is valid only under the explicit assumption that the operation irreversibly erases 50 independent bits. There is no universal mapping from one FLOP to 50 bit erasures.

Logical reversibility can avoid the Landauer erasure cost for the reversible part of an algorithm, but it does not mean zero physical energy: finite-time control, switching, error correction, readout, communication, leakage, and heat-bath coupling still matter. Hardware comparisons must therefore report measured joules per token or per task under a stated workload, precision, device, and measurement method.

References: [Landauer principle overview](https://plato.stanford.edu/entries/information-entropy/); [Fundamental Energy Requirement of Reversible Quantum Operations (2021)](https://doi.org/10.1103/PhysRevX.11.021014).

## 4. Sheaf Laplacians: valid local algebra, but persistence and semantics are missing

For a finite-dimensional cellular sheaf, restriction maps determine a cochain differential. For an oriented graph edge e=(u,v), one common degree-0 discrepancy is

\[
(\delta_0 x)_e=R_{v\to e}x_v-R_{u\to e}x_u.
\]

For a cochain complex with inner products, the degree-k Hodge Laplacian is

\[
\Delta_k=\delta_{k-1}\delta_{k-1}^T+
\delta_k^T\delta_k.
\]

It is symmetric positive-semidefinite, and its kernel consists of harmonic cochains. For degree zero, ker(delta_0) is the space of global sections.

This does not automatically make nonzero cohomology a detector of every semantic contradiction. The meaning of a stalk, restriction map, and obstruction must be defined for the task. A persistent sheaf Laplacian additionally needs a filtration and compatible inclusion/restriction maps; merely writing an interval-indexed symbol does not specify the persistent operator.

The initial prototype provides a small dense reference coboundary builder and Hodge Laplacian. It is not a sparse GPU implementation and does not implement persistent sheaf cohomology.

## 5. Active inference, Wasserstein geometry and TUR: definitions need tightening

Variational free energy can be written as

\[
F[q]=\mathbb E_q[\log q(s)-\log p(o,s)]
= D_{KL}(q(s)\|p(s\mid o))-\log p(o).
\]

This identity depends on the chosen generative model and variational family. Expected-free-energy decompositions vary by convention and must state exactly how risk, ambiguity, epistemic value, and preferences are defined. A phrase such as metacognitive particles is not yet a mathematical object until its state space, conditional-independence structure, and update rule are specified.

The Benamou-Brenier dynamic formulation gives a kinetic-action characterization of W2:

\[
W_2^2(p_0,p_\tau)
=\inf_{(p_t,v_t)}
\int_0^\tau\!\int \|v_t(x)\|^2p_t(x)\,dx\,dt,
\]

subject to the continuity equation and endpoint constraints (with conventions determining whether a factor of 1/2 is included). This is a transport action, not automatically thermodynamic entropy production. A physical dissipation statement requires a specified mobility, temperature, stochastic dynamics, and constitutive law.

Wasserstein and Fisher-Rao geometries are distinct geometries on probability distributions; they are not generally identical merely because a system is near equilibrium. Any claimed local equivalence needs a model-specific metric calculation.

The steady-state thermodynamic uncertainty relation constrains current fluctuations under particular stochastic-dynamics assumptions. The proposed mutual-information inequality I < log(1+Sigma) is not a generic corollary of the standard TUR as written. It needs a precise definition of I and Sigma, the stochastic process class, and a derivation.

References: [Wasserstein and Fisher-Rao geometries](https://www.sciencedirect.com/science/article/abs/pii/S0022247X24003573); [information geometry of Wasserstein statistics](https://link.springer.com/article/10.1007/s41884-024-00139-y).

## 6. Bayesian lenses and topos causal models: promising language, no operational semantics yet

A Bayesian lens must specify the category, objects, stochastic maps, disintegration assumptions, and the exact reverse/update map. A reverse Bayesian update is generally prior-dependent and may be undefined where the relevant marginal probability is zero. Composition up to almost-equality needs a measure-theoretic statement.

Similarly, a topos model does not implement Pearl's do-calculus merely by interpreting interventions as subobjects. The causal graph, intervention semantics, observational/interventional distributions, and soundness theorem must be specified. These components remain a formal research design, not implemented code.

## 7. MERA and VSA: useful representations, no automatic language compression theorem

MERA is well motivated for certain multiscale and critical systems with logarithmic entanglement scaling. It does not imply that arbitrary natural-language dependencies can be compressed by 100x at a fixed quality level. A trained tensor-network module would need matched-compute and held-out-quality comparisons.

VSA/HDC operations can be cheap and robust in high-dimensional representations, but capacity depends on dimension, code family, number of bundled items, noise, and retrieval threshold. The O(D) cost of one vector operation is not a proof that deep symbolic composition is reliable or that total memory traffic is negligible.

## 8. Event-driven jumps, e-prop and test-time adaptation

A tilted Lévy jump measure requires integrability and absolute-continuity conditions for the change of measure. The exponential tilt is not automatically a valid Lévy measure for every potential phi and base measure.

e-prop factorizes online recurrent-network learning into local eligibility traces and learning signals. It is designed as an online approximation to BPTT in general; its accuracy depends on the network and learning-signal construction. It is not a blanket proof of exact gradient learning for an arbitrary language model.

Test-time training is an additional learning algorithm, not a safety or nonlinearity guarantee. The current Q-Mini inference contract keeps weights immutable. Any adaptation experiment must be opt-in, bounded, separately checkpointed, and evaluated for forgetting and drift.

Reference: [Bellec et al. (2020), A solution to the learning dilemma for recurrent networks of spiking neurons](https://www.nature.com/articles/s41467-020-17236-y).

## 9. CLBF / control barrier functions: conditional safety guarantees

For a control-affine system xdot=f(x)+g(x)u, a common CBF condition is

\[
L_f h(x)+L_g h(x)u+\alpha(h(x))\geq 0,
\]

where alpha is an extended class-K function. Under the theorem's regularity assumptions, feasibility, and an initially safe state, satisfying the barrier inequality can ensure forward invariance of the safe set.

This is a constraint on an explicit dynamical system and admissible controls. It is not a universal semantic safety guarantee for a language model. Multiple constraints, actuator bounds, infeasibility handling, model uncertainty, and discrete-time implementation must be specified. The prototype in this branch only solves the exact Euclidean projection onto one affine half-space, useful as a unit-testable reference filter.

References: [Ames et al., Control Barrier Function Based Quadratic Programs](https://doi.org/10.1109/TAC.2016.2638961); [analysis of CBF-QP equilibria](https://doi.org/10.1016/j.automatica.2023.111359).

## 10. Compute and energy table: the current ratios are not benchmark results

The proposed SM-AIF estimate is built from assumptions such as 100x effective parameter compression and 2% event activity. Neither is measured in the supplied design. The Transformer side counts FLOPs, while the SM-AIF side is labelled active operations; those units must be normalized before the ratios are interpreted. A sparse event count also needs the cost of event detection, routing, memory movement, tensor construction, synchronization, and output projection.

The H100 efficiency figure and biological synaptic-operation comparison also need a cited, workload-matched measurement protocol. Synaptic events and FLOPs are not interchangeable primitive operations. For a credible report, measure:
- prefill and decode separately;
- joules/token and joules/task on the same device and precision;
- peak RAM/VRAM and memory bandwidth;
- active event fraction and event-detection overhead;
- quality on frozen held-out tasks;
- thermal steady-state performance, not only cold-start throughput.

Do not describe the tabulated 5,000x–98,000x ratios as achieved savings.

## Current implementation boundary in this branch

Implemented as small reference primitives:
- graph cellular-sheaf degree-0 coboundary construction;
- finite-dimensional Hodge Laplacian with the cochain condition checked;
- projected algebraic GENERIC operators satisfying skew/symmetry, PSD, and degeneracy properties;
- exact projection onto a single affine safety half-space.

Not implemented:
- persistent sheaf Laplacians or learned semantic sheaves;
- a Poisson tensor with a proved Jacobi identity;
- a complete Bayesian Active Inference agent or W2 optimizer;
- a TUR-derived information bound;
- dependent Bayesian lenses or topos causal inference;
- MERA/VSA memory integration;
- tilted Lévy spiking dynamics or e-prop language-model training;
- a full nonlinear CLBF-QP controller;
- an SM-AIF replacement for the Q-Mini sequence mixer.

These boundaries are deliberate. A working unit-tested primitive is more valuable than a seven-pillar architecture whose equations and resource claims cannot yet be reproduced.
