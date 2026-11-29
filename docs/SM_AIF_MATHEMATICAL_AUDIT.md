# SM-AIF mathematical audit and implementation boundary

**Status: isolated research prototype, not a validated unified cognitive architecture.** This document distinguishes the mathematical identities, executable finite-dimensional primitives, and unimplemented claims. The default Q-Mini model path remains unchanged.

## Executive result

SM-AIF is currently a research programme assembled from several established areas. There is not yet one complete variational action, one closed state-transition law, or one tested agent that operationally joins all seven pillars. The implementation is isolated under qmini.research.sm_aif so that primitives can be tested without changing Q-Mini training, Q2-v2 export, or default inference.

The current branch includes reference implementations for:
- degree-0 graph cellular-sheaf coboundaries and Euclidean/weighted finite-dimensional Hodge Laplacians;
- projected algebraic GENERIC operators and numerical invariant reports;
- finite categorical variational free energy and one explicit risk/ambiguity expected-free-energy convention;
- entropically regularized discrete optimal transport (Sinkhorn) and a debiased Sinkhorn divergence;
- exact finite discrete DAG joint, marginal, posterior, and hard-intervention enumeration;
- bipolar MAP/VSA binding, bundling, permutation, and cosine retrieval;
- finite-activity Esscher-tilted compound-Poisson terminal sampling with a Brownian increment;
- a single-neuron LIF e-prop-style eligibility-trace update;
- exact one-half-space projection and Dykstra projection onto finite intersections of affine half-spaces.

These are separate, explicitly scoped components. Their presence does not prove that one end-to-end SM-AIF agent learns, reasons better, or consumes less energy.

## 1. Circuit complexity: the central claim is not proved

There are formal results showing that certain fixed-depth, log-precision Transformer families can be simulated by uniform constant-depth threshold circuits, giving a TC0 upper bound for the language-recognition setting studied. Separate results connect tracking non-solvable finite automata (including S5-type examples) to the open separation between TC0 and NC1. These are conditional results for carefully specified computational models, not a theorem that every modern language model, recurrent system, iterative decoder, or tool-using agent is incapable of such tasks.

Three distinctions must remain explicit:

1. A fixed-depth, single-pass model is not the same computational object as an autoregressive system that performs a number of serial decode steps growing with input length.
2. A finite-dimensional non-commutative flow does not, by itself, prove an NC1 lower bound or a TC0 separation. Precision, state encoding, time discretization, iteration count, and input/output maps all matter.
3. The conjecture TC0 != NC1 remains unproved. Any SM-AIF claim of exceeding TC0 needs a formal machine/circuit model and a reduction. Benchmark success alone cannot prove a complexity-class separation.

Reference: [Merrill, Sabharwal & Smith (2022), Saturated Transformers are Constant-Depth Threshold Circuits](https://aclanthology.org/2022.tacl-1.49/).

## 2. GENERIC / metriplectic dynamics: algebraic conditions versus a Poisson structure

For finite-dimensional state z, the GENERIC form is

\[
\dot z = L(z)\nabla E(z) + M(z)\nabla S(z),
\]

with

\[
L^T=-L,\qquad M^T=M\succeq0,\qquad
L\nabla S=0,\qquad M\nabla E=0.
\]

These imply

\[
\frac{dE}{dt}=0,\qquad
\frac{dS}{dt}=\nabla S^T M\nabla S\geq0.
\]

A finite-dimensional algebraic parameterization is

\[
P_f^\perp=I-\frac{\nabla f\nabla f^T}{\|\nabla f\|^2},
\quad L=P_S^\perp A P_S^\perp,
\quad M=P_E^\perp GG^T P_E^\perp,
\]

where A is skew-symmetric and the two gradients are nonzero. This constructs the skew, positive-semidefinite, and degeneracy properties up to floating-point error.

**Important qualification:** skew-symmetry alone does not make a state-dependent L a valid Poisson tensor. The Jacobi identity and suitable regularity/Leibniz conditions are also required. The projected construction does not prove Jacobi for a learned A(z). It also does not establish symplecticity or Euclidean volume preservation for an arbitrary state-dependent field. The present code reports algebraic residuals only; it does not integrate a full structure-preserving trajectory.

If either gradient approaches zero, the orthogonal projector becomes ill-conditioned. The current constructor explicitly rejects numerically degenerate gradients rather than silently dividing by a small norm. A continuous extension at critical points remains an open design choice.

References: [GENERIC formulation and degeneracy conditions](https://www.sciencedirect.com/science/article/pii/S0378437115007712); [nonequilibrium statistical mechanics overview](https://doi.org/10.1515/jnet-2020-0068).

## 3. Landauer accounting: reversible is not zero-energy hardware

At 300 K, the single-bit Landauer heat scale is approximately

\[
k_B T\ln 2 \approx 2.871\times10^{-21}\;\mathrm{J}.
\]

This is a lower bound for logically irreversible erasure in the applicable thermodynamic setting, not a universal energy-per-FLOP bound. Multiplying it by 50 produces a notional operation cost only under the explicit assumption that an operation irreversibly erases 50 independent bits. There is no universal mapping from one FLOP to 50 bit erasures.

Logical reversibility can avoid the Landauer erasure cost for the reversible portion of a computation. It does not make hardware energy zero: finite-time control, switching, error correction, readout, communication, leakage, and heat-bath coupling still consume energy. Hardware comparisons must measure joules per token or task on stated devices and workloads.

References: [Landauer principle overview](https://plato.stanford.edu/entries/information-entropy/); [Fundamental Energy Requirement of Reversible Quantum Operations (2021)](https://doi.org/10.1103/PhysRevX.11.021014).

## 4. Cellular sheaves and Hodge Laplacians

For an oriented graph edge e=(u,v), the degree-0 discrepancy is

\[
(\delta_0 x)_e=R_{v\to e}x_v-R_{u\to e}x_u.
\]

For Euclidean cochain inner products,

\[
\Delta_k=\delta_{k-1}\delta_{k-1}^T+
\delta_k^T\delta_k.
\]

For non-Euclidean positive-definite Gram matrices H_k, the transpose is replaced by the metric adjoint. The implemented weighted operator is self-adjoint in the degree-k metric; it need not be symmetric in the ordinary coordinate inner product.

The implementation constructs only a finite graph's degree-0 coboundary. It does not yet construct arbitrary filtered simplicial complexes, higher-degree restriction maps, a persistent sheaf Laplacian, or a sparse large-scale GPU operator. Nonzero cohomology is not automatically a semantic contradiction detector: stalks, restriction maps, and obstruction semantics must be defined for each task.

## 5. Active inference and expected free energy

For a finite categorical latent state, the code evaluates

\[
F[q]=\sum_s q(s)\left(\log q(s)-\log p(o,s)\right)
=D_{KL}(q(s)\|p(s\mid o))-\log p(o).
\]

Its categorical expected-free-energy routine uses the explicitly declared convention

\[
G= D_{KL}(q(o)\|p_{pref}(o))
+\mathbb E_{q(s)}[H(p(o\mid s))].
\]

It reports mutual information I(S;O) separately as an epistemic diagnostic. Expected-free-energy decompositions vary by convention; the function does not implement a hierarchical generative model, policy posterior, nested Markov blankets, or a complete self-directed agent.

## 6. Wasserstein transport and thermodynamic claims

The Benamou-Brenier dynamic formulation characterizes W2 through a kinetic transport action subject to a continuity equation. The implemented discrete Sinkhorn solver instead computes an entropically regularized coupling. Its cost under that coupling is an approximation to W2 squared, not the exact unregularized Wasserstein distance. The entropy-regularized objective and marginal residual are reported separately; non-convergence is exposed.

Wasserstein and Fisher-Rao geometries are distinct and are not generally identical near equilibrium without a model-specific derivation. The steady-state thermodynamic uncertainty relation constrains current fluctuations under particular stochastic-process assumptions. The proposed mutual-information inequality I < log(1+Sigma) is not a generic corollary of the standard TUR as written.

References: [Wasserstein and Fisher-Rao geometries](https://www.sciencedirect.com/science/article/abs/pii/S0022247X24003573); [information geometry of Wasserstein statistics](https://link.springer.com/article/10.1007/s41884-024-00139-y).

## 7. Finite causal models and discrete Bayesian lenses versus toposes

The finite causal module enumerates a user-specified, topologically ordered discrete DAG. It implements exact joint distributions, marginals, evidence conditioning, and hard interventions do(X=x) by replacing the intervened node's conditional mechanism. Its cost is exponential in the number of nodes; an explicit state-count cap now rejects accidental oversized exact enumeration.

The finite Bayesian lens reference stores a categorical prior and a forward stochastic channel p(y|x). It derives the prior-dependent reverse channel p(x|y), marks zero-predictive-probability observations as undefined (rather than fabricating a posterior), and composes two channels only when the second prior equals the first output marginal. Tests check Bayes disintegration, impossible observations, and compositional compatibility.

This is still not a general dependent Bayesian lens in an arbitrary Markov category. It has no dependent object types, measurable-space disintegration, or almost-equality proof machinery. It is also not a topos causal model. A topos model does not implement Pearl's do-calculus merely by interpreting interventions as subobjects; intervention semantics and a soundness argument are still needed.

## 8. MERA and VSA

The implemented VSA functions provide bipolar MAP binding, majority bundling, permutation, and cosine retrieval. They do not establish a universal memory-capacity or deep symbolic-composition guarantee. Capacity depends on dimension, code family, bundle size, nesting depth, noise, and retrieval threshold.

MERA is not implemented. A credible MERA component needs a concrete tensor-network parameterization, contraction plan, boundary conditions, and a matched-quality compression experiment. A claim of 100x language-model parameter compression is not justified by the name of the architecture.

## 9. Event-driven jumps and e-prop

The jump sampler implements a finite-activity, discrete-mark Esscher-tilted compound-Poisson process with a Brownian terminal increment. It correctly changes both the total jump intensity and normalized mark distribution under the finite-support tilt. It does not simulate arbitrary or infinite-activity Lévy processes and does not implement an end-to-end stochastic neural state trajectory.

The LIF module implements one local eligibility-trace update using a triangular surrogate derivative and a three-factor learning signal. It is an e-prop-style single-neuron approximation, not exact BPTT, not a complete recurrent SNN, and not language-model training. General e-prop accuracy depends on the network and learning-signal construction.

Reference: [Bellec et al. (2020), A solution to the learning dilemma for recurrent networks of spiking neurons](https://www.nature.com/articles/s41467-020-17236-y).

## 10. Safety filters

For one affine half-space, the projection routine returns the exact Euclidean nearest feasible action. For an intersection A u >= b, the multi-constraint routine uses Dykstra's cyclic projection algorithm and raises if it does not converge. This only covers a convex polyhedron defined by affine inequalities.

For a control-affine nonlinear system, a control-barrier-function condition has the form

\[
L_f h(x)+L_g h(x)u+\alpha(h(x))\geq0.
\]

Forward invariance is conditional on the theorem's regularity, feasibility, model, and initial-state assumptions. The code does not implement a general nonlinear CLBF-QP controller, actuator constraints, robust uncertainty bounds, or an AI semantic safety guarantee.

Reference: [Ames et al., Control Barrier Function Based Quadratic Programs](https://doi.org/10.1109/TAC.2016.2638961).

## 11. Compute and energy table

The proposed estimates use assumptions such as 100x effective parameter compression and 2% event activity. Neither has been measured in an SM-AIF implementation. The table also compares FLOPs with loosely defined active operations, which are not commensurate without a workload-specific operation model. Event detection, routing, memory movement, synchronization, readout, and data conversion must be counted.

Do not report 5,000x–98,000x savings as achieved. A valid comparison must measure quality, joules/task, prefill and decode throughput, peak memory, event activity, and thermal steady-state behavior under matched conditions.

## Current implementation matrix

Implemented and unit-tested reference components:
- graph cellular-sheaf degree-0 coboundary and metric Hodge Laplacian;
- projected algebraic GENERIC operators and numerical invariant report;
- finite categorical variational/expected free-energy terms;
- entropic discrete Sinkhorn transport;
- exact small discrete causal DAG interventions;
- finite categorical Bayesian disintegration and prior-compatible lens composition;
- bipolar MAP VSA primitives;
- finite-support Esscher-tilted compound-Poisson sampling;
- one-neuron e-prop-style eligibility update;
- one and multiple affine half-space safety projections.

Not implemented or not yet validated:
- persistent sheaf Laplacians and higher-dimensional filtered sheaves;
- a Poisson tensor with a proved Jacobi identity and a structure-preserving time integrator;
- hierarchical Active Inference, full policy selection, and a coupled online agent;
- exact unregularized W2 solver and any derived TUR information bound;
- general dependent Bayesian lenses in arbitrary Markov categories and topos causal inference;
- MERA integration and measured compression;
- general/infinite-activity Lévy processes and a full recurrent e-prop-trained network;
- a complete nonlinear CLBF-QP safety controller;
- integration of these modules into Q-Mini's production forward/training path;
- proof of TC0 != NC1, assistant-quality superiority, or measured hardware energy savings.

These omissions are explicit. Unit-tested mathematical primitives are not a substitute for a coherent, end-to-end theory or device benchmark.


## 12. Follow-up adversarial input audit

A second pass over the safety projection API found that the single-half-space entry point accepted an empty action vector even though the polyhedron projection correctly rejected a zero-dimensional action space. The half-space entry point now rejects empty actions consistently. Regression tests also cover non-finite normals and invalid epsilon values.

This is a concrete API-contract defect, not a claim that the safety layer is complete. The affine projection remains a mathematical primitive; it is not a CLBF certificate and must not be used as a standalone safety guarantee for a physical or autonomous agent.
