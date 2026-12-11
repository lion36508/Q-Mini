# Q-Mini-LDL v5 / CWST-5: Mathematical Audit of the Seven Dialectical Theories

**Status:** Research specification only. None of the seven proposals is approved as a production algorithm by this document.

**Scope:** Mathematical correctness, hidden assumptions, computational cost, implementation dependencies, and falsifiable acceptance tests. This review does not change the existing Q-Mini model, quantization format, optimizer, or inference path.

## Executive decision

The seven proposals contain useful research directions, but the supplied specification is **not 100% error-free** and its Unified Closure Theorem does not follow from the listed arguments.

| Theory | Audit decision | Main issue |
|---|---|---|
| Q-SRT | Partially valid; rewrite required | The stochastic-rounding variance and second-order expectation expansion are valid under stated assumptions, but the result is not SAM; the epsilon-smoothed sharpening identity and zero-noise claim at the midpoint are false. |
| JLMCA | Core identity repairable | The commutator uses the wrong transpose vector. Dense-state cost is O(d_k^2), not O(d_k). The complexity-class claim is unsupported. |
| AFAA | Conditional numerical method | The residual least-squares minimizer is valid, but clipping breaks the claimed exact one-step result for part of the stated range; convex-hull membership is not a global convergence proof. |
| HSSN | Conditional mechanism | Zero outgoing weights preserve the current function at birth, but activation and nonzero output-gradient conditions are not automatic. Optimizer-state reset and training integration are required. |
| LEHF | Sensitivity diagnostic, not semantic detector | Alignment with a dominant Lyapunov direction requires restrictive dynamical assumptions. A perturbed trajectory does not identify a semantic hallucination axis by itself. |
| APTR | Algebraic gate is valid; interpretation overstated | The cosine gate makes the transported buffer's inner product with the current gradient non-negative, but this is not parallel transport and does not guarantee loss descent. CWST-5/Muon are absent from main. |
| EDSD | Volume-contraction proxy is repairable | The expression is a log-volume contraction, not automatically Landauer entropy production. The pinned transition's norm bound does not bound the accumulated pinned state. |

## 1. Q-SRT — Quantization Stochastic Resonance

### Valid part

For adjacent quantization levels q_lo < w < q_hi, let Delta = q_hi - q_lo and u = (w - q_lo)/Delta. With

- Q = q_hi with probability u;
- Q = q_lo with probability 1-u;
- zeta = Q-w;

the estimator is unbiased:

`E[zeta] = 0`.

Its variance is

`Var(zeta) = u(1-u) Delta^2 = (w-q_lo)(q_hi-w)`.

For independent coordinate-wise rounding noise and a sufficiently smooth scalar loss, a local Taylor expansion gives

`E[L(w+zeta)] = L(w) + 1/2 Tr(H(w) Cov[zeta]) + R_3`

where, for diagonal independent noise,

`1/2 Tr(H Cov[zeta]) = 1/2 sum_j H_jj(w) Var(zeta_j)`.

The remainder R_3 is not identically zero. Its bound depends on third derivatives and the support of the noise. If coordinates are correlated, off-diagonal covariance terms also contribute.

### Corrections

1. This is a second-order noise-induced curvature penalty, not Sharpness-Aware Minimization (SAM). SAM optimizes against a worst-case perturbation in a specified neighborhood; an expectation over unbiased quantization noise is a different objective.
2. The claimed exact identity at beta_sr = 1 fails for the supplied epsilon-smoothed logit:
   `sigmoid(log((u+eps)/(1-u+eps))) != u` in general when eps > 0.
3. The correct interior sharpening map is
   `p_beta(u) = sigmoid(beta * log(u/(1-u)))`, for 0 < u < 1,
   with endpoint values defined separately as p_beta(0)=0 and p_beta(1)=1. Then p_1(u)=u exactly.
4. As beta approaches infinity, p_beta approaches 0 for u<1/2 and 1 for u>1/2. At u=1/2 it remains 1/2 for every beta. Therefore the stochastic variance does **not** vanish at the midpoint: it is Delta^2/4 there. A finite beta_max=50 also does not produce deterministic rounding for interior u.
5. A second-order expectation formula does not establish “zero extra forward pass”, “zero accuracy loss”, or a guarantee of flatter minima. These require an implemented estimator and controlled training/quantization experiments.
6. Five representable symbols require at least log2(5) bits per symbol under an ideal entropy code, and 3 bits under simple fixed-length coding. A 2.76-bit average requires a specified distribution and entropy coder; it is not implied by the symbol count. Multiplier elimination also requires a concrete kernel/codebook and accumulation design.

### Acceptance tests before implementation

- Monte Carlo mean and variance match the analytic values over grid interiors, boundaries, and midpoint.
- A numerical Taylor test measures the remainder and checks its scaling with Delta.
- beta=1 is tested exactly, including u=0 and u=1.
- beta annealing is evaluated against deterministic quantization and the current baseline on held-out tasks; accuracy and latency are reported, not assumed.

## 2. JLMCA — Jordan-Lie Non-Commutative Memory Collision Algebra

Let S be a real d_k by d_k memory matrix, k and v be column vectors, and U = v k^T. Then

`[S,U] = SU-US = (Sv)k^T - v(S^T k)^T`.

Define

- a = Sv;
- b = S^T k.

The correct rank-at-most-two expression is therefore

`[S,U] = a k^T - v b^T`.

The vector in the supplied specification, d = S^T v, is not the vector required by the product k^T S. This is a substantive algebra error.

For any vectors a,b,c,d of compatible dimensions,

`||a b^T - c d^T||_F^2 = ||a||^2||b||^2 + ||c||^2||d||^2 - 2(a^T c)(b^T d)`.

Applying it to the corrected commutator gives

`chi_Lie^2 = ||a||^2||k||^2 + ||v||^2||b||^2 - 2(a^T v)(k^T b)`.

This is non-negative because it is a squared Frobenius norm.

### Complexity and interpretation corrections

- Evaluating the scalar formula from already available a and b costs O(d_k) dot-product work.
- Computing a=Sv and b=S^T k for a dense S costs O(d_k^2); storing dense S costs O(d_k^2). Calling the complete dense-state operation O(d_k) is therefore incorrect.
- O(d_k) complete cost is possible only with an explicitly specified structure, such as a fixed-rank factorization with rank independent of d_k, and the actual factorized products must be derived.
- The decomposition S_sym=(S+S^T)/2 and S_lie=(S-S^T)/2 is Frobenius-orthogonal for real S. This does not prove that their downstream learned readouts or semantic features cannot interfere.
- The claim that this construction breaks a Transformer TC^0 limit into NC^1 is unsupported. No computational model, uniformity condition, reduction, or lower/upper-bound proof is supplied. Remove this claim unless a formal complexity proof is provided.

### Acceptance tests before implementation

- Compare the corrected closed form with the explicit dense commutator Frobenius norm on random matrices and vectors.
- Verify the zero-commutator case and scale behavior.
- Benchmark dense and factorized implementations separately; include state storage and matrix-vector cost.
- Test symmetric/skew orthogonality numerically, while avoiding claims beyond Frobenius orthogonality.

## 3. AFAA — Anderson Fixed-Point Acceleration

For residual vectors r_prev and r_now, minimizing

`||(1-lambda) r_prev + lambda r_now||^2`

gives, when the denominator is nonzero,

`lambda_unconstrained = -<r_prev, r_now-r_prev> / ||r_now-r_prev||^2`.

Clipping this value to [0.10,0.90] is a safeguard, but it changes the least-squares minimizer whenever the unconstrained value lies outside the interval.

### Pure-oscillation proof boundary

For T(s)=-rho s, 0<rho<1, starting at s0=1:

- s1=-rho and s2=rho^2;
- r1=-(1+rho), r2=rho(1+rho);
- lambda_unconstrained=1/(1+rho).

The proposed extrapolation reaches zero exactly only when this value is not clipped. With the stated [0.10,0.90] interval and 0<rho<1, exactness therefore requires rho >= 1/9. For 0<rho<1/9, clipping to 0.90 destroys the exact cancellation. An added epsilon in the denominator also makes the equality approximate.

### Stability corrections

- A convex combination of s_(i-1) and s_i lies in their convex hull and has norm no larger than max(||s_(i-1)||,||s_i||). This is a local bound relative to those two points; it does not prove that the underlying recurrent iteration is globally bounded or convergent.
- Anderson acceleration can be unstable for nonlinear or non-normal maps, noisy residuals, and changing operators. A residual-decrease acceptance check and a fallback to the unaccelerated update are required.
- The sigmoid weight is never exactly zero or one for finite input, so the stated “full deep reasoning” and “exact jump” language should be replaced with bounded soft interpolation language.

### Acceptance tests before implementation

- Verify the scalar pure-oscillation case over rho values both below and above 1/9.
- Test near-zero residual differences and denominator safeguards.
- On nonlinear and non-normal toy maps, reject accelerated candidates when the measured residual grows.
- Confirm the fallback path is deterministic and does not change cached recurrent state twice.

## 4. HSSN — Homeostatic Silent-Synapse Neurogenesis

The zero-output-column idea has a valid invariance under a narrow condition. If a new hidden channel contributes only through one outgoing column and that column is initialized to exact zero, then its initial contribution to the network output is zero for every input. The function at the moment of insertion is unchanged, provided no other parameters, normalization statistics, or shared state are changed.

The gradient statement needs assumptions. For a new channel z_j(x),

`dL/dW_out[:,j] = (dL/dy) z_j(x)`.

This gradient is nonzero only when the novel sample actually activates the channel and the upstream loss gradient is nonzero. If W_out[:,j]=0, the first-step gradient into W_in[j,:] is normally zero through that path. The outgoing column learns first; the incoming row can receive a nonzero gradient after the outgoing column moves away from zero.

The proposed Gram-Schmidt initialization also requires:
- x_novel and each detector vector to have compatible dimensions;
- nonzero residual after projection (x_novel must not lie in the selected active span);
- an activation/threshold rule that makes z_j(x_novel)>0;
- explicit handling of optimizer moments for the rewritten incoming and outgoing weights.

### Repository boundary

PR #52 contains an isolated DormantNeuronReviver that random-reinitializes dormant input rows and zeros their matching output columns. It does not implement the proposed novelty-conditioned Gram-Schmidt initialization, and the PR description explicitly leaves training call-site adoption to a later integration change. It must not be described as full HSSN.

### Acceptance tests before implementation

- Assert exact output equality immediately before/after adding a zero-output channel.
- Test zero residual after orthogonal projection and ensure it fails safely.
- Verify first-step outgoing-weight gradients and subsequent incoming-weight gradients.
- Verify optimizer-state reset for every modified parameter and test resumption from a checkpoint.

## 5. LEHF — Lyapunov Eigenvector Hypothesis Forking

The finite-time estimate

`Lambda_i = (1/i) log(||delta_i||/||delta_0||)`

is a local trajectory-sensitivity statistic when delta_i is generated by a sufficiently small perturbation. It is not, by itself, a calibrated probability of hallucination.

The convergence argument for the perturbation direction requires conditions such as a fixed linearized map with a unique dominant eigenvalue, a nonzero component of the initial perturbation along its dominant eigendirection, and enough iterations before nonlinear saturation. In non-normal systems, transient growth and singular-vector alignment can dominate finite-time behavior. For time-varying systems, Oseledets conclusions require additional regularity and ergodicity assumptions; they do not identify a semantic “axis of confusion” automatically.

Further corrections:
- The perturbed trajectory costs additional recurrent computation. Producing one d-dimensional direction is O(d) once the trajectory exists, but computing the trajectory is not O(d) total.
- Two latent candidates are proposals, not validated hypotheses. Their scores require defined, calibrated verification objectives.
- A convex mixture of two latent states is not guaranteed to represent either hypothesis coherently.
- The current LDL branch already exposes FTLE-style sensitivity diagnostics. Its existing documentation correctly treats FTLE as local trajectory sensitivity, not as a semantic hallucination detector. LEHF must be evaluated as an additional decision procedure, not assumed to solve hallucination.

### Acceptance tests before implementation

- Compare finite-difference directions with Jacobian-vector products on controlled recurrent maps.
- Include repeated eigenvalues, non-normal maps, time-varying maps, saturation, and zero-growth cases.
- Calibrate detection thresholds on held-out correct/incorrect outputs.
- Measure the complete extra inference cost and fork-verification accuracy.

## 6. APTR — Adiabatic Momentum Rev-Matching

For nonzero B and G, define rho=<B,G>/(||B||_F ||G||_F). The scalar gate

`c(rho)=max(0,rho)^2`

satisfies c(rho)>=0 and

`<c(rho)B,G>_F = max(0,rho)^2 rho ||B||_F ||G||_F >= 0`.

This is a valid non-negative alignment identity. It is not strictly positive: it is zero when rho<=0 or when either tensor has zero norm.

### Interpretation corrections

- Multiplying B by a scalar is cosine-gated momentum attenuation in the current parameter coordinates. It is not geometric parallel transport on a parameter manifold; no manifold, metric, connection, or transport map has been defined.
- The non-negative inner product says the retained buffer is not anti-aligned with the current gradient in this Euclidean metric. It does not guarantee that the full optimizer step reduces loss. Finite learning rate, curvature, weight decay, adaptive preconditioning, and non-stationary gradients still matter.
- c(rho) is C1, but that smoothness alone does not prove a C1 transition of the optimizer trajectory across a curriculum stage change.
- The learning-rate governor is positive and non-increasing relative to eta when kappa_ad>=0 and Delta_w_eff>=0. It does not prove adiabatic tracking or eliminate loss spikes.

### Repository boundary

The main training path currently constructs torch.optim.AdamW. No CWST-5 schedule or Muon optimizer implementation was found on main. PR #52's LossGatedCurriculum is an isolated loss-gated helper; it is not the stated four-stage CWST-5 schedule and is not automatically connected to the main trainer. APTR cannot be installed as a drop-in Muon change until the optimizer state contract and the curriculum transition interface actually exist.

### Acceptance tests before implementation

- Verify the inner-product identity for aligned, orthogonal, anti-aligned, zero, and non-finite inputs.
- Compare loss change under the actual optimizer update, not just buffer-gradient alignment.
- Test abrupt and smooth stage transitions with a defined effective-weight map.
- Compare against AdamW and an explicitly implemented Muon baseline using identical seeds and data.

## 7. EDSD — Eviction-Driven Schema Distillation

Assume the memory transition's linear part is exactly

`A = alpha (I - beta k k^T)`

with ||k||=1, 0<alpha<=1, and 0<=beta<=2. The eigenvalue along k is alpha(1-beta), while each orthogonal direction has eigenvalue alpha. Therefore

`|det A| = alpha^d_k |1-beta|`.

For beta != 1, the negative log absolute determinant is

`-log|det A| = -d_k log(alpha) - log|1-beta|`.

The supplied epsilon replacement is a numerical regularization near a singular transition, not an exact identity at beta=1.

### Interpretation corrections

- This quantity is a log-volume contraction of the assumed linear map. Calling it Landauer entropy production is not justified without a physical state-space/thermodynamic mapping, a defined entropy, and assumptions about irreversible information erasure and work.
- Along the key direction, the retained magnitude factor is alpha|1-beta|. Thus 1-alpha|1-beta| is a directional amplitude-contraction fraction under this exact update model. It is not generally the exact fraction of all old semantic information erased from a matrix state.
- If the update also contains an additive write term, the old read and the new write must be separated explicitly before calling the residual an “evicted signal”.
- The pinned-band transition I-g k k^T has eigenvalues 1-g and 1 (multiplicity d_k-1). For d_k>1 and 0<g<1, its operator norm is 1. For d_k=1 the norm is 1-g, not 1.
- An operator norm of one prevents one-step expansion by that linear factor, but the additive write term can still make the pinned state grow without bound over repeated writes. A bounded-state or normalization invariant and a write-energy budget are required.
- A low gate for filler tokens is not derived by the supplied sigmoid alone. It requires a trained/calibrated salience signal and evaluation of false eviction and false retention.

### Acceptance tests before implementation

- Compare the determinant formula with numerical singular values for beta below, at, and above one.
- Distinguish volume contraction, directional amplitude loss, and actual information loss in the API and documentation.
- Stress repeated pinned writes and prove a bound on total state norm, not only on the transition operator.
- Evaluate retrieval of evicted facts against a no-distillation baseline at a fixed memory budget.

## Unified closure theorem: rejected as stated

The seven listed invariants do not establish global stability when combined.

- Q-SRT does not have zero stochastic variance at u=1/2 under the proposed sharpening limit.
- JLMCA's supplied commutator vector is incorrect, and its dense-state complexity claim is false.
- AFAA's exact cancellation claim fails when clipping is active and does not prove global recurrent convergence.
- HSSN's zero-shock result is conditional; its learning-gradient claims need activation and optimizer-state assumptions.
- LEHF's Lyapunov-direction claim is asymptotic and assumption-dependent, not a finite-step semantic guarantee.
- APTR proves a non-negative inner product for one gated buffer, not descent of the full optimizer.
- EDSD bounds one linear transition factor, not the repeated additive pinned-state process.

A valid global theorem would need a common state definition, compatible update order, explicit cross-coupling terms, uniform bounds on each update, and a compositional Lyapunov/contraction argument. Local invariants do not automatically compose.

## Implementation decision and guardrails

1. Keep all seven proposals research-only until their corrected equations and tests are accepted.
2. Do not add self-attention, Transformer blocks, pretrained weights, or external pretrained model components as a shortcut. The Q-Mini architecture remains attention-free and from-scratch.
3. Do not wire APTR into the current AdamW trainer or label the existing loss-gated helper CWST-5.
4. Treat PR #51's LDL package and PR #52's stability package as isolated, unmerged additions. Their passing CI validates their current tests, not these seven proposals.
5. Promote one theory at a time behind an opt-in feature flag, with baseline parity tests, state/checkpoint compatibility tests, numerical edge cases, ablations, and benchmark evidence.
6. No accuracy, speedup, memory, or “zero forgetting” claim is accepted without an executable benchmark or invariant test covering the actual integrated path.

## Verified repository facts at audit time

- Main's training code creates an AdamW optimizer.
- Main includes the Q-Mini attention-free causal-convolution / diagonal-state-space model; its stream state uses fixed-size convolution and state-space caches.
- Main does not contain the proposed CWST-5 schedule or a Muon optimizer implementation.
- PR #51 adds an opt-in Q-Mini-LDL core on a separate branch; it is open and unmerged.
- PR #52 adds isolated stability helpers on a separate branch; it is open and unmerged.
- The latest available CI runs checked during this audit completed successfully for PR #51 (run 494) and PR #52 (run 499). Those runs are not validation of the seven theories in this document.
