# DLS-6 Forensic Audit: Repository State, Mathematical Defects, and Integration Gates

**Review status:** Static forensic review of the DLS-6 specification and the pasted `qmini_v5_dialectic_learning.py` implementation. This is not a runtime certification. The pasted source is not present in the inspected `main` tree, and no local execution of that source is claimed.

**Decision:** Do not merge or integrate the pasted program as production code. Several central claims are contradicted by the implementation, including the sleep-protection gradient sign, exact zero future leakage for every re-query shape, internal-EOS convolution reset, actual compute-budget enforcement, exact 5-symbol/Q2 behavior, and Gibbs-stationary Langevin dynamics.

## 1. Repository forensic status (verified)

The inspected `main` tree does not contain any of these files:

- `qmini_ldl_v5_complete.py`
- `qmini_cwst_trainer.py`
- `qmini_v5_dialectic_learning.py`

The DLS-6 source pasted in the discussion must therefore be treated as a proposed prototype, not as a checked-in or CI-tested repository implementation.

### Four previously reported loopholes

| Reported loophole | Actual repository status | Forensic conclusion |
|---|---|---|
| Multi-hop re-query of a final state leaks future writes | PR #51's `qmini/core/qmini_ldl.py` intentionally calls the silent loop with `memory=None, memory_states=None`. Its comment explains that only-final-state re-query would leak later writes into earlier positions. | The unsafe re-query path is disabled in PR #51. This is a safety boundary, not a completed prefix-snapshot implementation. |
| A multi-token convolution call drops its old buffer | Main's `CausalGatedDepthwiseConv` uses causal left padding in full-sequence `forward()`, `forward_prefill()` creates a prompt cache, and `forward_step()` accepts exactly one token. | The specific arbitrary-T chunk-buffer path from the pasted prototype is not the main model's current streaming API. Main already tests full-sequence/streaming parity. This does not validate the separate `SafeCausalConv1d` pasted below. |
| Fixed KL weight causes loop collapse | PR #51's `SilentThinkingEngine` still uses a fixed geometric `halt_prior` and adds its KL term to the objective. Training disables inference-time early freezing; the POCCG controller is not connected to this path. | The DLS-6 POCCG mechanism is not in main and does not yet replace the current halting regularizer. Its own pasted implementation also does not enforce the compute budget. |
| Sleep replay trains repeatedly on its own unverified outputs | PR #52 contains isolated stability helpers, including `DormantNeuronReviver` and `LossGatedCurriculum`; the complete `HelmholtzContrastiveSleepEngine` in the pasted source is not in main. | There is no verified end-to-end sleep replay/anchor rollback integration in main. PR #52's helpers must not be described as a complete sleep system. |

### Scope boundary

- Main remains the existing attention-free causal-convolution / diagonal-state-space Q-Mini model.
- PR #51 is an opt-in LDL package on a separate open branch. Its silent loop is intentionally not re-querying final-only memory state.
- PR #52 is an isolated stability package on a separate open branch. Its helpers are not automatically connected to `qmini/train.py`.
- Main's trainer constructs `torch.optim.AdamW`.
- The repository's deployment quantization is Q2-v2 with a four-value quaternary codebook. A five-symbol optimizer is not interchangeable with that format and cannot be described as “2-bit only” without a different, explicitly specified encoding.

No Transformer or self-attention component is needed or proposed by this audit.

## 2. Critical defects in the pasted DLS-6 implementation

### DLS6-P0-01 — VAH-CS projects the wrong gradient sign

The code forms

`g_unlearn = -alpha_neg * g_neg`

and applies it as a gradient-like quantity through

`W_new = W_old - eta * (g_pos + g_unlearn) / (F + lambda_F)`.

For a small update, the anchor-loss change is approximately

`Delta L_anchor ~= -eta * <g_anchor, g_pos + g_unlearn>`

in the unpreconditioned case. Therefore, to avoid increasing anchor loss through the unlearning component alone, its effective update direction must satisfy

`<g_anchor, g_unlearn> >= 0`.

But the pasted code projects away the component only when the dot product is **positive**:

`if dot_unlearn_anc > 0: g_unlearn -= proj_coeff * g_anchor`.

It leaves a negative dot product untouched. That is the opposite of the required first-order sign condition. The prose proof also states the wrong inequality for a gradient-descent update. This is a real sign error, not a matter of hyperparameter tuning.

The implementation additionally checks the unpreconditioned Euclidean dot product, then applies coordinate-wise Fisher preconditioning. The actual first-order condition is governed by the preconditioned update, e.g. `<g_anchor, D^{-1} g_total>`, where `D = F + lambda_F I`. A safe projection must be designed for the actual update metric and must account for the positive replay gradient as well; projecting only the negative component cannot guarantee that the total update protects the anchor.

**Required tests:** a one-parameter analytic counterexample; aligned/orthogonal/anti-aligned gradient cases; diagonal nonuniform Fisher values; positive-gradient/anchor conflict; finite-difference validation of actual anchor-loss change.

### DLS6-P0-02 — Re-query leaks future state for a one-token query over a multi-token context

The pasted `requery_frozen()` selects its fast path using:

`if T == 1 or ctx is None: read state["S"]`.

When the stored state was created from a multi-token input, `state["S"]` is the state after the **entire** input sequence. If a caller later submits a one-token prefix query against that state, the method reads the final state rather than the corresponding causal prefix. Future writes can therefore affect the prefix result.

The full-sequence leakage test does not cover this case: it calls the model with the same full sequence length on both runs. It never calls `requery_frozen(prefix_of_length_1, state_from_a_longer_sequence)`.

The fallback to `state["S"]` is only valid when the memory state is explicitly known to represent a completed one-step streaming prefix and has no multi-token causal context attached. Query time and cache time must be part of the API contract. When a full-sequence `causal_ctx` exists, the implementation must use the prefix representation or reject an unsupported query length; it must not silently switch to the final state.

The code also lacks explicit checks that the query sequence length, cached `k/U/alpha` length, batch size, device, and memory-state shapes correspond.

**Required tests:** one-token re-query against a longer cached context; every prefix length; changed future suffix; chunk-to-chunk continuation; invalid cache/query lengths; batch/device mismatch. The prefix-logit comparison must be repeated for both full-sequence and streaming entry points.

### DLS6-P0-03 — SafeCausalConv1d does not reset at EOS positions inside a chunk

The pasted convolution resets its history only with `eos_mask[:, 0]`. It then concatenates the entire current chunk and runs one convolution over all positions. If an EOS/document boundary occurs at an interior position, the old document's convolution history remains in the concatenated sequence and can influence later tokens in the new document.

This violates the claimed document-boundary isolation for multi-token chunks.

There is also an edge case for `kernel_size == 1`: `pad_len == 0`, so `cat[:, :, -self.pad_len:]` becomes `cat[:, :, 0:]`, returning the entire sequence as a cache rather than an empty cache. Input sequence length zero, buffer shape, buffer dtype/device, and EOS-mask shape are not validated either.

Finally, `new_buf.detach()` means chunk-to-chunk gradients are cut. This may be an intentional truncated-BPTT policy, but it is not gradient-equivalent to full-sequence convolution training and must be explicit. Forward-value parity alone is not full training parity.

The current test checks a sequence split into chunks of length two, but does not test an EOS inside a chunk, kernel size one, invalid buffers, or gradient equivalence.

**Required tests:** T=1, T=2, and T=16 chunk sizes; arbitrary final short chunk; EOS at first/interior/final positions; multiple document boundaries; kernel size one; cache contract validation; forward and gradient comparisons.

### DLS6-P0-04 — VAH-CS anchor “guarantee” is not monotonic or distribution-wide

The rollback check accepts a candidate whenever

`L_anchor_after <= L_anchor_before + tol_anc`.

For positive `tol_anc`, a sequence of accepted updates may increase anchor loss by up to the tolerance on every sleep cycle. The condition does not imply a cumulative bound independent of the number of cycles, and it is not a zero-forgetting guarantee.

The anchor set is finite. Protecting its measured loss does not prove that all language, logic, or future data distributions are preserved.

There is a further fail-open case: if `anc_after` is NaN, the comparison `anc_after > anc_before + tol_anc` evaluates false, so the implementation may mark a non-finite candidate as accepted. All anchor losses and candidate parameters must be explicitly checked for finiteness; non-finite values must force rejection and rollback.

The function also calls `model.train()` unconditionally and does not restore the caller's original training/evaluation mode in a `finally` block. Calling sleep from evaluation can therefore leave the model in training mode. A real integration must also synchronize or restore external optimizer state if any parameter updates are rolled back.

### DLS6-P1-05 — The POCCG penalty is not an inequality-constrained augmented Lagrangian as written

The stated budget is naturally the inequality constraint

`g(theta) = E[r] - R_target <= 0`.

For an inequality constraint, KKT requires primal feasibility `g(theta*) <= 0`, dual feasibility `lambda* >= 0`, complementarity `lambda* g(theta*) = 0`, and stationarity. Complementarity alone does not establish that the budget is met.

The pasted quadratic penalty `0.5 * rho * err^2` penalizes both overspending and underspending. That is not the standard one-sided penalty behavior for a maximum compute budget. The statement that this term adds “exact critical damping” is unsupported: an augmented penalty changes the objective curvature but does not, by itself, establish critical damping or convergence of the coupled primal-dual dynamics.

The multiplicative alternative calls `math.exp(eta_lam * err)` before clipping. Large or non-finite errors can overflow or fail before the clamp is applied.

The returned `difficulty_boost` is not connected to a replay sampler or a persistent hard-example buffer in this program. A positive dual change is evidence of budget pressure, not an exact or zero-cost measure of semantic difficulty. Batch composition, noisy loop estimates, controller lag, or a poorly calibrated budget can produce the same signal.

**Required tests:** inequality feasibility and complementarity; under-budget behavior; dual stability under noisy estimates; exponential overflow/non-finite guards; actual replay-priority integration and ablation. Verify realized compute, not only expected-loop predictions.

### DLS6-P1-06 — POCCG does not actually save loop compute in the pasted model

The model runs:

`for i in range(1, loops + 1)`

for every token, then computes `p_exit` and `expected_loops` to mix loop states. It does not stop per-token execution when the token has exited. The controller loss can train an expected-depth statistic, but the implementation still executes the full configured loop count.

Consequently, an expected budget such as 2.5 does not mean the runtime executes an average of 2.5 loops. A real compute governor needs active-token masks or batched early exit, measurement of executed loop FLOPs/latency, and a causal training/inference contract.

### DLS6-P1-07 — MR-VIB is an entropy/effective-rank penalty, not the full Information Bottleneck

The dual-Gram identity is valid under the unit-row normalization assumption:

`Tr((Z Z^T / N)^2) = Tr((Z^T Z / N)^2)`.

With unit-norm rows, the normalized Gram spectrum is nonnegative and sums to one, giving the stated effective-rank/Renyi-2 entropy bounds. This is a useful batch representation statistic.

However, the implementation does not estimate `I(X;Z)` or `I(Z;Y)`, nor does it define a variational information-bottleneck bound. It penalizes an empirical representation entropy band. Calling it the full Information Bottleneck overstates what the objective computes.

The residual is `r_exact = xn - dec(z_raw)`, where `xn` is normalized hidden representation. It reconstructs `xn` as `x_abstract + r_exact`; it is not the original token stream, raw input, or a verbatim record. Projecting it through `exact_val_proj` into a recurrent memory value is not equivalent to retaining an exact episodic cache.

The computation scales as O(N d_ib^2) arithmetic and O(d_ib^2) covariance storage. This avoids an N-by-N Gram matrix when d_ib is sufficiently smaller than N; it is not unconditionally cheaper for every N,d_ib. Dimension and entropy-band parameters also need validation.

### DLS6-P1-08 — RNG-MD5 does not implement 5-symbol weight quantization

The pasted model uses ordinary `nn.Embedding` and `nn.Linear` parameters. The optimizer uses continuous FP32 tensors, Fisher preconditioning, momentum, and Newton-Schulz matrix updates. It contains no 5-symbol stochastic projection, no quantized-weight forward path, and no error-feedback residual commit at the stated threshold.

The `shadow_residual` in the sleep engine is also zeroed immediately after each update; no threshold-triggered 5-symbol commit is performed.

Further, the EMA of squared gradients is an empirical diagonal curvature/Fisher proxy, not automatically the exact Fisher information matrix. Newton-Schulz orthogonalization changes the preconditioned gradient direction, so the result is not automatically mirror descent under the stated Bregman potential. The trust-region clip is applied to selected 2D parameters only, not uniformly to all parameter tensors.

The existing repository's Q2-v2 path is quaternary. A five-symbol codebook is a distinct representation and must not be silently conflated with a two-bit four-code codebook.

**Required tests:** quantizer round-trip and codebook tests; bound actual storage bits; trainable-master/deployment-weight parity; residual conservation; step direction under the proposed metric; per-parameter trust-region coverage; checkpoint/resume with optimizer state.

### DLS6-P1-09 — AFPLE noise scaling and Gibbs claim are mathematically inconsistent

The optimizer uses drift proportional to

`M grad(U), where M = (F + lambda_F)^(-1/2)`

but injects noise with standard deviation proportional to `M`. For a constant preconditioner M, overdamped preconditioned Langevin dynamics targeting a Gibbs density require diffusion covariance proportional to `2 T M`, i.e. a noise factor proportional to `sqrt(M)`, not M. The pasted noise variance is proportional to `M^2` and therefore does not match the stated drift/preconditioner.

When M depends on parameters, an appropriate divergence correction is generally needed to preserve the intended invariant distribution. The code additionally uses momentum, Newton-Schulz transformed updates, a time-varying disagreement gate, and discrete optimizer steps. It therefore does not have the claimed stationary Gibbs distribution `p(W) proportional to exp(-U(W)/T_eff)` by the argument provided.

The “zero noise when confident” claim is also false for the specified sigmoid. At `D_stuck = 0`,

`sigmoid(6 * (0 - 0.25)) = sigmoid(-1.5) ~= 0.1824`,

so `T_eff` is nonzero. High Fisher makes noise smaller, not exactly zero. Fisher magnitude is not proof that a parameter encodes a protected skill. Inter-loop disagreement is not a validated stuckness measure: high disagreement may indicate useful progress or instability, while low disagreement may indicate either convergence or collapse.

**Required tests:** derive and numerically verify the discrete SDE/preconditioner; compare empirical stationary distributions on quadratic potentials; test temperature endpoints; measure damage to high-importance and low-importance parameter groups; evaluate disagreement against independently labelled progress/stuck outcomes.

### DLS6-P1-10 — CH-RGF reconstruction does not make the learned branch invertible

The algebraic identity

`coarse + detail = x_t`

is correct for the defined half-sum and half-difference. It establishes reconstruction of the raw pair decomposition before learned projections.

It does not establish that `x_rg` is invertible: the code applies separate learned matrices, separate normalizations, and a sigmoid gate. The gate is strictly between zero and one for finite logits, so it does not force an exact detail-only route. Nor does the model wire `detail_energy` to an extra silent-loop check or exact-copy path. The output only returns detail energy as a diagnostic.

The causal derivative statement holds only when `prev_x` is genuinely a past state and document-boundary semantics are correct. The code treats `eos_mask[:,t]` as a reset at the current position by replacing its predecessor with itself. Whether this is correct depends on whether the mask marks a new-document start or an EOS token; that contract is not documented consistently with the convolution and memory reset paths.

### DLS6-P1-11 — “9/9 forensic proof tests” do not cover the critical claims

The included tests do not test several failure conditions that directly contradict the stated guarantees:

- Re-query a one-token prefix from a state created with a longer sequence.
- Reset convolution state for an EOS located inside a multi-token chunk.
- Test T=1 and T=16 chunk sizes, kernel size one, invalid buffer shapes, and gradient equivalence.
- Show that the POCCG controller reduces **executed** loop compute.
- Verify that the sleep gradient projection has the correct sign under the actual Fisher-preconditioned update.
- Reject NaN anchor losses and restore the original model training mode.
- Verify that repeated sleep commits cannot accumulate anchor-loss drift.
- Prove an actual 5-symbol quantization commit and exact deployment codebook.
- Verify the claimed Gibbs stationary distribution on a known potential.

The training test's loss reduction on a small random synthetic task is not proof of general learning stability, zero forgetting, reasoning ability, or large-scale training safety. The “poisoned sleep” rollback assertion is not a deterministic proof unless the test constructs a guaranteed anchor-worsening update and verifies every relevant state, including mode and optimizer state.

## 3. DLS-6 theory-level corrections

| Theory | Valid mathematical kernel | Claim that must be withdrawn or narrowed |
|---|---|---|
| POCCG | Projected dual ascent can be used for an inequality compute budget when feasibility and stationarity are handled. | Quadratic penalty is not “exact critical damping”; dual surge is not an exact hard-example label; the pasted loop still runs all iterations. |
| MR-VIB | The dual-Gram Renyi-2 trace identity and effective-rank bounds are valid for normalized rows. | This is not a complete mutual-information bottleneck and its residual is not raw verbatim memory. |
| RNG-MD5 | A positive damping term bounds diagonal inverse preconditioning. | Newton-Schulz transformed updates are not automatically mirror descent; 5-symbol quantization is absent from the program. |
| AFPLE | Stuckness-conditioned noise is a possible heuristic exploration mechanism. | The stated noise scale is not consistent with the stated mobility; the Gibbs stationary-measure proof does not apply. |
| CH-RGF | Causal backward lifting is causal with valid previous state; coarse+detail reconstructs the current hidden vector. | The learned gated output is not guaranteed invertible or exact-detail routed; exact loop-trigger wiring is absent. |
| VAH-CS | A hard measured anchor check can reject a candidate update that harms the measured anchor set beyond a chosen tolerance. | The gradient projection sign is reversed; finite-set, positive-tolerance rollback is not an infinite-horizon zero-forgetting theorem. |

## 4. Additional integration and engineering gaps

1. The pasted `QMiniDialecticalLM` is a small standalone model with standard PyTorch embedding/linear layers. It is not a patch against the repository's production `QMiniMoE`, Q2-v2 packed runtime, data pipeline, checkpoint system, or trainer.
2. The sample uses `nn.Linear` and `nn.Embedding` directly; it does not route its parameters through the repository's Q2-v2 modules.
3. The user-facing statement “all six theories are implemented” is not supported by the actual wiring. Several parts are diagnostic-only or disconnected: hard-example priority is not attached to a sampler, detail energy does not trigger extra loops, sleep replay is not integrated with a persistent verified replay store, and predicted expected loops do not reduce executed loops.
4. The model forward path does not validate all input, target, EOS, and recurrent-state contracts before tensor operations.
5. The fixed-length sequence tests do not establish long-run training behavior, checkpoint interruption recovery, mixed precision behavior, GPU determinism, or edge-device performance.

## 5. Required repair order

Do not merge the full pasted program. Repair and prove one safety contract at a time.

### Gate A — causal state and cache correctness
- Make cache time explicit in the API.
- For full-sequence training, expose causal prefix snapshots or prefix-read operators.
- Restrict final-state O(1) reads to a valid one-step streaming contract.
- Define EOS/document-boundary semantics once and use the same convention in convolution, delta memory, and Haar lifting.
- Test all prefix lengths, chunk sizes, EOS positions, and full/stream parity.

### Gate B — sleep safety
- Correct the sign and metric of the gradient projection.
- Project/verify the total effective update, not only the negative component.
- Reject NaN/Inf before candidate evaluation and rollback on every invalid result.
- Restore model mode in `finally`.
- Synchronize external optimizer state and all mutable buffers on rollback.
- Use a cumulative anchor-drift policy rather than a positive tolerance that can accumulate without bound.
- Treat anchor data as a bounded regression guard, not proof of distribution-wide zero forgetting.

### Gate C — actual compute budget
- Specify a maximum-compute inequality and its feasibility contract.
- Use a correct projected primal-dual or inequality augmented-Lagrangian formulation.
- Connect the controller to token-local early exit and measure actual executed loop count/FLOPs/latency.
- Add controller stability tests under noisy estimates and batch shifts.
- Integrate replay priority only after calibrating it against independently measured task difficulty.

### Gate D — optimizer and quantization contract
- Decide whether the deployment format remains Q2-v2 (four codes) or a genuinely different five-symbol representation.
- Implement and test the weight projection/error-feedback path before using “5-symbol” or “2-bit” labels.
- Derive the optimizer update under one explicit metric; do not claim mirror-descent guarantees after an unanalysed Newton-Schulz transform.
- Derive the Langevin diffusion from the chosen preconditioner and test the stationary distribution on analytic potentials before claiming Gibbs behavior.

### Gate E — controlled integration
- Integrate into an isolated branch behind explicit opt-in flags.
- Maintain baseline parity and checkpoint compatibility.
- Run the complete repository CI, causal tests, numerical edge cases, ablations, and actual resource benchmarks.
- Do not merge any PR or modify main until its evidence supports its claims.

## 6. Audit conclusion

DLS-6 has research-worthy ideas, and several component identities are useful. However, the pasted implementation is **not 100% bug-free** and should not be treated as a safe runnable replacement for Q-Mini. The highest-priority defects are the reversed VAH-CS gradient projection, the one-token re-query path that can read a longer context's final state, and missing interior-EOS resets in the chunked causal convolution.

This document is a static audit record. It does not claim the pasted file has been executed, does not claim large-scale training was performed, and does not add the prototype to the active model. The existing attention-free, from-scratch repository architecture remains unchanged.


## 7. Textbook-root and nomenclature checks

Some names invoke stronger mathematical frameworks than the equations actually implement:

- **Pontryagin Maximum Principle:** the POCCG code contains a scalar budget penalty and projected dual update. It does not implement a costate trajectory, Hamiltonian maximization/minimization condition, transversality/boundary conditions, or a proof of optimal control. “Primal-dual compute-budget controller” is a more accurate current label.
- **Matrix-based Renyi entropy:** the dual-Gram trace identity is a valid Renyi-2/effective-rank calculation under its normalization. It does not automatically become a Tishby mutual-information bottleneck without a specified stochastic encoder/channel and an objective or bound for the relevant mutual informations.
- **Riemannian natural gradient:** a diagonal positive preconditioner defines a local metric approximation only after the metric convention is fixed. Applying a nonlinear Newton-Schulz matrix transform afterward changes the update direction; it is not a proof of natural-gradient or Bregman descent.
- **Langevin/Fokker-Planck:** the code's adaptive discrete optimizer is a heuristic noisy optimizer, not a demonstrated solution of the stated SDE or its stationary Fokker-Planck equation.
- **Haar wavelet / renormalization group:** the half-sum/half-difference pair has an exact reconstruction identity, but without the orthonormal Haar scaling and a defined multi-scale coarse-graining/flow construction it should be called causal average-detail lifting, not a full Haar renormalization-group flow.
- **Helmholtz wake-sleep:** the pasted sleep routine uses replay gradients, contrastive gradient manipulation, and a post-update anchor check. It does not by itself define a recognition/generative model pair or a textbook wake/sleep variational objective. The name should not be used as evidence that those derivations are implemented.

These terminology distinctions are not merely cosmetic. They determine which theorems, invariants, and convergence results can legitimately be applied.

## 8. Verification matrix required for any future implementation PR

| Area | Minimum acceptance evidence |
|---|---|
| Prefix memory | Full-sequence vs every-prefix equality; one-token read from long-context state; cache-position metadata tests |
| Convolution | Full vs chunked forward and gradient parity; EOS at every chunk offset; kernel-size and cache validation |
| Halting/controller | Per-token executed-step instrumentation; realized compute budget distribution; controller stability under noise |
| MR-VIB | Dual-Gram identity tests; entropy bounds; explicit statement that this is an effective-rank penalty unless a variational MI bound is added |
| Optimizer/Q2 | Exact codebook/bit-budget tests; shadow residual conservation; checkpoint-resume parity; metric-aware update tests |
| Langevin | Analytic quadratic-potential stationary-distribution tests; correct diffusion/mobility relation; temperature endpoint tests |
| Sleep | Correct projection sign under actual preconditioner; finite-value fail-closed behavior; mode restoration; optimizer rollback; cumulative anchor policy |
| End-to-end | Existing repository suite, small overfit/learning proof, longer run with interruption/resume, ablations, and measured latency/RAM on target devices |

