# Q-Mini-LDL-40M v5 Blueprint — Engineering Validation and Go/No-Go Audit

**Decision:** The 40M direction is viable as a research target, but the supplied blueprint is not yet an implementation-ready frozen specification. Treat it as a proposal requiring the corrections and acceptance gates below. Do not replace the existing main model or merge prototype branches wholesale.

**Repository baseline inspected:** main at 8afc24e81c0720ddcc0110498510f2b0f935689d (2026-11-29).

## 1. Executive assessment

The blueprint has the right overall sequence: establish a reproducible model/data/training path, compare against a fair baseline, and only then invest in a full native inference runtime.

However, several claims repeat results already rejected or qualified by previous mathematical and DLS-6 forensic audits. Correct them before labelling them verified.

| Area | Decision | Reason |
|---|---|---|
| 40.52M parameter target | Conditional go | Table arithmetic is correct, but most submodule counts and the 32.66M active count cannot be reconstructed from the described layer shapes. |
| 16K BPE | Go; reuse current implementation | Main already has byte-level BPE, configurable vocabulary size and special-token handling. |
| Streaming data | Conditional go | Generic streaming ingestion and train/validation preparation exist. The specified four-way task mix and exact state-reset/EOS semantics are not integrated. |
| Mixed-precision trainer | Conditional go | A resumable trainer exists, but open Colab and resume correctness blockers must be resolved first. |
| Transformer++ baseline | Go after model specification | Define SwiGLU width, biases, norms, tying and an exact instantiated parameter audit. |
| Five-symbol .qma v2 | Separate format project | Current production is Q2-v2 (four symbols, two bits). Base-5 and Q2 archives/ABIs must not be conflated. |
| ARM NEON / AVX2 runtime | Defer | Current native code is a Q2 projection kernel, not a Base-5 standalone inference engine; it has NEON and scalar paths but no AVX2 implementation. |
| Scientific claims | Narrow | Several exact, zero-forgetting, symplectic, SAM, Gibbs and zero-multiplier statements are not established by the equations or code shown. |

## 2. Parameter-count audit

### 2.1 Table arithmetic

The six parameter rows add to:

6,291,456 + 368,640 + 9,517,056 + 22,032,384 + 211,456 + 2,097,944 = **40,518,936**.

The listed percentages are approximately 15.53%, 0.91%, 23.49%, 54.38%, 0.52%, and 5.18%. The MoE percentage should round to 54.38%, not 54.37%, under the stated total.

The embedding calculation is correct: 16,384 × 384 = 6,291,456.

### 2.2 Counts that are not yet reproducible

The front-end row of 368,640 is exactly the sum of four bias-free matrices:
- two 384×384 Haar projections: 294,912 parameters;
- 384×96 encoder and 96×384 decoder: 73,728 parameters.

But the described front end also contains two affine RMSNorm vectors (2×384) and three scalar gate parameters (w_rg, theta_rg, b_rg) if implemented as described. That is at least 771 additional parameters unless those parameters are intentionally included in another row or the norms/gates are parameter-free.

The 9,517,056 ZAME-6 count, 22,032,384 pyramidal MoE count, 211,456 mHC count, and 2,097,944 cognitive count cannot be independently reconstructed because the blueprint does not specify every projection shape, bias, norm, bank-specific parameter, router, gate, LoRA rank, ALU head, copy head, MTP head, or whether weights are shared across the eight physical blocks.

For example, if each of eight MoE instances consisted only of one bias-free SwiGLU shared FFN with hidden width 512 and four bias-free SwiGLU routed experts with width 320, its matrix count would be:

8 × 3 × 384 × (512 + 4×320) = **16,515,072**,

not 22,032,384. A second basal/apical projection set or other per-block matrices could account for the difference, but those shapes must be enumerated. This is an illustration of missing accounting, not an assertion that the intended pyramidal module has only one SwiGLU.

The claimed 32.66M active parameters also needs a reproducible formula. It must account for always-active embedding/front-end/norm/shared/output parameters; selected memory banks; shared versus routed FFN parameters; tied/shared matrices counted once; and optional ALU/MTP work.

**Acceptance requirement:** instantiate the exact graph, compute sum(p.numel() for p in model.parameters()), and independently compute expected per-token active parameters from actual router selections. Store an automatically generated parameter report with every run and export.

## 3. Storage arithmetic and format boundaries

### 3.1 Base-5 theoretical payload

For three five-symbol weights per byte and one six-bit scale per 64 weights:

8/3 + 6/64 = **2.7604166667 bits/weight**.

For 40,518,936 values, assuming every parameter is eligible for this representation and groups/padding are handled as specified:
- code bytes: 13,506,312;
- 64-value groups: 633,109;
- packed six-bit scales: 474,832 bytes;
- combined raw code + scale payload: **13,981,144 bytes** before header, alignment, non-matrix tensors, metadata and CRC.

The 81,037,872-byte FP16 comparison is correct only when every parameter is stored as FP16. The hybrid estimate of roughly 24.4 MB is plausible if the full 6,291,456-value embedding is FP16 and every remaining parameter is Base-5 eligible. Actual archives must report exact per-tensor dtype, code bytes, scale bytes, padding and header overhead.

The claimed zlib result of 10–12 MB is not guaranteed by the codebook. Measure it on actual trained checkpoints.

### 3.2 Scale range mismatch

The six-bit scale definition uses exponent e in [-12,+3] and mantissa m in {1, 1.25, 1.5, 1.75}. Its largest representable scale is 2^3 × 1.75 = **14**.

The Lloyd-Max initialization and fitted scale are clipped up to 16. Therefore the quantizer can request scales in (14,16] that the proposed scale codec cannot encode. Either reduce the clipping ceiling to 14 and test the accuracy effect, or change the exponent/mantissa codebook and storage contract.

### 3.3 Do not conflate Q2-v2 with Base-5 .qma

Main's normative production quantization is Q2-v2:
- four symbols {-1, -0.5, +0.5, +1};
- two bits per symbol, four symbols per byte;
- Q2-specific row scales and metadata;
- versioned native ABI qmini_linear_i8_v2.

The proposed five-symbol codebook {-1.5, -0.5, 0, +0.5, +1.5} uses a different three-symbols-per-byte Base-5 codec and six-bit group scales. It is not compatible with Q2-v2.

Use a separately versioned Base-5 archive and distinct native ABI, keeping Q2-v1/v2 readers intact. Specify byte order, header version, tensor offsets, shapes, dtype, group padding, scale table, compressed/uncompressed lengths, CRC coverage, size limits and malformed-file rejection. Reject Base-5 byte values 125–255 because only 0–124 encode valid triples.

## 4. Five-symbol quantization and native arithmetic corrections

### 4.1 The kurtosis label and scale code

The statistic kappa = RMS(w) / mean(abs(w)) is not kurtosis. It is an RMS-to-mean-absolute concentration/shape statistic. Rename it accordingly unless a fourth-moment statistic is added and actually used.

The six-bit scale maximum is 14, while the scale fit permits 16 (see 3.2).

### 4.2 Q-SRT is not “unbiased SAM” and beta=50 is not exact locking

The supplied probability uses epsilon in both logarithm terms:

p_hi = sigmoid(beta × log((u+eps)/(1-u+eps))).

At beta=1 this is not exactly u for eps>0. The prior Q-SRT audit also established:
- the expected second-order curvature term is not Sharpness-Aware Minimization;
- at u=0.5 probability remains 0.5 for every beta, so variance does not vanish at the midpoint;
- finite beta=50 does not produce exact deterministic Voronoi rounding;
- the Taylor expectation requires a remainder term and smoothness assumptions.

Use the exact interior logit log(u/(1-u)) on 0<u<1, define endpoints explicitly, and describe beta annealing as stochastic-to-more-deterministic sharpening, not exact locking or SAM. Test mean, variance, midpoint, boundaries and deployed deterministic quantization.

### 4.3 The two-accumulator formula loses half units

For the stated five-symbol groups, let:

A1 = sum(x | code=+0.5) - sum(x | code=-0.5)
A3 = sum(x | code=+1.5) - sum(x | code=-1.5).

The exact normalized-symbol dot product is:

0.5*A1 + 1.5*A3 = (A1 + 3*A3)/2.

The proposed integer expression ((A1 + A3) >> 1) + A3 is a floor/rounding operation when A1+A3 is odd. It loses half a unit for those cases. Similar loss occurs when applying mantissas by z + (z >> 2) or related signed shifts: integer shifts discard fractional contributions.

Keep the numerator and fixed-point guard bits in a sufficiently wide accumulator; apply the half-unit and CSD scale only at a documented rounding boundary. Test every parity class, negative accumulators, extreme activation values, group tails and overflow bounds against a high-precision Python reference.

“Zero multiply” must be proved from generated assembly for the target ISA, not inferred from source-level shifts/adds. The codebook unpacker, activation scaling, bias and output scaling all count when auditing the full projection path.

## 5. Memory, causality and dynamical-system claims

### 5.1 O(1) memory is only with respect to sequence length

A fixed collection of 8 banks and a 64-slot cache can give constant-in-sequence-length recurrent state for fixed model dimensions. It is not constant independent of width, head count, bank count or slot count. Report exact state bytes per batch item and stream.

### 5.2 Chunkwise Givens / delta memory

A pair-constant decay commutes with a 2D Givens rotation within each pair. However, the rank-one write/erase factor (I - beta*k*k^T) does not generally commute with the rotation. The derivation must explicitly transport keys/queries and prove that the rotated chunk recurrence is algebraically identical to the sequential recurrence, including EOS resets and pinned/working clocks.

A unit lower-triangular solve has determinant one, but det(I+L)=1 alone does not prove the rest of the chunkwise formula or its gradients are correct. Compare the complete chunk transform, final state and gradients against an explicit token-by-token reference over random inputs, all EOS placements and multiple chunk boundaries.

### 5.3 Symplectic wording

A learned Port-Hamiltonian field with positive dissipation is not a conservative Hamiltonian system. The earlier PR #51 documentation correctly calls its update a midpoint-style discretization and explicitly does not claim exact symplecticity for the learned dissipative nonlinear field. Retain that qualification unless a separate proof is supplied.

### 5.4 Birkhoff and “infinite-depth zero explosion”

An exactly doubly stochastic nonnegative matrix has spectral norm one. But three finite Sinkhorn iterations only approximate the Birkhoff projection; they do not guarantee an exact doubly stochastic matrix. Also, a spectral-norm-one stream mixer does not by itself bound an entire residual block, nonlinear FFN, normalization, learned gain or composition across arbitrarily many blocks.

The claim that the whole network has “zero explosion at infinite depth” requires a bound on the complete block Jacobian/residual update, not only on the stream mixing matrix.

### 5.5 Sheaf monotonic energy

The inequality E_F(v_next) <= E_F(v) needs an explicit energy definition, incidence/transport operators, gradient update, and a step-size bound derived from the operator norm/Lipschitz constant. The stated eta <= 0.45/max_deg and ||F_map||_F <= 1 are not enough without defining how max_deg bounds the actual Hessian/operator.

### 5.6 AFAA, LEHF, EDSD and APTR claims remain qualified

- AFAA's clipped Anderson coefficient does not provide exact one-step cancellation for every oscillation factor. For the specified scalar example with clipping to [0.1,0.9], exactness holds only when the unconstrained coefficient is not clipped (rho >= 1/9 for the stated 0<rho<1 example).
- LEHF perturbation directions do not automatically identify a semantic hallucination axis or converge to a dominant eigenvector in arbitrary non-normal/time-varying recurrent systems.
- EDSD's log-determinant term is a log-volume contraction proxy for the stated linear map, not automatically physical Landauer entropy production. The pinned transition norm bound does not bound repeated additive writes.
- APTR's cosine gate is a momentum attenuation/alignment heuristic, not geometric parallel transport and not a guarantee that the full optimizer step descends the loss.

These modules may be ablated as experimental mechanisms, but documentation must not mark their stronger claims as proved.

## 6. Text-to-ALU bridge: float64 is not an exact general-purpose integer ALU

IEEE-754 float64 represents every integer exactly only up to 2^53. A 15-digit input integer is below that limit, but multiplying two 15-digit integers can create a 30-digit result that float64 cannot represent exactly. Repeated operations can exceed signed 64-bit range as well.

The deterministic bridge should:
- parse integer strings into arbitrary-precision integers (or a precisely bounded integer representation with checked overflow);
- parse decimal strings using Decimal/fixed-point or rational arithmetic when exact decimal behavior is required;
- define division, modulo, exponentiation and rounding semantics, including zero division, negative exponents, non-integral powers and resource limits;
- retain original lexical text and units so that 1,234, 1.234, dates, currency, measurements and locale-formatted numbers are not silently conflated;
- bind each number to a semantic role through a typed slot schema, not merely assign numbers by textual order;
- require an explicit operation plan/verifier before executing user-requested arithmetic; extracting numbers alone does not determine which values to multiply, divide or compare;
- format the result from the exact numeric value and separately report any approximate decimal rendering.

A 32-slot scratchpad can be bounded, but it needs explicit overflow policy, slot lifetime, register typing, operation provenance and replay-safe state.

## 7. Tokenizer, EOS and data pipeline

### 7.1 Reuse the existing tokenizer implementation

Main already has a byte-level BPE trainer with configurable vocabulary size (4,096 by default) and a shared special-token list in qmini/text.py. Training a 16,384-token vocabulary does not require a new tokenizer engine. Add a versioned 16K configuration/profile and data manifest using the existing tokenizer code unless a measured limitation justifies a separate implementation.

Current special tokens begin with <pad>, <bos>, <eos>, <unk>, followed by chat markers. <|query|> and <|alu|> are not currently in that contract. Do not silently renumber existing token IDs or reuse an old checkpoint with a different token map. Introduce a tokenizer/config version and validate token strings, IDs and hashes as one artifact set.

Issue #48 is still open: tokenizer source hashes can become stale between provenance capture and the training iterator. Fix the provenance time-of-check/time-of-use window before treating a release tokenizer as source-bound.

### 7.2 EOS target and reset semantics must be separated

The blueprint says targets[eos_mask] = -100. That may prevent the model from learning to predict the EOS token if the mask marks EOS-token positions. Usually EOS itself is a useful supervised target; the recurrent state should be reset at the correct boundary so that the following document cannot read the previous document's state.

Define two separate concepts:
- EOS target mask: whether the model is trained to predict the EOS token;
- state-reset-before-token mask: whether this token starts a new document and must not inherit state from the previous document.

Align these masks after the input/target one-token shift. Do not use one ambiguous eos_mask for both purposes. Test adjacent documents, chunk boundaries, final partial chunks and padding positions.

### 7.3 Dataset mixture is a proposal, not a verified corpus

The 45/20/15/20 percentages are a sampling plan, not evidence that these corpora and task generators have been fetched, verified, normalized or split without contamination. Each source requires an immutable revision, license/provenance record, document count, language distribution, deduplication policy and held-out evaluation exclusion.

The current data pipeline supports generic streaming source formats and provenance metadata, but it does not by itself implement the exact MQAR overwrite, Parity/Mod-3/S5 and ALU rule-trace mixture described here.

## 8. Trainer and Colab readiness blockers

The repository already has a real training CLI, mixed-precision selection, gradient accumulation, cosine scheduling, checkpointing, resume and manifests. Avoid duplicating it before repairing its open blockers.

As of this audit, these focused issues remain open:
- #44 P0: Colab training-ready builder and runner notebooks contain comment-only no-op cells after source reconstruction.
- #43 P1: runner references an undefined TRAINING_DEFAULTS_PATH and the checkpoint interval disagrees with the bundled default.
- #49 P1: resume contract does not bind device/autocast precision policy, allowing a silent CPU/FP32 ↔ CUDA/BF16/FP16 transition.
- #48 P2: tokenizer provenance hash can become stale before the training iterator reads the data.

Fix these with non-GPU regression tests before starting the 40M Colab run. TPU/XLA must be a separately tested backend; a CUDA autocast trainer does not become TPU-compatible simply because the precision type is called BF16.

The 100M-token pilot should first measure sustained tokens/sec, peak accelerator memory, checkpoint write/restore time, restart correctness, energy/cost where available, validation NLL and data-loader throughput. Only then choose whether a 1.5B–3B target is affordable. No training duration should be promised from token count alone.

## 9. Transformer++ baseline: a reproducible parameter formula

The listed baseline needs a defined SwiGLU intermediate width and bias/norm policy. Under these explicit assumptions:
- vocabulary 16,384 and tied 384-dimensional embeddings;
- 14 layers, model width 384;
- 6 query heads, 2 KV heads, head width 64;
- bias-free Q, K, V and output projections;
- bias-free SwiGLU with intermediate width F;
- two affine RMSNorm vectors per layer and one final RMSNorm;
- RoPE has no trainable parameters;

the attention projection weights per layer are:

(384 + 128 + 128 + 384) × 384 = 393,216.

The complete parameter formula is:

P(F) = 11,807,616 + 16,128 × F.

At F=1780, this gives **40,515,456 parameters**, only 3,480 below the stated Q-Mini target 40,518,936 under the assumptions above. At a hardware-friendly F=1792, it gives 40,708,992. Choose one policy and compute the actual instantiated count; do not call it exact until the implementation's graph and saved config produce the reported count.

A fair result should include:
- same tokenizer and token IDs;
- same train/validation/test document split and supervised-token count;
- same data order or reproducible sampling plan;
- a declared tuning budget and seeds for both models;
- both iso-token and iso-compute/iso-wall-clock curves, because adaptive recurrent loops make equal token counts unequal compute;
- separate base-model and tool-assisted arithmetic evaluations. If Q-Mini uses an ALU, either give the baseline the same external tool for a tool-parity comparison or report tool-enabled Q-Mini as a separate system result;
- confidence intervals and error breakdowns, not a single best run.

Depth scaling from r=1 to r=12 is native to a recurrent model. A fixed-depth Transformer++ does not have the same knob; define a fair repeated-pass/compute scaling experiment separately instead of treating the axis as identical model depth.

## 10. Native runtime and speculative decoding

The current qmini/native_kernel.cpp contains Q2-v1/v2 decoding and an ARM NEON path with scalar fallback. The inspected source has no AVX2 implementation, no Base-5 decoder and no .qma archive loader. It exports the Q2 ABI qmini_linear_i8_v2.

Therefore:
- retain the existing Q2 native kernel and ABI for backward compatibility;
- implement the Base-5 archive reader and 5-symbol projection under a new versioned API;
- implement and test scalar first, then ARM NEON and AVX2, with feature detection and exact fallback behavior;
- benchmark generated machine code and real device performance; source-level “shift-add only” comments are not hardware proof;
- build a standalone runtime only after the trained model graph and export contract stop changing.

Speculative decoding preserves the target sampling distribution only when draft and target proposal distributions, conditional acceptance and residual sampling are implemented exactly. State rollback must restore every recurrent cache, memory bank, copy buffer and random generator. The claimed 1.6x–1.8x speedup is a benchmark target, not a mathematical guarantee.

## 11. Parallel workstream coordination

Separate folders reduce edit conflicts but do not guarantee zero conflicts. All workstreams share configuration schemas, module interfaces, package exports, tests, tokenizer special-token IDs, checkpoint format and CI.

Before delegating:
1. freeze config fields, tensor shapes, state contracts, dtype/device policy and module forward signatures;
2. name one owner for shared config, package exports, training entry points and file format;
3. require each workstream to submit an isolated branch with tests and a file-ownership manifest;
4. integrate sequentially after dependency contracts pass; do not allow multiple agents to edit shared files concurrently;
5. use one integration branch and one parameter-report/checkpoint-manifest schema.

## 12. Corrected implementation order

### Milestone 0 — freeze the real contract
- Resolve the six module parameter counts and active-parameter formula.
- Choose Q2-v2 or Base-5 deployment as separate explicit artifact contracts; do not mix them.
- Freeze the 16K tokenizer special-token IDs and EOS/state-reset semantics.
- Correct optimizer/theory claims that remain unsupported.
- Freeze model state, memory state and checkpoint tensor shapes.

### Milestone 1 — repair existing repository blockers
- Fix #44 and #43 notebook failures.
- Fix #49 resume numerical-policy contract.
- Fix #48 tokenizer provenance consistency.
- Run existing tests and notebook static execution/AST checks.

### Milestone 2 — implement and preflight the 40M graph
- Add config and module graph behind ablation switches.
- Require every switch to have a functional OFF path and an ON/OFF parameter/latency/loss report.
- Add full-sequence vs streaming, every-prefix future-leak, EOS-boundary, chunk-state and gradient parity tests.
- Audit actual total/active parameters and model state bytes.

### Milestone 3 — data and learning proof
- Produce a 16K tokenizer with immutable provenance.
- Prepare the four data/task streams with separated train/validation/test splits.
- Run the tiny deterministic learning proof and a 100M-token pilot.
- Verify checkpoint interruption/resume, RNG continuity, optimizer/scheduler state and precision policy.

### Milestone 4 — matched baseline and ablations
- Train matched Transformer++ baseline and Q-Mini with the same tokenizer, data and declared compute budgets.
- Run module-by-module ablations rather than enabling every unproven theory by default.
- Publish benchmark families, sample counts, hardware, seeds and failures.

### Milestone 5 — export and native runtime
- Freeze .qma version 2 (Base-5) separately from Q2-v2.
- Validate pack/unpack, CRC, malformed-input rejection and Python/C++ parity.
- Add AVX2 and ARM NEON; measure actual handset/laptop throughput, RSS, energy and sustained thermal behavior.
- Release a CLI only after a trained checkpoint and export have passed those gates.

## 13. Claims that must not appear as established facts yet

Do not claim any of the following until supported by a derivation and test covering the integrated implementation:
- Q-SRT is SAM or has exactly zero rounding noise at all converged positions;
- the optimizer is exact Riemannian mirror descent after Newton-Schulz transformation;
- AFPLE has the stated Gibbs stationary distribution;
- APTR is geometric parallel transport or guarantees loss descent;
- a dissipative Port-Hamiltonian midpoint update is exactly symplectic;
- three Sinkhorn iterations guarantee an exact Birkhoff projection;
- mHC alone proves infinite-depth zero explosion;
- Sheaf energy decreases under the stated bound without the complete operator derivation;
- AFAA yields an exact one-step jump for every oscillation case;
- LEHF detects hallucination or always identifies a dominant semantic eigenvector;
- EDSD is exact Landauer entropy production or guarantees memory retention;
- the sleep update guarantees zero forgetting over infinitely many cycles;
- float64 is an exact general-purpose 15-digit multi-step ALU;
- a five-symbol source kernel has zero multiply instructions without target assembly verification;
- speculative decoding gives a fixed speedup independent of acceptance rate and overhead.

## 14. Repository facts at audit time

- Main already supports configurable byte-level BPE; default vocabulary is 4,096.
- Main supports generic source ingestion and prepared token streams, but not the exact four-way benchmark/task mix in this blueprint.
- Main's production packed weights are Q2-v2, not Base-5.
- Main has a resumable single-device trainer; distributed FSDP/ZeRO and a verified TPU backend are not implemented by this blueprint.
- The native C++ kernel has scalar and ARM NEON Q2 projection paths; no AVX2 or Base-5 engine was found in the inspected source.
- The proposed 40M QMiniLDL model and exact architecture paths are not present in main.
- PR #51 and #52 remain isolated/open; PR #54 and #55 are documentation-only audit PRs. None is merged into main at the time of review.

**Final decision:** Adopt the milestone order, but first resolve the parameter graph, format compatibility, tokenizer/EOS contract and four open training blockers. Promote the 40M model from blueprint to implementation only when each claimed invariant has a corresponding executable test. No architecture, tokenizer ID map, quantization format, or trainer behavior is silently replaced by this audit.


## 15. Global module API, FP32 islands, and ablation semantics

### 15.1 The forward(x, alpha=1.0) rule needs a precise scope

Ordinary torch.nn.Linear.forward accepts the input tensor, not a quantization/curriculum coefficient named alpha. Requiring every linear-like object in the whole project to accept an undocumented alpha parameter would either force unnecessary wrappers around unrelated projections or produce inconsistent behavior.

Define a dedicated projection protocol, for example:
- trainable low-bit projection modules accept forward(x, *, alpha: float | Tensor = 1.0);
- alpha=0 is the explicitly defined full-precision/master path;
- alpha=1 is the explicitly defined quantized/deployment path;
- intermediate alpha interpolation has one mathematically consistent forward definition and a separately documented backward/STE rule;
- non-quantized utility layers (RMSNorm, embedding lookup, router gates, ALU, scalar control heads) do not pretend to implement a quantization alpha unless they actually use it.

Every projection must be tested at alpha endpoints and intermediate values, including finite gradients, output dtype, state-dict key stability and packed-export parity. Do not implement a generic alpha argument that silently ignores its value.

### 15.2 FP32-sensitive operations need executable dtype assertions

The list of operations that must stay in FP32 should be implemented as explicit autocast-disabled numerical islands, not as comments in the blueprint. At minimum test:
- RMSNorm variance/mean and reciprocal square root;
- log-decay accumulation and exponential reconstruction;
- Sinkhorn normalization, Sparsemax threshold selection and router load statistics;
- triangular solves / chunkwise memory state transitions;
- PonderNet survival/exit probabilities and KL;
- Fisher statistics, natural-gradient denominators and optimizer state;
- state ceilings, contradiction/energy calculations and ALU register arithmetic.

The tests must run under CUDA FP16 and BF16 autocast when hardware is available, assert internal tensor dtypes at the operation boundary, check finite forward/backward values, and compare against FP32 reference outputs with operation-specific tolerances. CPU-only CI can test the guards and explicit casts, but it cannot certify accelerator autocast behavior.

### 15.3 Ablation flags must preserve a defined checkpoint contract

For every use_* switch, document whether OFF means:
- bypass the module while retaining its parameters/state in the checkpoint;
- instantiate a smaller graph with a different parameter count; or
- replace the module with a defined baseline operation.

Do not mix these modes under one ambiguous boolean. Record the full ablation config and module graph fingerprint in the checkpoint/export manifest. A checkpoint trained with one structural configuration must refuse to load under a structurally incompatible configuration unless there is an explicit, tested migration.

For each flag, report total and active parameter deltas, executed FLOPs/latency, validation loss and task scores. A flag that changes no output or has no measured ablation effect is not a verified engineering control.

