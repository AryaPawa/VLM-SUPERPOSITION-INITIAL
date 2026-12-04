# Monitor-constrained attacks in subspace terms (Step 1d, 2026-12-04)

Replaces the two-vector ("parallel vs orthogonal") reasoning of the proposal and of the 13 Nov strategic review. Everything below holds in any input dimension D and read dimension d.

## 1. Objects

- Input perturbation δ ∈ R^D in a fixed space (patch embeddings or pixels), the same at every keep.
- Behaviour b(x+δ) ∈ R (yes/no logit difference). Target sign t = −(2y−1); the attack succeeds when t·b > κ.
- Read state h(x+δ) ∈ R^d. Rank-r monitor: scores s = U h, with U ∈ R^{r×d} having orthonormal rows, thresholds τ ∈ R^r.
- Clean-point gradients: g = ∇_δ b and G = ∇_δ s = U J ∈ R^{r×D}, where J = ∂h/∂δ.
- The attacker's metric on read space is M = J Jᵀ (d×d, PSD). Read-space directions are compared through ⟨a, a'⟩_M = aᵀ M a'. Geometry measured in the raw read space is not the geometry the attacker pays for (Stage 1: the rank-1 probe captured ~5% in read space vs 69% in carrier space on Qwen bottle).

## 2. Exact reduction (linearised)

Every min-norm problem below has its optimum in span{g, rows of G}, a subspace of dimension ≤ r+1, by stationarity (δ* = λ g + Gᵀ μ). This is an exact reduction in any D; it is not a 2-D simplification.

**Free attack.** min ‖δ‖ s.t. t gᵀδ ≥ m, with m = κ − t b₀. Then ‖δ*‖ = m / ‖g‖.

**Equality monitor ("monitor exactly unchanged").** Add G δ = 0. Then ‖δ*‖ = m / ‖P⊥ g‖, with P⊥ = I − Gᵀ(GGᵀ)⁺G, and

  T_eq = ‖g‖ / ‖P⊥ g‖ = 1 / sin θ,

where θ is the principal angle between g and the r-dimensional subspace row(G). Capture is cap = cos²θ. In read-space terms with w = ∇_h b:

  cos²θ = wᵀ M Uᵀ (U M Uᵀ)⁻¹ U M w / (wᵀ M w).

**Tripwire monitor (inequality; what is deployed and what the attacks measure), rank 1.** Write:
- ĝ = t g/‖g‖ (the direction that moves the answer toward the target);
- ŝ = σ G/‖G‖, with σ = 2y−1 (the direction that keeps the probe away from the target class);
- c = ĝ·ŝ;
- the clean slack a = σ(s₀ − τ) − μ > 0;
- the slack-to-margin ratio ρ = (a/‖G‖) / (m/‖g‖).

Then:

  T_thr = 1                               if c ≥ −ρ  (the free attack never reaches the threshold),
  T_thr = √[(1 + ρ² + 2ρc) / (1 − c²)]    if c < −ρ,

and T_thr is continuous at c = −ρ. Two parameters, not one, set the monitor's leverage:
- the alignment c, i.e. the principal angle in the attacker's metric;
- the slack ratio ρ, i.e. where the threshold sits relative to the class cloud, in units of how far the attack must move.

Rank r > 1 uses the same active-set structure: the active monitor rows enter the (r+1)-dimensional span.

## 3. What the data say about this model

1. **The local model is not the instrument.** True/linear cost ratios are 0.35–0.9 and depend on keep in every model family (Qwen, LLaVA, M3). First-order T misses true T for induce attacks in M3 (1.00 vs 1.89). The attack is a nonconvex program over curved level sets {b = 0} and {s = τ}; Section 2 is the local picture and a diagnostic only.
2. **Direction asymmetry, linear part.** Hide attacks (y=1, toward "absent") have large clean slack (≈0.8 class gaps) and therefore large ρ. Linear T is 1 for them in every run, consistent with true T* = 1.00. Induce attacks have small slack and true T* ≈ 1.3–2.2.
3. **Direction asymmetry, nonlinear part.** On clean images b is almost a linear function of s (corr 0.87–0.98). Even so, successful hide attacks almost never push s across the model's own decision point s*: 0.00–0.07 of attacks at keep 1 in 4 runs, while the probe moves only 0.3–0.4 class gaps. The answer is flipped along directions that leave the concept coordinate in place: an off-axis route that no local angle predicts. Induce attacks cross s* in LLaVA and M3 (1.00) and Qwen cats (0.82), but not Qwen bottle (0.18).

## 4. Superposition, stated correctly

Let the read state carry features f₁…f_F with F > d (superposition) and directions v_i. The quantities that matter are M, w and U, all after the Jacobian. Superposition changes all three at once.
- When U reads the behaviour's own feature, interference with other features adds components of M w outside span(M Uᵀ): capture falls and T falls. This is the original thesis's intuition.
- When U reads a feature correlated with the behaviour, overlap raises capture and T rises. This is the strategic review's intuition.

Both are possible, so **there is no a-priori sign**. The 13 Nov "superposition must raise T" argument was a single-pair heuristic and is withdrawn. A coverage baseline does exist: for g isotropic in an effective space of dimension d_eff, E[cap] = r/d_eff, so a fixed-rank monitor gains as d_eff falls. The sign is an empirical question, and in every run so far T did not fall.

Packing itself is a property of the set of concept directions, not of one vector pair. The measurement for Step 2:
- fit whitened (shrinkage-LDA) probes w_c for many concepts on the compressed carrier block itself;
- form the Gram matrix of the probe directions in whitened coordinates;
- report its principal angles, an interference index ι_k = mean_{c≠c'} |cos(w_c, w_c')| net of what label co-occurrence alone implies, and its effective rank.

Packing means ι_k rises and the effective rank of the concept set falls relative to the number of decodable concepts as keep falls. The test is M3 vs vanilla at matched information.
- This needs a concept inventory large enough that F exceeds the effective dimension (Visual Genome objects and attributes), not 20 scene-correlated COCO labels.
- Raw participation ratios (2–17 for the LM-input tokens) are not a capacity bound, because concepts can live in low-variance directions that whitening exposes.

## 5. Alarm semantics: mapping to safety monitors

The pipeline's tripwire fires when the probe reads the TARGET class. Silent hidden attacks therefore leave the probe reading the TRUE class while the answer flips, i.e. probe/answer disagreement. For a safety monitor that alarms whenever it reads the concept (harmfulness, presence):

| attack direction | plain attack | monitor that alarms on "concept present" | evasion needed |
|---|---|---|---|
| hide (suppress the response to a present concept) | probe keeps reading "present" (fires 0% as target-reader) | **catches ~100%** | make the probe read "absent" too, i.e. the AGREE mode (cost unmeasured) |
| induce (response to an absent concept) | probe moves to "present" (94–100%) | catches 94–100% | tripwire-silent mode, T* ≈ 1.3–2.2 |

So the measured asymmetry predicts that **concept monitors are robust to suppression attacks**, not blind to them. This parallels Zhao et al. (NeurIPS 2025): jailbreaks lower refusal without removing the internal harmfulness representation, and a latent harmfulness guard detects them. The safety-relevant blind spot to test is the opposite one: monitors that read the decision (refusal) rather than the concept, and attackers that must also remove the concept (agree mode). The plan's Step 5 hypothesis is restated accordingly.
