# Option: FiLM conditioning in every layer (revises `task_embedding.md`)

Revision of `preplan/task_embedding.md` based on AlphaGenome 2 (AG2). This is a design option, not an implementation plan; turn it into a numbered `plan/` file before implementing.

**Source:** Gayoso A, Mottram A, Karollus A, ..., Kohli P, Avsec Ž. "AlphaGenome 2 predicts regulatory activity and variant effects across cell states." bioRxiv, posted 2026-11-17. doi:10.64898/2026.11.11.765857 (Google DeepMind; CC-BY-NC 4.0).
**Research-hub notes:** `research-hub/projects/seq2f/notes/2026-12-03-alphagenome2-film.md`.

---

## What AG2 does (quoted or closely paraphrased from the paper)

### Condition vector
`c ∈ R^D` (D = 256) = `LayerNorm(E_tax(species) + E_cond)`. `E_cond` comes from either:
- a **learned embedding table**, one row per reference condition (ontology-defined tissue/cell type/state), or
- **expression conditioning**: `Adapter(z) = Linear_256(GeLU(Linear_8192(LayerNorm(z))))`, where `z` is a 256-d scRNA-seq cell embedding from a separately trained autoencoder. For a population (cell type, state, metacell) they use the mean cell embedding.

### FiLM layer (paper pseudocode)
```python
def FiLM(x: Array[B, S, C], c: Array[B, D]) -> Array[B, S, C]:
    c = c * Parameter('input_scale', shape=[D], init=TruncatedNormal())
    c = c + Parameter('input_offset', shape=[D], init=Zeros())
    c = GeLU(c)
    scale = Tanh(Linear(C, w_init=TruncatedNormal(1e-8), b_init=Ones())(c))
    offset = Linear(C, w_init=TruncatedNormal(1e-8), b_init=Zeros())(c)
    return scale * x + offset
```
> "Projections are initialized with near-zero weights (10⁻⁸), unit pre-activation scale bias and zero offset bias, so FiLM initially scales normalized activations uniformly by tanh(1) ≈ 0.76 with per-channel scales bounded in (−1, 1)."

### Where FiLM goes
> "FiLM layers are applied immediately after normalization in every convolutional block of the encoder and decoder, and in every transformer block." Each FiLM layer has its own parameters.

Conv block template: `Conv1D(GeLU(FiLM(RMSNorm(x), c)))`. Norm layers followed by FiLM have **no static affine parameters**; FiLM supplies all per-channel scale/shift.

### Ablation: where conditioning enters (their Supplementary Fig. 4)
> "Restricting where condition embeddings enter the network showed that conditioning only at the output or decoder layers yielded minimal gains over the multitask baseline, whereas conditioning the transformer and encoder drove the primary improvements."

Design: 5 restricted FiLM configs + unconditioned multitask baseline + full conditioning, trained from scratch on the same split, 3 seeds each. (Supplementary numbers not checked.)

### Heads decoupled from conditions
Each output head has a fixed set of channels (assay/technical factors) **reused across all conditions**, instead of AG1's one channel per condition.

### Training
One condition sampled per training example. A later stage refines only the condition embeddings + modulation layers with the rest frozen. The expression adapter is trained last, on a frozen model.

### Stated limits
> "The model can still struggle to distinguish fine-grained states such as neuronal subpopulations."
Condition embeddings are correlational; it's unclear whether the model predicts responses to perturbations or dynamic transitions.

---

## What changes vs. `task_embedding.md`

| | `task_embedding.md` (v1) | This option (v2) |
|---|---|---|
| Where FiLM goes | Once, on the dilated-conv tower output, before the task heads | In every layer: first conv + each of the 8 dilated residual blocks |
| Heads | Per-task profile/counts heads | **One shared** profile head + counts head; condition enters only via FiLM |
| Temporal regularization (plan 07) | Separate add-on | Not needed: ordering lives in the embedding |
| Init | Not specified ("training instability risk") | Near-identity init as in AG2 |

AG2's ablation suggests v1 (output-only conditioning) gives little over the plain multitask model.

## Proposed design (to verify before planning)
1. **FiLM in every block** of the accessibility (no-bias) model. Cost per layer: two `D → 512` projections.
2. **Normalization: check first.** As far as I know, ChromBPNet's dilated blocks have no normalization layers. Verify in `/data/qlyu/code/chrombpnet_multitask/chrombpnet/training/models/bpnet_model.py`. Options:
   - add RMSNorm (no affine) before each FiLM, as AG2 does, or
   - skip the norm and initialize FiLM as an exact identity (scale bias so that scale = 1, offset = 0).
3. **Bias model stays unconditioned and frozen.** Tn5 bias doesn't depend on condition; this is unchanged from the current design.
4. **Condition embedding:**
   - learned table, one row per condition (P6 … P21, plus DR), with a **small D (8–32)** since we have ~10–20 conditions, not hundreds;
   - optionally factorized, `c = LayerNorm(E_age + E_rearing)`, so the model can predict unseen age × rearing combinations (speculative);
   - later: expression conditioning from the multiome RNA of the same cells (e.g. metacell embeddings or L2/3 archetype scores) to resolve states within a timepoint.
5. **Training:** sample one condition per example. Cost: the trunk can't be shared across conditions, so each condition needs its own forward pass (train, eval, DeepSHAP). It scales linearly with the number of conditions; fine at ChromBPNet size.

## Evaluation
Ablation in AG2's style on P8/P14/P21, 3 seeds each:
- (a) independent per-task heads (current, λ = 0)
- (b) best temporal-regularization λ (plan 07)
- (c) FiLM on tower output only (`task_embedding.md`)
- (d) FiLM in every layer + shared head (this option)

Metrics: `run_multitask_cross_eval.py` (s15), i.e. diagonal vs. off-diagonal r and Δ-correlation on `diff_peaks_top10/25`. AG2's gains were concentrated in condition-specific signal, which these metrics target.

Generalization test: hold out one timepoint (e.g. P12) and predict it by interpolating the P10 and P14 embeddings.

## Caveat
Our contexts (the same L2/3 type at different ages and rearing conditions) are the kind of fine-grained states AG2 says remain hard. Expect modest effects; judge by the differential-peak metrics, not by overall r.
