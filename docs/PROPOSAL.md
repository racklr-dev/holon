# Holon: a sparse predictive lattice of interacting models

Status: research proposal, 16 December 2026. Phases 0-1 are implemented; Phase 2 (spiking coding, delta memory, gradient-checked GLA with causal conv, SiLU gate, RMSNorm and selective decay, blend pooling, hybrid slice with optional GLA expert and controller routing, multi-seed real-text LM baseline comparison, 1 MB larger matched run and long-passage evaluation) and Phase 3 (lattice nodes with bottom-up composition, ledger, calibration, TM bridge, online scope discovery with runtime node creation, active-set controller routing experts and nodes, nested/placebo evaluation suite, unified streaming loop, and a comportex-derived spatial pooler in `holon.columns.spatial-pooler` with optional hybrid/unified wiring) are substantially in place; see README.md and docs/LM-RESULTS.md for what remains.

Holon is a proposed alternative to the monolithic Transformer LLM. The high-level architecture is a lattice of many small, explicit probabilistic models that feed states and errors to each other, in the style of `bayesian-news-model`. The learning framework inside and between those models comes from HTM (sparse distributed representations, temporal memory, local Hebbian learning) and SpikingBrain (adaptive-threshold spiking, sparse event-driven activations, hybrid compressed memory, sparse experts).

Note on sources: the PDF (`neco_a_00893.pdf`) could not be passed to the model as a PDF attachment, so its text was extracted with `pdftotext`. It is Cui, Ahmad & Hawkins (2016), "Continuous Online Sequence Learning with an Unsupervised Neural Network Model", *Neural Computation* 28(11):2474-2504: the HTM sequence memory paper.

---

## 0. Proposal in one page

Most work on brain-inspired alternatives to LLMs changes one layer of a Transformer (attention, activation, quantisation). Holon changes the unit of computation and the learning rule:

1. **Many interacting models, not one network.** The top level is a lattice of nodes indexed by *scope* (a concept/context region) and *time scale*. Each node is its own small model of what happens in its scope, with declared inputs, outputs and uncertainty. Nodes exchange states, summaries and prediction errors bottom-up, top-down and laterally; forecasts are write-only and scored when outcomes resolve. This is `bayesian-news-model` generalised from places and quarters to arbitrary streams and concepts.
2. **Sparse learned memory, not dense weight matrices.** Each node owns a pool of cheap experts. The core expert is an HTM-style sequence memory: sparse distributed representations (SDRs), columns and cells, context-specific dendritic segments, local permanence updates, multiple simultaneous predictions, and growth of new cells/segments when surprised. This gives single-pass online learning, branching-sequence handling and resistance to forgetting without replaying the whole training set.
3. **Compressed long-range memory and sparse compute from SpikingBrain.** Alongside the HTM expert, a gated linear-attention / delta-rule recurrent state carries long-range associations in constant memory; sliding-window layers cover precise local order. Projection activations are turned into integer spike counts by adaptive-threshold spiking and expanded to ternary/bitwise spike trains for event-driven accumulation. Experts are selected sparsely (MoE), and the controller runs only the nodes and experts it needs.
4. **Bayesian glue, not global backprop, as the main learning signal.** Node heads learn by online EM with forgetting under conjugate priors (Gamma/Beta/Dirichlet), pool priors across the hierarchy, weight each input group by its discounted track record (with tempering so useless groups cost nothing), carry parameter uncertainty into forecasts and recalibrate against outcomes. Small gradient-trained projection layers are allowed as encoder/readout glue, and are kept only where ablations show they earn their keep.
5. **An outcome ledger keeps it honest.** Every prediction is issued with a timestamp, features and model version, before the outcome. Proper scores (log score, Brier, CRPS) accumulate per node, per expert, per input group, and set the blend weights. Evaluation is rolling-origin, grouped and gapped, with registered tests.

The bet: on streaming, non-stationary data the Holon profile (continual learning, calibrated uncertainty, inspectable structure, constant-memory long context, sparse compute) is more valuable than another point on the dense next-token-prediction scaling curve, and a small-scale hybrid can show that without matching frontier LLMs. Language modelling is the forcing function and benchmark, not the only target.

The rest of this document gives the sources, architecture, learning rules, phased plan, and capability tests.

---

## 1. What was reviewed

### 1.1 The HTM sequence memory paper (Cui, Ahmad & Hawkins 2016)

Mechanisms worth building on:

- **SDRs.** A symbol or value is encoded as a sparse binary vector (2048 bits, 40 active in the paper). Overlap encodes similarity; unions support composition; the code is robust to noise and cell death.
- **Sequence memory over columns and cells.** Each column has many cells. A cell is active or predicted; a distal dendritic segment recognises a context of previously active cells. A cell becomes predicted when some segment's overlap with the previous active set exceeds threshold theta (15 in the paper). A cell in a winning column fires if it was predicted; otherwise the column bursts.
- **Local Hebbian learning.** Only segments that predicted the input get reinforced: active synapses increase by `p+`, inactive ones decrease by `p-`, and predicted-but-inactive segments get a small decrement `p--`. No segment is reinforced unless it was predictive before the input arrived. New segments grow synapses to currently active cells.
- **Multiple predictions and branching.** Predictions are sets of cells; several continuations stay active until evidence disambiguates. Results show robustness to noise, continuous learning after sequence changes, and high-order sequence prediction without task-specific tuning.
- **Anomaly = low prediction.** Burst rate / prediction overlap is a natural surprise signal, usable by a higher-level model.
- **Known limits, stated by the authors.** HTM was weaker than LSTM on grammar tasks (98.4% vs 100% on Reber after 500 sequences), could not learn parity, and was only tested on low-dimensional streams. The proposal addresses these with hybrid memory and small gradient glue, not by pretending they do not exist.

### 1.2 HTM research repositories

- `htmresearch/htmresearch/algorithms/`: `apical_tiebreak_temporal_memory.py` (top-down apical input disambiguates cells when basal input alone cannot), `extended_temporal_memory.py` (extra distal inputs, e.g. motor efference), `location_modules.py`, `lateral_pooler.py`, `union_temporal_pooler.py`, `faulty_temporal_memory.py` and others.
- `htmresearch/projects/`: `feedback` (top-down feedback disambiguates ambiguous inputs and preserves high-order context under variation), `sequence_learning` (high-order, continuous learning, fault tolerance; cells killed mid-training and accuracy recovers), `continual_learning`, `relational_memory`, `grid_cell_learning`, `location_layer`, `sparse_rl`, `things_classification`, etc.
- `htmpapers/`: reproducible code for the spatial pooler, sequence memory (`why_neurons_have_thousands_of_synapses`), location/grid-cell object recognition, "How Can We Be So Dense?" (sparse representations), "Going Beyond the Point Neuron" (active dendrites + k-WTA sparse representations for continual learning), "Avoiding Catastrophe" (active dendrites for multi-task routing).
- `htmresearch-core`, `nupic.core-legacy`, `nupic.research.core`: the old C++/Python cores. Useful as algorithm references (TM, SP, connections), not as dependencies; they are legacy Python 2 era code.

Take: SDR encoders, local permanence learning, segment growth/pruning, burst = surprise, apical feedback as the interface from lattice nodes to sequence experts, active-dendrite context routing, cell-death robustness test.

### 1.3 SpikingBrain-7B repository and report

- Architecture (`hf_7B_model/`): interleaved Gated Linear Attention (`gla_attention.py`: state `S_t = diag(g_t) S_{t-1} + k_t^T v_t`, read `q_t S_t`, constant memory) and sliding-window attention (`window_attention.py`), FFN/SwiGLU, 1:1 inter-layer hybrid, linear-time training, constant-memory streaming inference. `hf_7B_VLM/`, `vllm_hymeta/`, `W8ASpike/` (`quant_linear.py`, `Int2Spike`).
- Adaptive-threshold spiking: no decay, soft reset, threshold proportional to mean absolute activation, integer spike count in one step; at inference expanded into binary / ternary / bitwise spike trains whose weighted sum reproduces the linear output. Report: 69.15% sparsity achieved, negligible accuracy loss with 8-bit weights, >100x TTFT speedup at 4M tokens for the 7B model.
- MoE upcycling and modular specialisation (76B: 16 routed + 1 shared expert, top-1, dense FFNs kept in early layers); conversion pipeline from a pretrained Transformer with continual pretraining on ~150B tokens (~2% of from-scratch data). SpikingBrain2.0 (2026) extends this with dual-space sparse attention and INT8-spiking / FP8 paths.

Take: compressed recurrent memory + local window, adaptive-threshold spiking and bitwise/ternary coding, sparse expert routing, conversion/distillation as a scaling option, fast-slow and network/neuron two-level sparsity. Treat energy claims carefully: on GPUs the benefit is sparsity and integer addition; event-driven energy savings need asynchronous hardware.

### 1.4 bayesian-news-model

Much larger than `DESIGN.md` suggests (about 28k lines of Clojure for Jolt: `bnm.model`, `bnm.lattice`, `bnm.engine`, `bnm.calibrate`, `bnm.assimilate`, `bnm.buffers`, `bnm.sfc`, `bnm.sheaf`, `bnm.eval`, `bnm.store`, ...). The README, `DESIGN.md`, `PRINCIPLES.md`, `LATTICE.md`, `RECURSIVE.md`, `COUPLED-SYSTEMS.md` and `PLAN.md` document what has been learned the hard way. Patterns to carry over:

- **Node = scope x time scale.** Every place and scale is the same kind of object: a small dynamic model with its own inputs and weights. Every node predicts at its own scale; zooming is moving in the place or time tree.
- **Hawkes-like excitation with two time scales (fast weeks, slow months).** Node rate = baseline + own history + parents' history + same-level neighbours' history, with learned excitation weights that form a "what drives what" graph. Online EM with forgetting and scale-free Gamma priors; every bin is training.
- **Recursion.** Children build up into parents (identities such as sums and survival products, plus emergent features like common shock, breadth, disagreement); parents pass lagged context down. Bottom-up vs own-level forecasts blend by recent accuracy.
- **Forecast discipline.** Forecasts are write-only ledger entries, never read back as state. Parameters are drawn from posteriors in Monte Carlo forecasts; excitation is projected below criticality. Calibration is learned online from outcomes (coverage/sides), and everything is scored by proper scores against hard benchmarks (climatology, persistence, last-12-months, history-as-sample).
- **Models feed models under contract.** Modules declare reads and emits with units and known years; the sheaf reader refuses reads after the node's origin; accounting closes; "within, not level" (pass changes, not levels already visible to the receiver).
- **Selection pressure and cost-free links.** A new input enters nested (with vs without) and against a placebo. Weights come from discounted out-of-sample log score with shrinkage/tempering, so a noise group costs approximately nothing (`<= 0.0003` Brier in their tests). Connecting everything without this is known to hurt.
- **Evaluation.** Rolling-origin folds grouped by time and episode, with a gap at least the label window; forward-only registered ledger as the only basis for claims; "test first, register first"; a worse score is a question, not a verdict, until root-caused; "learned, not set"; "fed as data arrive".

Take: the entire node contract, online Bayesian learning/weighting/calibration discipline, hierarchy composition rules, forecast ledger and evaluation protocol. This is the high-level skeleton.

### 1.5 Supplementary online research (2025-2026)

- **Thousand Brains Project / Monty** and **The Thousand Brains Theory 2.0** (arXiv:2507.05888): repeating learning modules with a common messaging protocol (CMP), reference frames, voting, burst sampling (grow/shrink hypotheses on surprise), heterarchical rather than strictly hierarchical connectivity. Monty two-year report (2026) documents hierarchical compositional connectivity.
- **Predictive coding (PC)** as a local credit assignment alternative: circular PC networks get depth from energy minimisation and scale to TinyStories/WikiText-103 (arXiv:2611.27610); ePC makes deep PC practical in digital simulation (2026); temporal PC + approximate RTRL matches BPTT on machine translation at 15M params (arXiv:2602.18131); DeltaNet-PC treats per-step memory updates as latent variables, giving test-time verbatim memory without BPTT (arXiv:2610.15185); Harmonic stacks predictive-coding SSM levels with error input (2026, preprint); LPC-SM combines local attention, persistent memory, predictive correction and sparse control (arXiv:2604.03263).
- **Spiking LLMs**: SpikingBrain2.0 (arXiv:2604.22575); NeuronSpark (arXiv:2603.16148, 1.1B spiking SSM trained from scratch, input-dependent spike dynamics, learns fast-slow allocation); URCHIN (arXiv:2609.13899, parallel-scan SSM training and event-driven RNN inference with identical weights and scores); TTFS "at most one spike" LLMs (arXiv:2609.05151); SpikingLM (2026); SpikeOPD on-policy distillation for spiking LMs (arXiv:2608.27857); BiSpikCLM softmax-free binary spiking LM (arXiv:2605.13859).
- **Continual learning with sparse memory**: CALM (SDM + dual-system fast/slow transformers, Technologies 2025); sparse memory finetuning (arXiv:2510.15103, updating only memory slots specific to new input cuts forgetting dramatically); HiCL (arXiv:2508.16651, grid-cell + dentate gyrus sparse coding + CA3 autoassociative memory + mixture of experts); columnar SNNs for continual learning (arXiv:2506.17169); SERENA self-regulated neurogenesis (2025).

Take: module messaging/voting, burst sampling, predictive-coding style local credit assignment, test-time memory as a latent, event-driven native spiking dynamics, sparse-memory consolidation without catastrophic forgetting.

### 1.6 What to take, what to leave

| Idea | Source | Role in Holon |
|---|---|---|
| SDR encoder, column/cell TM, permanences, segment growth | HTM paper, htmresearch | Core sequence expert, local online learning |
| Apical/top-down tiebreak, active dendrites | htmresearch, htmpapers | Lattice context into experts; context-specific routing; continual learning |
| Location / reference-frame codes, module voting, burst sampling | htmpapers, TBP 2.0 | Role binding, multi-expert consensus, hypothesis growth on surprise |
| Adaptive-threshold spiking, ternary/bitwise coding | SpikingBrain | Sparse activations, event-driven inference, integer counts in training |
| Gated linear/delta memory + sliding window | SpikingBrain, DeltaNet-PC | Long-range associative memory, constant-state streaming |
| Sparse MoE, conversion pipeline | SpikingBrain, SpikingBrain2.0 | Capacity without dense compute; optional way to scale from small LMs |
| Lattice of nodes, online EM with forgetting, hierarchical priors | bayesian-news-model | High-level architecture and Bayesian learning at nodes |
| Forecast ledger, evidence-weighted pooling, tempering, calibration | bayesian-news-model | Selection pressure, honesty, calibrated uncertainty |
| Declared reads/emits, sheaf time contract, rolling-origin evaluation | bayesian-news-model | Contracts between models, no leakage, protocol |
| Local energy-based credit assignment (PC), test-time memory | 2026 PC work | Gradient glue without global BPTT; fast episode memory |
| Sparse episodic memory + consolidation | CALM, sparse memory finetuning, HiCL | One-shot facts, replay to slow weights, less forgetting |

Leave out for now: global dense attention over the full stream, BPTT through the whole lattice, hand-tuned fixed "brain" parameters, any forecast loop reading its own output, energy claims not backed by an op-count or hardware measurement.

---

## 2. Design principles

1. **Structure above, sparse local learning below.** The architecture is a graph of explicit models; the learning inside them is local and sparse; gradients are small glue, not the skeleton.
2. **Modules exchange states, summaries and errors, not hidden activations.** Every edge declares what it reads, what it emits, at what lag; no read after the reader's origin.
3. **Online by default.** Feeding the model is training. No separate frozen phase; refits from scratch are not used for new data.
4. **Sparse codes, sparse experts, sparse spikes.** Every representation has a fixed sparsity budget; every step computes only active paths. Sparsity is measured, not assumed.
5. **Predict before you update, and register the prediction.** Forecasts are write-only; outcomes score them; scores set weights and calibration. Nothing reads its own forecast back as state.
6. **Multiple hypotheses until disambiguated.** Predictions are distributions/sets, not one guess. Uncertainty is represented and calibrated; surprise drives growth and compute.
7. **Allocate on surprise, do not overwrite.** New cells, segments, experts, nodes and memory slots are created when existing structure fails to predict. New structure is cheap; destruction of old structure is rare and evidence-driven.
8. **A link that carries nothing costs nothing.** Input weights are learned with shrinkage/tempering and tested nested against placebos; wiring everything is allowed only with cost-free-noise guards.
9. **State is plain data.** Model state serialises, diffs, replays. Deterministic seeding. No hidden mutable globals.
10. **Register tests before scoring; report losses.** Development folds are rolling, grouped and gapped. A failed gate is diagnosed (approach wrong / bug / sequencing) before anything is dropped or loosened.

---

## 3. Architecture

### 3.1 Overview

```
                      +-------------------------------+
  symbols / events -> |  Encoders: SDR + spike counts | -> codes s_t, values
  sensors / time      +-------------------------------+
                                   |
                                   v
        +-------------------------------------------------------+
        |  Controller / global workspace                         |
        |  routes experts, picks internal sweeps, writes memory, |
        |  grows structure, budgets compute                      |
        +-------------------------------------------------------+
             |               |                    |
             v               v                    v
   +-------------------+  +-------------------+  +----------------------+
   | Expert pool       |  | Expert pool       |  | Episodic SDM         |
   | HTM column (TM)   |  | Compressed memory |  | sparse associative   |
   | + apical context  |  | GLA/delta + SWA   |  | store + replay       |
   | + gradient readout|  | + spiking coding  |  | (fast, one-shot)     |
   +-------------------+  +-------------------+  +----------------------+
             \               /                    /
              v             v                    v
        +-------------------------------------------------------+
        |  Bayesian lattice of nodes [scope, time scale]         |
        |  each node: dynamic model over channels, own past at   |
        |  fast/slow scales, parent context, children summary,   |
        |  lateral neighbours, expert predictions; online EM     |
        |  with forgetting, conjugate priors, calibration,       |
        |  regime/change detection, evidence-weighted blending   |
        +-------------------------------------------------------+
             ^ up: states, counts, surprise, identities, emergent
             | down: lagged context, expectations, uncertainty
             | sideways: neighbour history at lag
        other nodes at coarser/finer scope or scale, neighbours
                                   |
                                   v
        +-------------------------------------------------------+
        |  Readout: calibrated log-space pool across active      |
        |  experts/nodes -> next-symbol/event distribution;      |
        |  write-only forecast ledger -> scored at resolution    |
        +-------------------------------------------------------+
```

### 3.2 Components

**1. Encoders (SDR + spikes).**
Symbols (subword tokens, bytes, PLOVER-style event codes, scalars, dates, positions) map to sparse binary codes, e.g. width 8192-65536 with 40-200 active bits. Learned sparse embeddings or spatial-pooler projections; scalar/date encoders in the HTM style (sliding window of active bits); permutation/union codes for role binding and relative position (location/reference-frame module). Codes are the shared interface between all modules. Decoding uses an online linear/softmax readout or overlap against codes. Encoder outputs also pass through adaptive-threshold spiking when entering spiking modules.

**2. HTM sequence expert (the temporal core of a node).**
Columns `N`, cells per column `M`. Active code bits select columns (with k-WTA lateral inhibition where pooling is needed). Each cell has basal segments over prior active cells and apical segments over top-down context (from the lattice node's state at `t-1`, never its forecast). Predicted cells depolarise; predicted cells in winning columns fire, otherwise the column bursts. Learning is the paper's local rule: reinforce active synapses on segments that predicted the input by `p+`, depress inactive ones by `p-`, slightly decay predicted-but-inactive segments by `p--`; grow new segments/synapses on burst up to per-cell caps, prune weak synapses. Output is a set of predicted cells per active column, decoded to a next-symbol distribution via online readout, plus a burst/surprise scalar. Each node may host several columns with different contexts (experts) selected by sparse overlap.

**3. Compressed memory expert.**
Gated linear-attention or delta-rule state (`S_t = diag(g_t) S_{t-1} + beta_t k_t (v_t - S_{t-1}^T k_t)^T`, read `q_t S_t`) interleaved with a sliding-window local attention branch (SpikingBrain pattern). It carries verbatim/associative recall over long spans in O(1) memory. Trained with local predictive error / truncated gradients or small-scale backprop; this is the main gradient component and is always ablated against the pure HTM path. A calibrated online gate blends it with the HTM expert and lattice predictions by predictive log score.

**4. Episodic sparse memory.**
SDM/CA3-like store of sparse codes plus small payloads (context summary, node states, outcome ids). Write on surprise or controller decision; read by partial cue with threshold/Hamming match, returning hypotheses with scores. Hard locations can be added (growth). Replay of high-surprise traces during idle periods updates slow lattice sufficient statistics and column segments. This is the fast half of a fast/slow memory pair: one-shot facts without touching slow weights everywhere.

**5. Bayesian lattice node.**
One node per `[scope, scale]`. Scope is a region of the context/concept structure: e.g. token position -> word/chunk -> sentence -> document/topic; entity or event kind; or a learned cluster in SDR space. Scale is token-step -> sentence/episode -> document/epoch. Each node is a small dynamic model:

- **Channels.** What it predicts: summary statistics of its scope's stream (for example surprise/burst rate, event-kind counts, next-symbol distribution over a factorised/class code, regime label). A node can have several channels.
- **Inputs.** Own history through fast and slow exponential kernels (`h_s <- d_s h_s + (1-d_s) y`), parent state at lag (context/constraint), children's aggregated state (identities and emergent features), lateral neighbours' history at lag, and its own experts' predictions.
- **Head.** Dynamic generalised linear model in the bnm style: expected rate `lambda_v,c = mu_v,c + sum_{k,s,c'} alpha_{v,c,k,s,c'} h_s(k,c')`, with online EM: the E-step splits each observed count among components in proportion to their contribution; the M-step is the closed-form posterior mean under Gamma priors. Baseline has a local-level discount; excitation statistics use a longer forgetting factor; excitation is projected below criticality in forecasts. For categorical channels use Dirichlet-multinomial / dynamic logistic forms; for binary events, Beta-Binomial. Priors are centred and scale-free, pooled across nodes of the same kind.
- **Blending.** Children's bottom-up prediction and the node's own-level prediction are blended by recent accuracy (discounted predictive log score); each input group/expert gets an evidence-ranked weight with shrinkage and tempering, so a useless group gets weight near zero.
- **Uncertainty and calibration.** Forecasts integrate parameter uncertainty (draws from posteriors, or quadrature); online recalibration corrects interval width and probability spread from resolved outcomes.
- **Change detection.** A CUSUM / Bayesian online changepoint on node residuals raises a regime flag; the node then increases its forgetting locally and signals surprise upward rather than drifting silently. Accumulated gap between opposed aspects (own expectation vs parent/child consistency) is the analogue of bnm's tension/strain.

**6. Controller.**
A lightweight active-inference-style policy over the model's own uncertainty and budget. It sees per-node surprise and predictive uncertainty, per-expert log-score, and compute state. It chooses: the active set of nodes/experts (top-k by sparse overlap and expected information gain); extra internal recurrent sweeps for hard tokens (depth via recurrence, cf. circular predictive coding); whether to write to episodic memory; whether to allocate new cells/segments/experts/nodes (burst growth); and when to run consolidation replay. It does not generate content directly.

**7. Readout and forecasts.** Next-symbol distribution is a calibrated log-linear pool of active expert and node predictions (weights from their discounted log scores), decoded by sampling or top-k search; forecasts for structured channels go to the write-only ledger and are scored when outcomes are known. Generation can keep several continuations alive (HTM multiple predictions / beam), not only a single greedy path.

### 3.3 Node and module contracts

Plain-data shapes, EDN-compatible (the bnm store/schema conventions are the model):

```clojure
;; a node's identity and state (schematic)
{:id      [:scope "topic/ukraine" :scale :sentence]
 :t       1734441600                      ; origin
 :state   {:rates {...} :posterior {...} :regime {...}
           :tension {...} :experts {:scores {...} :weights {...}}}
 :reads   [;; every read recorded with origin; reader refuses origin > :t
           {:from :self :kind :hist-fast :origin ...}
           {:from [:parent ...] :kind :state :origin ...}
           {:from [:child ...] :kind :summary :origin ...}]
 :emits   [:surprise :summary :state]     ; declared outputs
 :known   ...}

;; a module's declaration (coupled-systems style)
{:module :htm-column-7
 :reads  [{:channel :token-sdr :from :encoder}
          {:channel :apical-context :from [:node ...] :lag 1}]
 :emits  [{:channel :next-symbol-logits :unit :nats}
          {:channel :burst :unit :fraction}]
 :params {:p+ 0.1 :p- 0.1 :p-- 0.01 :theta 15 :max-segments 128 ...}}

;; forecast ledger entry: write-only, scored later
{:id [:node ...] :t-issued ... :forecast {...} :confidence {...}
 :weights {...} :per-model {...} :outcome nil}
```

Invariants: forecasts never appear in any `reads`; every read's origin is `<=` the reader's origin; state is serialisable; seeding makes a step deterministic; identities (counts, survival products, probability normalisation) close.

### 3.4 One step

```
on observation x_t:
  1  s_t, spike_counts = encode(x_t)                 # SDR + adaptive-threshold spikes
  2  scope_path = locate(s_t)                        # lattice scopes this observation touches
  3  active = controller.select(s_t, scope_path, uncertainty_budget)
  4  p_t = pool over active {                        # BEFORE any update
         active experts' predictions (TM predicted cells -> readout),
         compressed-memory readout,
         lattice nodes' top-down predictions,
         episodic retrieval hypotheses }
     ledger.issue(p_t, t)                            # write-only, timestamped
  5  surprise = -log p_t(x_t); burst = TM.burst_rate
  6  learn (online):
       columns.learn(s_t, apical = node_state_before_t, predicted = before)
       compressed_memory.update(s_t)                 # local/grad, truncated
       lattice.observe(scope_path, features=[s_t summary, burst, surprise], x_t)
         -> E-step / M-step with forgetting, messages up/down/sideways,
            blend-weight updates, calibration updates
  7  controller:
       if surprise/burst high: allocate cells/segments/experts; write episodic memory
       if uncertainty high: extra internal sweeps / activate more experts
       if idle/consolidation scheduled: replay high-surprise traces to slow state
  8  when outcomes resolve: score ledger entries; update calibration and weights
```

### 3.5 How this differs from an LLM

| | Transformer LLM | Holon |
|---|---|---|
| Compute unit | Dense layers over all tokens; attention over context | Many small models + sparse experts; active paths only |
| Long-range memory | KV cache growing linearly; quadratic training | Compressed recurrent state (constant memory) + local window + sparse episodic memory |
| Learning | Offline global backprop; frozen at deployment | Online local Hebbian + Bayesian updating; every observation trains |
| Adaptation | Fine-tune/LoRA/retrain, forgetting risk | Allocate new cells/segments/experts; local forgetting only on change; replay from sparse memory |
| Representations | Dense vectors | SDRs over columns/cells; sparse spike counts |
| Output | Point distribution from one network | Calibrated pool of module predictions, uncertainty explicit, track record per module |
| Interpretability | Post hoc | Node/expert structure and excitation graph are the model; every read recorded |
| Failure mode | Confident error, drift hidden | Surprise, regime flag, tension gaps surfaced; noise links get zero weight |

### 3.6 Memory and storage: what is stored where (and why not Chroma)

State in Holon falls into a few layers. Only the learned state, the ledger and the episodic entries are persistent, and none of them needs a general-purpose vector database.

| Data | Lifetime | Store | Access |
|---|---|---|---|
| Working state: active/predicted cells, GLA/delta state, decoder buffers, controller state | per step/episode | Jolt arrays in memory; snapshotted at episode/checkpoint boundaries, not written per token | direct |
| Learned model state: lattice nodes, sufficient stats, calibration, blend weights, TM segments/permanences, expert projections, encoders | durable, updated incrementally | SQLite (or single binary file for shipping) behind a `ModelStore`-style protocol | by node/expert id |
| Forecast ledger, outcomes, scores | append-only | SQLite tables/log | by id, time, resolution |
| Episodic sparse memory (SDM) | durable entries + in-process index | SQLite `sdm_entries` blobs / packed file, index rebuilt on load | exact Hamming / overlap retrieval |
| Dense embedding index (optional, only if dense embeddings are added) | derived | `sqlite-vec` extension or USearch via FFI, same SQLite file or sidecar | approximate nearest neighbour |

**Learned state** follows `bayesian-news-model`'s pattern exactly. A model is named *parts* (EDN: config, calibration, pools, pending buffers, track record) plus one row per node/expert holding its identity, links (EDN) and a blob of packed little-endian doubles with a magic header and format version (`bnm.store/encode-node`). The protocol is `read-part`, `read-nodes`, `node-ids`, `write!` (one transaction: replace parts, upsert rows, delete dropped ids); derived values are recomputed from sufficient statistics on load, so rows stay small and restores are bit-exact. Live, this maps onto two SQLite tables (`model_parts`, `model_nodes`) as `newsroom` does for bnm's world model: WAL, one connection, writes serialised under a lock, one atomic transaction per save, incremental writes between bin closes. `file-store` (magic + length-prefixed blocks: parts as EDN, then rows) covers shipping, backups and tests. An append-only observation/event log plus snapshots gives deterministic replay.

**Episodic sparse memory** is not a vector database. Codes are sparse binary vectors (typically 1024-16384 bits, fixed low weight) and retrieval is exact overlap/Hamming search with popcount/XOR: either an inverted bit-posting index (bit -> entry ids, candidates intersected, reranked by overlap) or hard-location SDM counters (address by projection of the code, read by summing counters around the active bits). Both are small C kernels or `jolt.native` regions over long arrays; the payloads and codes live in SQLite (or a packed file) and the in-memory index is derived and rebuilt deterministically on load. Writes happen on surprise/controller decision; utility decay prunes entries; growth adds hard locations. This is native model memory that returns hypotheses into the prediction pool and drives replay, not retrieval-augmented generation bolted onto a frozen model.

**Why not Chroma (or any vector DB as the model store).** Chroma is a dense-embedding store with a Python/Rust server/client model; embedding it in a Jolt binary means another runtime or process, it has no transactional coupling to the model's parts/rows and ledger, it does not do sparse binary SDM retrieval, and it solves retrieval over frozen content rather than continual learning. Dense ANN may eventually be useful for a secondary job (analogy/entity/document retrieval from learned embeddings). If that day comes: `sqlite-vec` is a pure-C SQLite extension (float/int8/1-bit vectors, exact SIMD scans, SQL filters/joins in the same ACID file) and fits medium sets; USearch is an in-process HNSW library with a C API (cosine, Hamming, Jaccard; mmap) for larger approximate indexes. Both are behind a small `VectorIndex` protocol and neither is on the critical path.

**Rule.** The SQLite model store plus the observation log is the source of truth; every index (SDM, inverted bits, optional dense ANN) is derived and rebuildable. Restoring store + config + seed must reproduce the next step bit-for-bit.

### 3.7 Why cell-death tolerance matters

The HTM paper and `htmresearch/projects/sequence_learning` show that killing up to ~40% of cells at random barely hurts high-order sequence prediction; beyond that accuracy drops and then recovers as the network relearns with the remaining cells. The mechanism is SDR redundancy: a context is represented by many active bits/cells and many dendritic segments across cells, so losing some leaves enough overlap to predict, and burst-driven growth allocates replacements.

That makes cell-death tolerance both a capability and a diagnostic for Holon:

- **Representation-health test.** If killing 40% of cells or dropping 40% of an expert pool collapses the model, the sparse distributed claim is hollow: the model has collapsed onto a few critical units or a dense shortcut. The kill curve (accuracy vs fraction removed, random vs most-used units) is reported with every sequence benchmark (T2).
- **Elastic compute and graceful degradation.** It is what allows the controller to retire stale/noisy experts, shrink an expert pool or subsample cells to meet a compute/memory budget, shard nodes across machines, or run under dropped spikes and noisy inputs, with accuracy degrading smoothly instead of breaking. The active-set router already treats experts as optional; cell-death tolerance is the property that makes that safe.
- **Recovery is regrowth, not retraining.** The same allocate-on-burst mechanism that recovers from damage recovers capacity lost to pruning, drift or a persistently failing node: new cells/segments/experts grow and learn locally, with no full retrain. Fault recovery and continual learning share machinery.
- **Event-driven and noisy hardware.** Sparse codes survive bit flips and dropped spikes, which matters on the spiking path where activations are binary/integer events and hardware is not reliable at every cycle.

Limits to state honestly: it is a property of the sparse experts (TM, SDR, SDM), not of the dense gradient projections or lattice heads; test it per component. It is not durability (persistent state still needs SQLite transactions, snapshots and backups) and not protection from semantic forgetting (T7 tests that). Choose SDR width/sparsity, cells per column, segment caps and expert counts against a redundancy target, and report the kill curve next to accuracy.

---

## 4. Learning framework

Three learning rules, separated by a hard boundary at the SDR/spike interface so credit does not have to flow through the whole system.

**Rule 1: local sparse Hebbian learning (HTM experts, encoders, memory).** Single pass, no backprop through time. Permanence updates with `p+ / p- / p--`; segment/synapse growth on burst; k-WTA competition in spatial pooling; online readout weights updated by log-loss gradient on the readout only. Properties: high-order context, multiple predictions, fast adaptation, fault tolerance. Scale by counts of active bits and segments; sparse ops over primitive arrays in native regions, event-driven hardware later.

**Rule 2: compressed-memory learning (the gradient glue).** Linear/delta-rule recurrence and sliding window with small learned projections, trained on local next-step prediction loss with truncated BPTT (or temporal predictive coding / approximate RTRL if we want local rules; test against BPTT). Forward pass produces sparse activations through adaptive-threshold spiking with straight-through/quantised training; inference expands counts to ternary/bitwise spikes. Kept only if ablations show it adds capability over TM alone.

**Rule 3: Bayesian online learning at lattice nodes.**
- Dynamic GLM / Hawkes-like heads with conjugate updates: Gamma-Poisson for counts/rates, Beta-Binomial for binaries, Dirichlet-Multinomial for categoricals. E-step allocates observations to causes; M-step is closed-form posterior mean. Discounting gives forgetting; local-level discount separates baseline from excitation; hierarchical prior pooling lets quiet nodes borrow strength.
- Evidence weighting: each input group, child, expert and model carries a discounting log-score account. Weights are ranked increments over the base, shrunk by a prior and tempered (power < 1 on likelihoods) so noise groups add ~0. Model averaging pools in log-odds / log space, then recalibrates.
- Uncertainty: forecasts draw parameters from their posteriors (or Gauss-Hermite over shared frailty) and are projected below criticality; interval/probability calibration learned online by coverage/sides.
- Change: residual CUSUM / BOCPD sets local regime flags and increases local forgetting; surprise is passed up; identity/consistency gaps between node and parent/children form tension signals.

**Rule 4: controller policies.** Growth (add cells/segments/experts/nodes when surprise persists and capacity allows), memory writes (surprise/uncertainty-triggered), replay schedule, and active-set routing are policies over these signals. Start hand-specified and simple; learn/tune only on development folds, never on test.

**Why not global backprop?** It destroys the streaming/local-learning property, makes modules non-independent, and hides credit. We keep it where it demonstrably buys capability (small projections), and every such component is reported with and without gradients.

**Consolidation.** Episodic sparse memory stores high-surprise traces; replay during idle updates slow sufficient statistics, column segments and readouts. This is a two-system design (fast episodic, slow cortical/Bayesian) inspired by CALM/HiCL and sparse memory finetuning. Replay is budgeted and logged; if replay is disabled, the model should still learn, just more slowly.

**Spiking / compute accounting.** Activation path: `v = W x` → `Vth(v) = k * mean(|v|)` (scaled per group) → integer count `s = sign(v) * floor(|v| / Vth(v))`; inference expansion to ternary or bidirectional bitwise spikes; output `y = Vth * sum_t 2^{t-1} W s_t`. Sparse accumulation skips zeros. Track spike sparsity, active experts, active nodes, dense-equivalent FLOPs, and op-count energy proxy. Test exact dense-vs-event-driven equivalence.

---

## 5. Implementation and training plan

### 5.1 Stack and repository layout

One stack: **Jolt (Clojure on Chez Scheme)** for everything, with C through `jolt.native` regions, `defextern`/`defnative`, and `jolt.ffi` where numeric work or an existing C library needs it. No Python runtime in the loop. The Bayesian half and its streaming discipline already exist in Jolt (`bayesian-news-model`); its `bnm.model`, `bnm.store`, `bnm.lattice`/`bnm.sheaf`, `bnm.calibrate`, `bnm.track` and `augur` are the reference and, where they fit, direct dependencies (`augur` v0.30.0 in bnm). Installed Jolt is 0.8.35; set `:jolt/min-version "0.8.35"` (native regions, `defnative`/`defextern` and the JIT need 0.8.31+).

Three tiers of implementation, with a hard boundary at plain data:

1. **Pure Jolt (default: model, contracts, learning, storage).** Model values, EDN contracts, lattice nodes, online EM, hierarchical priors, evidence weighting, calibration, ledger, store, controller, evaluation harness. Numeric arrays are primitive arrays (`double-array`, `long-array`, `byte-array`) with `^double`/`^long` hints and `set! *unchecked-math* true`, as in `bnm.model` (bnm measures ~1M `log` calls in ~120 ms, enough for lattice and HTM scale). Parallelism via futures, following `bnm.model/in-parallel!`. The store protocol and packed-double row encoding follow `bnm.store`; the live SQLite mapping follows `newsroom`'s `world-model-store`.
2. **Jolt native regions (`jolt.native/native`, `defnative`).** Array numeric loops written in the same language: SDR overlap and popcount, TM segment activation and permanence updates, parameter/segment update ordering, adaptive-threshold spike quantisation, sparse event-driven accumulation, gated linear/delta recurrence steps, SDM addressing and retrieval, readout/MLP kernels. They compile to C and link into `jolt build` binaries; under `jolt run`, tests and the REPL they JIT-compile through MIR, so development exercises the real native path. `defextern` calls C functions from regions.
3. **C libraries via `jolt.ffi` or a small C shim in `native/` (only where it pays).**
   - **BLAS** for batched matrix multiplies in training (and larger inference blocks): Apple Accelerate on macOS, OpenBLAS on Linux, bound through one thin C shim (`native/blas_shim.c`) so the per-platform declarations live in one seam. Per-token small vectors stay in native regions; BLAS handles batch GEMM.
   - **SQLite** through `jolt-lang/db` (system libsqlite3, as `newsroom` and this stack already use) for parts/nodes/ledger/SDM tables. A loadable extension such as `sqlite-vec` can be enabled later through `sqlite3_load_extension` via FFI if a dense index is ever wanted.
   - **Optional scale backend:** a C tensor library behind FFI only when the projection/compressed-memory training outgrows the hand kernels. `ggml` (C, CPU SIMD plus Metal/CUDA backends, the same native core `newsroom` already builds via llama.cpp) is the first candidate; it stays out of the core.
   - Native work follows the usual rules: declare libraries per OS in `:jolt/native` (versioned names first, `:static` archive for shipped binaries), `:blocking` on calls that can wait, `with-alloc`/arenas for foreign memory, check return codes and errno, and test in a built binary as well as under the JIT.
- **Manual gradients, small surface.** The only gradient-trained block is the compressed-memory expert plus encoder/readout projections: linear, RMSNorm, gated linear/delta recurrence, sliding-window attention, cross-entropy. Its backward pass is a handful of kernels, written in native regions/C and gradient-checked against finite differences in tests; AdamW state lives in arrays. If the op set grows into a framework, that is a signal to move that block to the C backend, not to build autograd in Jolt.

```
plexus/
  deps.edn                   ; :deps (jolt-lang/db, augur, ...), :jolt/native, :tasks (test, native, dist)
  src/plexus/
    code/       sdr.clj spatial_pooler.clj encoders.clj
    columns/    temporal_memory.clj apical.clj decoder.clj
    memory/     linear_attention.clj delta_rule.clj sdm.clj
    spiking/    adaptive_threshold.clj coding.clj
    kernels.clj              ; jolt.native regions + defextern declarations
    ffi/        blas.clj sqlite.clj ...    ; thin jolt.ffi / shim bindings
    lattice/    node.clj sheaf.clj em.clj calibrate.clj ledger.clj
    controller/ routing.clj growth.clj policy.clj
    model.clj pool.clj step.clj generate.clj
    store/      protocol.clj sqlite.clj file.clj sdm_store.clj
    eval/       metrics.clj harness.clj protocols.clj
  native/                    ; own C shims/kernels (blas_shim.c, sparse kernels); build products gitignored
  test/plexus/...            ; clojure.test + table/property checks + gradient checks
  bench/                     ; synthetic/ lm/ lattice/ continual/ longctx/ + run manifests
  resources/
```

Tests run with `jolt -M:test` through a plain `clojure.test` runner (as in bnm). Fast CI: unit + invariants + native smoke on every change. Nightly: benchmark smoke with fixed seeds. Every run records config, seed, data hash and code hash. `:tasks` provides `test`, `native` (build C shims), and `dist` (`jolt build` with static libs).

### 5.2 Phases and exit gates

Estimates are rough agent-weeks; gates are what allow moving on.

**Phase 0 - Spec, harness, protocol, Jolt skeleton (1 week).**
Node/module contracts; state schemas; `deps.edn` skeleton (`jolt-lang/db`, `augur`, native task), `jolt.native` smoke region and built-binary check, `ModelStore`-style store protocol (memory + SQLite + file) against the bnm pattern; synthetic data generators (high-order noisy sequences, branching sequences, coupled multi-channel Hawkes world with hierarchy/changepoints); metric library (accuracy, NLL/bits-per-byte, Brier, CRPS, ECE, spike sparsity, active params, FLOPs/op proxy); seed/replay harness; registered-test mechanism (freeze config and gates before scoring). Exit: a toy dummy module passes the full harness; determinism, store round-trip and anti-leak tests exist.

**Phase 1 - Sparse sequence core in Jolt (2-3 weeks).**
Encoders (token/byte/scalar/date), spatial pooler, TM with distal/apical segments, segment allocation/pruning, multi-prediction decoder, online readout, burst/surprise output. Native regions for overlap/segment/kernel loops; everything else plain Jolt. Benchmarks: paper's high-order noisy sequences, branching sequences, Reber grammar, sequence-change recovery, cell-death fault tolerance, NYC taxi / NAB. Exit gates: high-order online learning matches the paper/LSTM within budget; branching top-k keeps all continuations until disambiguation; recovery and 40%-cell-death tolerance reproduce; all unit/invariant tests pass.

**Phase 2 - Hybrid spiking sequence module (4-6 weeks).**
Adaptive-threshold spiking + ternary/bitwise coding in native regions; dense-vs-sparse equivalence; gated linear/delta memory + sliding window with hand-written forward and backward kernels (gradient-checked, BLAS for batch matmuls); blending gate between TM and memory (by online log score); optional sparse MoE FFN. Train small LMs (CPU-first, 1-10M active params; larger only if the C backend lands) on TinyStories / WikiText-103 / enwik8 (byte and BPE) with matched Transformer/LSTM/Mamba baselines. Exit: within an agreed gap of matched baseline bpb on short context while strictly online, spike sparsity >= 70% with small accuracy loss, constant-state memory and near-linear throughput; ablations show what each piece contributes. If pure local learning underfits, quantify the gradient glue needed and keep it explicit.

**Phase 3 - Bayesian lattice of interacting nodes in Jolt (3-4 weeks).**
Implement node contract on top of the bnm patterns and `augur`: state, reads/emits, online EM with forgetting, fast/slow kernels, hierarchy priors/pooling, bottom-up/top-down/lateral messages, identity + emergent composition, evidence-ranked blending with tempering, calibration, forecast ledger and SQLite store. Test on synthetic coupled world: full vs flat/no-top-down/no-lateral/no-hierarchy; planted excitation graph recovery; noise-group cost; changepoint response; prior predictive checks. Exit: positive skill vs climatology/persistence on synthetic; calibration holds; noise group cost <= 0.0003 Brier; planted link recovered and placebo link zeroed; no-leak tests pass.

**Phase 4 - Unified model and controller (4-6 weeks).**
Wire sequence experts into nodes; feed SDR summaries/burst/surprise as node observations; feed node state back as apical context. Controller: active-set routing, extra internal sweeps for uncertain tokens, surprise-triggered growth, episodic SDM write/read and replay. Build a streaming LM/lattice task: documents or token streams with derived scopes (word/sentence/document/topic; entities/events when structured input exists). Run capability suite (section 6). Exit: end-to-end streaming model passes calibration, continual-learning, long-context and composition gates; ablations show the lattice/expert/controller each contribute; one full run reproducible from seed.

**Phase 5 - Scale and integration (optional, open-ended).**
Sparse MoE scaling; C backend (`ggml` or custom kernels) for projection-heavy training if needed; optional Transformer-to-Holon conversion/distillation of encoder/projection layers (SpikingBrain-style) at 100M-1B; integrate with `bayesian-news-model`/`newsroom` as an online backend (event coding + narrative modelling), or as a standalone streaming binary. Write up scaling curves, failure cases and negative results.

**Minimal vertical slice (do first inside Phases 1-3):** a character-level stream, one TM expert, one compressed-memory expert, two lattice levels (character/word scope), calibrated pool, run on a tiny synthetic stream and TinyStories. It forces every interface to exist early, even if every component is crude.

### 5.3 Data and baselines

- **Synthetic:** paper's high-order noisy sequences; branching sequence generator with known continuation sets; coupled multi-channel Hawkes with hierarchy, lags and regime changes; sequence-rule-switch and cell-death streams; parity/Dyck/Reber.
- **Time series:** NYC taxi (paper), NAB anomaly detection, synthetic event streams matching bnm's PLOVER/Hawkes schema.
- **Language:** TinyStories, WikiText-103, enwik8/bytes, BabyLM Strict-Small (data-constrained), small BPE vocabulary; later larger corpora only for scale phase.
- **Structured/event:** bnm-compatible event streams (existing data if available, otherwise synthetic) for lattice backtests; optional newsroom-coded events.
- **Baselines:** n-gram/online Markov, LSTM, GRU, small Transformer, Mamba/S4-style SSM, EWC/LoRA/replay for continual learning, temperature-scaled/ensemble calibration baselines, climatology/persistence/last-12-months for forecasts. Matched parameter and matched active-FLOPs comparisons; report both.

### 5.4 Effort and compute

CPU-first. Phases 0-4 are designed to run on a single workstation: pure Jolt for model, lattice and storage, native regions for array loops, BLAS for batch matmuls, 1-10M active params on character/small-BPE language modelling. A GPU is optional and only enters through a C backend in Phase 5. Building the gradient kernels by hand in Jolt/C adds time over a Python stack: total to a defensible small-scale result is roughly 4-5 months, with the gates above as decision points.

---

## 6. Capability tests

Initial gates below are proposals to freeze and calibrate after baselines exist; register before scoring any test years/data, report failures.

### 6.1 Evaluation protocol

- Streaming/online: one pass through data where that is the claim; no future access; fixed seed; >= 5 seeds where stochastic, report mean and CI.
- Rolling-origin for forecasts: fold grouped by time and episode, gap >= label window; separate "development" folds from final test; forward ledger for claims.
- Ablations for every contribution; nested tests for every added input/link; placebo tests for learned links.
- No random 80/20 splits for time series; any held-out split labelled development.

### 6.2 Capability matrix

| # | Capability | Protocol / test | Metrics | Initial gate |
|---|---|---|---|---|
| T1 | High-order online sequence prediction | Paper generators: 6th/7th-order sequences with 1, 2 and 4 endings (orders up to 100); htmresearch noisy stream (max average 50%); branching prefixes | accuracy / NLL vs elements seen; top-k continuation recall | single-ending: perfect accuracy in one pass with fewer samples than online LSTM (paper result); multi-ending: perfect top-K for K=2 and K=4; branching: all continuations in prediction set until disambiguated |
| T2 | Non-stationarity and fault tolerance | Switch sequence rules mid-stream; kill 10/20/40/60% cells mid-training | recovery steps; drop and recovery | recovery to >= 90% of pre-change accuracy within 500 elements; <= 10% drop at 40% cell death then recovery |
| T3 | Grammar / algorithmic | Reber grammar (500 sequences), Dyck, parity | accuracy, sample complexity | Reber >= 98%; Dyck and parity test with hybrid memory: pass or document boundary |
| T4 | Ambiguity calibration | Prefixes with k possible continuations, then disambiguation | predictive entropy vs log k, ECE, top-k mass | ECE <= 0.03; entropy tracks branching within 5% |
| T5 | Language modelling | TinyStories, WikiText-103, enwik8 byte/BPE at 1-10M active params CPU-first (larger optional) | bits-per-byte / perplexity; online learning curve | within agreed gap (start: <= 10% bpb) of matched Transformer/Mamba baseline; strictly online; gap diagnosed if missed |
| T6 | Long-context memory | Passkey/associative recall, copy/delay tasks, probe at 4k-64k+ | recall vs distance; memory; TTFT/tokens/s | recall >= 90% at 32k trained at 4k (extrapolation); constant recurrent state, linear time scaling |
| T7 | Continual learning | Domain/task streams (text domains, permuted/symbolic tasks) | forgetting (max drop earlier), forward transfer, new-task accuracy | <= 5% relative forgetting at matched new-task accuracy vs naive finetune; symbolic tasks near zero; beats EWC/LoRA baseline at matched budget |
| T8 | Calibration and uncertainty | Next-symbol and event forecasts; predictive intervals | ECE, Brier, NLL, CRPS, coverage, reliability curves | token ECE <= 0.02 after online recalibration; interval coverage within nominal +/- 5%; positive Brier skill vs climatology/persistence |
| T9 | Interacting-model lattice | Synthetic coupled Hawkes with hierarchy/changepoints; real bnm-style event backtest | Brier skill; link recovery; noise-link cost; ablation deltas | positive skill; full > flat/no-top-down/no-lateral with non-overlapping CIs on planted structure; noise group cost <= 0.0003 Brier; placebo link ~0 |
| T10 | Compositional / systematic generalisation | SCAN-like length split, Dyck depth split, relational/grid-cell tasks | OOD accuracy vs length/depth | beats matched LSTM/Transformer on OOD length/depth; report failures |
| T11 | Efficiency / sparsity | All above runs; dense-vs-spike equivalence | spike sparsity, active-parameter fraction, FLOPs and op-count proxy, throughput | spike sparsity >= 70% with <= 1% metric loss; active experts <= 20%; exact equivalence; linear scaling |
| T12 | Streaming deployment | Distribution shift across documents/time; no refit | track pre/post-shift accuracy, surprise curves, recalibration | adapts without full refit; recovers within shift budget; no catastrophic drop on old domains |

### 6.3 Invariant and unit tests

- **Determinism/replay:** same seed + data => identical trace; snapshot -> restore -> continue matches uninterrupted run; forecast ledger replay reproduces scores.
- **Causality/no-leak:** mutating future data does not change any state or issued forecast before that time; reader refuses future origin; forecast-ledger tamper cannot change state unless outcomes are resolved.
- **Write-only forecasts:** removing ledger from state does not change next-step predictions; only resolution/outcome scoring changes weights.
- **Composition identities:** child counts sum to parent; survival-chain composition; rates add; probability distributions normalise; prior-predictive check: prior mean equals typical rate before data.
- **Criticality/stability:** branching ratio capped; forecast growth bounded; numeric bounds on rates/weights; no NaN on extreme inputs.
- **SDR properties:** fixed sparsity; similarity/overlap monotone for scalar encoders; decode round-trip; union/permutation binding tests.
- **TM learning:** only previously predictive segments are reinforced; segment/synapse caps respected; pruning preserves capacity; burst triggers growth.
- **Spiking equivalence:** dense vs ternary vs bitwise spike accumulation match exactly (integer) or within tolerance; measured sparsity matches counts.
- **Online EM correctness:** on stationary synthetic data converges to batch EM fixed point; after changepoint with forgetting recovers; noise-group weight shrinks to zero.
- **Calibration:** synthetic calibrated forecasts stay calibrated; recalibration fixes deliberate overconfidence; scores computed to reference values.
- **Serialisation/state:** all module states round-trip bit-exactly through memory, SQLite and file stores; partial saves write only what changed; a failed write rolls back atomically; schema versioned; derived values recompute identically after load.
- **SDM/episodic store:** index rebuilt from stored codes equals the in-memory index; retrieval via postings and via hard locations agree on the same reference sets; decay/prune rules preserve deterministic replay.
- **Gradient glue:** each backward kernel matches finite differences within tolerance on small shapes; a fixed-seed training step on the native path matches a pure-Jolt reference.
- **Native regions / FFI:** JIT and `jolt build` binary produce identical outputs; array bounds/short-array errors raise as specified; C shims tested in the built binary (static link path) with no GC stalls on blocking calls.

### 6.4 Anti-leak and honesty checks

- Every experiment file records code hash, data hash, seed, config; frozen tests listed before results.
- Leakage probes (shifted-future, shuffled labels, future features) must produce chance performance.
- Report ablations and negative results; a worse score is investigated (bug / sequencing / approach wrong) before a component is accepted or dropped.
- Energy claims only from measured op counts / hardware, never from sparsity alone.

---

## 7. Risks, open questions, falsifiable bets

1. **Language quality gap.** Local learning may not match dense gradient training on raw text. Mitigation: hybrid gradient glue (compressed memory, readouts, encoders), conversion/distillation, and evaluate on streaming/structured domains where the architecture's advantages are real. Bet: hybrid reaches within ~10% bpb of matched small baselines while strictly online and calibrated; if not, increase the documented gradient fraction or narrow scope.
2. **Do interacting models actually help?** bnm's own trials found links between kinds often did not beat the base, and noise groups cost unless tempered. Bet: with cost-free-noise weighting and nested/placebo tests, planted hierarchy and excitation give real gains on synthetic and event streams; flat baseline is a hard benchmark.
3. **Scale of SDR decoding.** Predicting over a large vocabulary as SDRs is expensive. Mitigation: factorised/hierarchical codes (word -> subword/character levels are separate lattice scopes), sparse top-k readout, small gradient-trained projection head.
4. **Spiking gains on GPUs.** Event-driven energy advantages need asynchronous hardware; on GPUs the benefit is sparsity/integer ops. Report op-count proxy and keep bitwise equivalence so future hardware can exploit it.
5. **Catastrophic interference across modules.** Growth and sparse allocation help, but expert pools can bloat; need capacity caps, pruning/merge tests, and forgetting metrics.
6. **Evaluation cost and overfitting to benchmarks.** Keep a hard benchmark (TinyStories/WikiText/BabyLM + bnm-style forward ledger + synthetic generators with hidden seeds) and register gates in advance.
7. **Complexity.** Many moving parts; the vertical slice and phase gates exist to kill or keep pieces on evidence. If a component (e.g. apical feedback, episodic memory, controller sweeps) does not earn its complexity in ablations, drop it.
8. **Jolt-only stack has no autograd or GPU ecosystem.** Mitigation: local learning is the core (no gradients needed for TM/SP/lattice/SDM); gradient work is confined to the compressed-memory block with hand-written, gradient-checked kernels and BLAS; native regions handle array loops; a C backend (ggml or custom) is the escape hatch for scale. If gradient training becomes the dominant cost or capability gap, that is evidence against the local-first bet or a signal to move that block to C, not to reintroduce Python.
9. **Storage mistakes.** Vector DBs or an in-memory index as source of truth would break replay and coupling to learning. Rule: SQLite/file model store + observation log are the truth; every index is derived, versioned and rebuildable; ledger is append-only; test partial saves, rollback and bit-exact restore.

Open questions to answer early: Does TM + compressed memory beat either alone on real text? How much gradient training do the projections need? What is the right scope hierarchy for text without a parser? Can the lattice learn scopes online (clustering SDRs) or should the first version use fixed derived scopes (sentence/document/topic)? How should surprise be routed up without double counting? What is the smallest demo that shows calibration + continual learning + long context together?

---

## 8. Sources

Local:

- HTM paper: Cui, Ahmad, Hawkins (2016), *Neural Computation* 28(11):2474-2504, doi:10.1162/NECO_a_00893 (`neco_a_00893.pdf`).
- `htmresearch/`: `htmresearch/algorithms/apical_tiebreak_temporal_memory.py`, `projects/feedback`, `projects/sequence_learning`, `projects/continual_learning`, `projects/location_layer`, `projects/relational_memory`; README.
- `htmpapers/`: reproducing code for "Why Neurons Have Thousands of Synapses" (2016), "The HTM Spatial Pooler" (2017), "Locations in the Neocortex" (2019), "How Can We Be So Dense?" (2019), "Going Beyond the Point Neuron" (2021), "Avoiding Catastrophe" (2022), "A Theory of How Columns in the Neocortex Enable Learning the Structure of the World" (2017).
- `htmresearch-core/`, `nupic.core-legacy/`, `nupic.research.core/`: legacy C++/Python HTM cores.
- `SpikingBrain-7B/`: README; `SpikingBrain_Report_Eng.pdf` (arXiv:2509.05276); `hf_7B_model/{gla_attention,window_attention,modeling_gla_swa,configuration_gla_swa}.py`; `W8ASpike/{quant_linear,activations,Int2Spike}`; `run_model/`.
- `bayesian-news-model/`: README, DESIGN.md, docs/PRINCIPLES.md, docs/LATTICE.md, docs/RECURSIVE.md, docs/COUPLED-SYSTEMS.md, docs/PLAN.md, docs/RESEARCH.md, src/bnm/model.clj, src/bnm/store.clj.
- `../newsroom/src/newsroom/store.clj`: `world-model-store`, bnm's `ModelStore` over SQLite tables (`world_parts`, `world_nodes`), one atomic write per save; `deps.edn` shows `jolt-lang/db` over system libsqlite3.
- Jolt: `jolt.ffi` (C bindings, `:jolt/native` declarations, `:blocking`, arenas, static archives for `jolt build`), `jolt.native` regions + `defextern`/`defnative` (C-compiled array loops, JIT in dev/test, linked in binaries); docs at https://jolt-lang.net/docs/ (native-interop, api/ffi, native-regions, tools-deps) and `jolt -e '(System/getProperty "jolt.version")'` -> 0.8.35 locally.

Online (2025-2026; preprints unless noted):

- Jolt docs: https://jolt-lang.net/docs/ ; https://jolt-lang.net/llms.txt
- sqlite-vec (pure-C SQLite vector extension, exact SIMD scans, 1-bit binary vectors): https://github.com/asg017/sqlite-vec
- USearch (in-process HNSW library with C API, Hamming/Jaccard/cosine, mmap): https://github.com/unum-cloud/USearch

- SpikingBrain2.0: https://arxiv.org/abs/2604.22575 (2026); repo https://github.com/BICLab/SpikingBrain2.0
- Thousand Brains Project FAQ / docs: https://docs.thousandbrains.org/docs/faq-thousand-brains-project ; Two Year Report 2024-26 (2026); Hawkins, Leadholm, Clay, "The Thousand Brains Theory 2.0", https://arxiv.org/abs/2507.05888
- Circular predictive coding: https://arxiv.org/abs/2611.27610 (2026)
- ePC: https://proceedings.mlr.press/v306/goemaere26a.html (2026)
- Temporal PC with approximate RTRL: https://arxiv.org/abs/2602.18131 (2026)
- DeltaNet-PC: https://doi.org/10.48550/arxiv.2610.15185 (2026)
- Harmonic: https://doi.org/10.5281/zenodo.20412249 (2026, preprint)
- LPC-SM: https://arxiv.org/abs/2604.03263 (2026)
- NeuronSpark: https://arxiv.org/abs/2603.16148 (2026)
- URCHIN: https://arxiv.org/abs/2609.13899 (2026)
- TTFS at most one spike: https://arxiv.org/abs/2609.05151 (2026)
- SpikeOPD: https://arxiv.org/abs/2608.27857 (2026)
- BiSpikCLM: https://arxiv.org/abs/2605.13859 (2026)
- SpikingLM: https://proceedings.mlr.press/v306/liang26ae.html (2026)
- SpikeLLM: https://proceedings.iclr.cc/paper_files/paper/2025/hash/510e7d39fce008a3e31de54b8f5be9ac-Abstract-Conference.html (ICLR 2025)
- CALM: https://www.mdpi.com/2227-7080/13/12/587 (Technologies 2025)
- Sparse memory finetuning: https://arxiv.org/abs/2510.15103 (2025)
- HiCL: https://doi.org/10.48550/arxiv.2508.16651 (2025)
- Columnar SNNs for continual learning: https://arxiv.org/abs/2506.17169 (2025)
- SERENA: https://proceedings.mlr.press/v330/yildirim26a.html (2025)
