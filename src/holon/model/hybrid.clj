(ns holon.model.hybrid
  "A small end-to-end hybrid sequence predictor wiring three of Holon's
  pieces together:

  - temporal-memory expert (`holon.columns.temporal-memory` + `holon.readout`):
    sparse context memory learned online by the local Hebbian rule; predicts
    the next symbol from its predicted cells through the online softmax
    readout.
  - compressed-memory expert (`holon.memory.delta`): a fixed-size delta-rule
    transition memory keyed by the previous symbol's one-hot vector, read as a
    distribution by a tempered softmax.
  - pool (`holon.experts.blend`): evidence-weighted mixture of the experts'
    next-symbol distributions, updated by tempered discounted log score; the
    mixture (issued before seeing the symbol) is scored by log loss.
  - optional `:gla` (a pretrained `holon.memory.gla` model) as a third,
    gradient-trained expert; the pool weights it online alongside the two
    local experts.
  - optional `:controller`: active-set routing; each step experts are scored
    by pool weight, predictive uncertainty and cost, and only the selected
    experts contribute to the issued mixture (mean active experts is
    reported), while the pool still tracks all experts' evidence. With
    controller `:routing-mode :shared-top1`, expert 0 (or :shared-id) is the
    always-active shared expert and one top-1 specialist is routed alongside
    it; hybrid info and run/evaluate metrics report shared/specialist
    activity.

  This is the hybrid sequence-model vertical slice: no global backprop through
  the whole system, each expert learns locally and the pool decides how much
  to trust each by track record."
  (:require [holon.columns.metrics :as metrics]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.controller :as ctl]
            [holon.experts.blend :as blend]
            [holon.features.providers :as providers]
            [holon.lattice.calibrate :as cal]
            [holon.memory.delta :as delta]
            [holon.memory.gla :as gla]
            [holon.numeric :as numeric]
            [holon.readout :as ro]
            [holon.rng :as rng]
            [holon.sdr :as sdr]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(def ^:private eps 1e-300)

(defn- onehot ^doubles [^long V ^long c]
  (let [a (double-array V)] (aset a c 1.0) a))

(defn- uniform ^doubles [^long V]
  (let [a (double-array V) u (/ 1.0 (double V))]
    (dotimes [i V] (aset a i u))
    a))

(defn- softmax ^doubles [^doubles z]
  (numeric/softmax-region (long (alength z)) z))

(defn- argmax-region ^long [^long n ^doubles p]
  (native ^{:specialize [n] :max-variants 16} [^long n ^doubles p]
    (loop [i 0 bi 0 bv (- 1.7976931348623157E308)]
      (if (< i n)
        (let [v (aget p i)]
          (if (> v bv)
            (recur (inc i) i v)
            (recur (inc i) bi bv)))
        bi))))

(defn- argmax ^long [^doubles p]
  (argmax-region (long (alength p)) p))

(defn- norm-entropy-region ^double [^long n ^doubles p]
  (native ^{:specialize [n] :max-variants 16} [^long n ^doubles p]
    (let [e (loop [i 0 s 0.0]
              (if (< i n)
                (let [pi (aget p i)]
                  (recur (inc i)
                         (if (> pi 1e-12)
                           (- s (* pi (Math/log pi)))
                           s)))
                s))]
      (if (<= n 1)
        0.0
        (let [v (/ e (Math/log (double n)))]
          (if (< v 0.0)
            0.0
            (if (> v 1.0) 1.0 v)))))))

(defn- norm-entropy ^double [^doubles p]
  (norm-entropy-region (long (alength p)) p))

(defn- selected-mix-region ^doubles
  [^long m ^long V ^doubles w ^doubles stack ^longs ids ^double total]
  (native ^{:specialize [V] :max-variants 16}
          [^long m ^long V ^doubles w ^doubles stack ^longs ids ^double total]
    (let [out (double-array V)]
      (dotimes [k m]
        (let [i (aget ids k)
              wi (/ (aget w i) total)
              base (* k V)]
          (dotimes [c V]
            (aset out c (+ (aget out c) (* wi (aget stack (+ base c))))))))
      out)))

(defn- selected-mix
  "Weighted mixture of the selected expert distributions using pool weights
  renormalised over the selection."
  [^doubles w expert-probs selected ^long V]
  (let [selected (vec selected)
        total (reduce (fn [acc id]
                        (+ acc (aget w (long id))))
                      0.0 selected)]
    (if (<= total 1e-12)
      (let [out (double-array V) u (/ 1.0 (double V))]
        (dotimes [c V] (aset out c u))
        out)
      (let [m (count selected)
            ids (long-array m)
            stack (double-array (* m V))]
        (loop [ks (seq selected) k 0]
          (when ks
            (let [i (long (first ks))]
              (aset ids k i)
              (System/arraycopy ^doubles (nth expert-probs i) 0 stack (* k V) V)
              (recur (next ks) (inc k)))))
        (selected-mix-region (long m) V w stack ids (double total))))))

(defn- max-prob-region ^double [^long n ^doubles p]
  (native ^{:specialize [n] :max-variants 16} [^long n ^doubles p]
    (loop [i 0 m 0.0]
      (if (< i n)
        (let [v (aget p i)]
          (recur (inc i)
                 (if (not= v v) v (if (> v m) v m))))
        m))))

(defn- max-prob ^double [^doubles p]
  (max-prob-region (long (alength p)) p))

(defn- apply-temperature-region ^doubles
  [^long n ^doubles p ^double beta]
  (native ^{:specialize [n] :max-variants 16}
          [^long n ^doubles p ^double beta]
    (let [out (double-array n)
          inv (/ 1.0 beta)
          total (loop [i 0 s 0.0]
                  (if (< i n)
                    (let [pi (aget p i)
                          base (if (not= pi pi)
                                 pi
                                 (if (> pi 1e-300) pi 1e-300))
                          v (Math/pow base inv)]
                      (aset out i v)
                      (recur (inc i) (+ s v)))
                    s))]
      (dotimes [i n] (aset out i (/ (aget out i) total)))
      out)))

(defn- apply-temperature
  "Temperature-scale a probability distribution: p^(1/beta), renormalized.
  beta > 1 flattens (raises entropy); beta < 1 sharpens."
  ^doubles [^doubles p ^double beta]
  (let [n (alength p)]
    (if (< (Math/abs (- beta 1.0)) 1e-9)
      p
      (apply-temperature-region (long n) p (double beta)))))

(defn- recalibrate-scale-region ^doubles
  [^long n ^doubles p ^long top ^double q-top ^double scale]
  (native ^{:specialize [n] :max-variants 16}
          [^long n ^doubles p ^long top ^double q-top ^double scale]
    (let [out (double-array n)]
      (dotimes [i n]
        (if (= i top)
          (aset out i q-top)
          (aset out i (* (aget p i) scale))))
      out)))

(defn- recalibrate-mix-region ^doubles
  [^long n ^doubles p ^double lam ^double uniform]
  (native ^{:specialize [n] :max-variants 16}
          [^long n ^doubles p ^double lam ^double uniform]
    (let [out (double-array n)]
      (dotimes [i n]
        (aset out i (+ (* (- 1.0 lam) (aget p i)) (* lam uniform))))
      out)))

(defn- recalibrate-top
  "Rank-preserving recalibration to top probability `q-top`. Sharpening
  keeps non-top ratios; flattening mixes with the uniform distribution, so
  the full ordering and argmax never change. q-top is clamped above 1/n."
  ^doubles [^doubles p ^double q-top]
  (let [n (alength p)
        top (argmax p)
        p-top (aget p top)
        rest-mass (- 1.0 p-top)
        uniform (/ 1.0 (double n))
        min-q (if (> n 1) (+ uniform 1e-12) 1.0)
        q-top (Math/min (- 1.0 1e-9) (Math/max min-q (double q-top)))]
    (cond
      (or (<= n 1) (<= rest-mass 1e-12)
          (<= (Math/abs (- q-top p-top)) 1e-12))
      p

      (> q-top p-top)
      (let [scale (/ (- 1.0 q-top) rest-mass)]
        (recalibrate-scale-region (long n) p (long top) q-top scale))

      :else
      (let [denom (- p-top uniform)]
        (if (<= denom 1e-15)
          p
          (let [lam (/ (- p-top q-top) denom)]
            (recalibrate-mix-region (long n) p lam uniform)))))))

(def default-pool-discount 0.995)
(def default-pool-temper 1.0)
(def default-apical-input-size 0)
(def default-apical-source :prev-symbol)

(def ^:private apical-sources #{:prev-symbol :prev-prev-symbol :prev-context})

(defn- project-apical ^longs [raw ^long size]
  (if (or (nil? raw) (<= size 0))
    (long-array 0)
    (let [^longs a (if (instance? (Class/forName "[J") raw) raw (sdr/sdr raw))
          n (alength a)]
      (if (and (pos? n) (>= (aget a 0) 0) (< (aget a (dec n)) size))
        a
        (sdr/sdr (mapv (fn [i] (mod (aget a (long i)) size)) (range n)))))))

(defn apical-input-sdr
  "The apical context SDR supplied to TM at a step, derived strictly from
  state before the current token. `:apical-source` controls the default:
  :prev-symbol uses the previous token's symbol SDR; :prev-prev-symbol uses
  the token before that; :prev-context unions the last two context symbols.
  Bits are folded mod :apical-input-size when the configured space is smaller
  than the symbol SDR universe. Returns an empty SDR for the first token."
  [{:keys [symbols ^long apical-input-size apical-source]} prev ctx
   {:keys [apical-sdr]}]
  (let [size (long (or apical-input-size default-apical-input-size))]
    (if (<= size 0)
      (long-array 0)
      (let [raw (if (some? apical-sdr)
                  apical-sdr
                  (case (or apical-source default-apical-source)
                    :prev-symbol (when (some? prev)
                                   (nth symbols (long prev)))
                    :prev-prev-symbol (let [n (count ctx)]
                                        (when (>= n 2)
                                          (nth symbols (long (nth ctx (- n 2))))))
                    :prev-context (let [n (count ctx)]
                                    (when (pos? n)
                                      (let [take-n (min 2 n)
                                            start (- n take-n)]
                                        (sdr/sdr (mapcat (fn [i]
                                                           (vec (nth symbols (long (nth ctx i)))))
                                                         (range start n))))))
                    (throw (ex-info "unknown apical-source"
                                    {:apical-source apical-source}))))]
        (project-apical raw size)))))

(defn pool-options
  "Resolve blend/make-pool options from hybrid options. :pool-discount
  defaults to 0.995 and :pool-temper to 1.0 (see docs/UNIFIED-RESULTS.md for
  the temper sweep; untempered weighting had lower mixture loss and faster
  noise-expert decay in the paired-seed runs)."
  [{:keys [pool-discount pool-temper]}]
  {:discount (double (if (some? pool-discount) pool-discount default-pool-discount))
   :temper (double (if (some? pool-temper) pool-temper default-pool-temper))})

(defn make-hybrid
  "Create a hybrid predictor. Options: :vocab :column-count :sym-width
  :cells-per-column :seed :temp (delta readout temperature) :readout-lr
  :delta-beta :calibrator (optional online confidence calibrator) :gla
  :controller :burst-temperature? :pool-temper and :pool-discount (blend pool
  update options, defaults 1.0 and 0.995). Optional :spatial-pooler map of
  holon.columns.spatial-pooler params projects each token's base symbol SDR
  through a learned proximal k-WTA pooler before the TM; default nil keeps
  the existing random-SDR paths bit-identical. When :spatial-pooler is set,
  choose :activation-level so column-count * activation-level reaches the TM
  activation threshold (6 here), e.g. 64 columns at 0.2 or 128 at 0.1; the
  comportex default 0.02 gives too few active columns at small widths.
  Optional :feature-providers is a sequence of holon.features.providers maps;
  default nil/off. Provider bits are merged into apical input when
  :apical-input-size > 0 and reported in step info."
  [{:keys [vocab column-count sym-width cells-per-column seed temp readout-lr delta-beta gla controller calibrator burst-temperature? pool-temper pool-discount apical-input-size apical-source spatial-pooler feature-providers]
    :or {vocab 6 column-count 128 sym-width 12 cells-per-column 8 seed 61
         temp 4.0 readout-lr 0.15 delta-beta 0.8}}]
  (let [V (long vocab)
        n (long column-count)
        w (long sym-width)
        cpc (long cells-per-column)
        fps (providers/validate-providers feature-providers)
        apo (long (or apical-input-size default-apical-input-size))
        source (or apical-source default-apical-source)
        _ (when (< apo 0)
            (throw (ex-info "apical-input-size must be non-negative"
                            {:apical-input-size apo})))
        _ (when-not (contains? apical-sources source)
            (throw (ex-info "unknown apical-source"
                            {:apical-source source :allowed apical-sources})))
        r (rng/make-rng seed)
        symbols (mapv (fn [_] (sdr/sdr (rng/sample-indices r n w))) (range V))
        ;; apical input is supplied by earlier tokens only; when enabled, the
        ;; reduced basal threshold lets active apical context rescue partial
        ;; basal segments during inference
        mat (if (pos? apo) 4 6)
        rbt (if (pos? apo) 4 6)
        sp-state (when (some? spatial-pooler)
                   (let [opts (merge {:column-dimensions [n]
                                      :input-size n
                                      :random-seed seed}
                                     spatial-pooler)
                         p (sp/make-sp opts)]
                     (when-not (= n (:n-columns p))
                       (throw (ex-info "spatial-pooler column count must equal :column-count"
                                       {:expected n :got (:n-columns p)})))
                     (when (< (long (:n-inputs p)) n)
                       (throw (ex-info "spatial-pooler :input-size must be >= :column-count"
                                       {:column-count n :input-size (:n-inputs p)})))
                     p))
        tm-model (tm/sequence-memory
                  {:column-count n :cells-per-column cpc
                   :min-threshold mat :activation-threshold 6
                   :apical-min-threshold mat :apical-activation-threshold 6
                   :reduced-basal-threshold rbt
                   :sample-size 8 :initial-permanence 0.5 :connected-permanence 0.6
                   :permanence-increment 0.1 :permanence-decrement 0.02
                   :seed (inc (long seed)) :apical-input-size apo})]
    (cond-> {:vocab V
     :symbols symbols
     :tm tm-model
     :readout (ro/make-readout V (* n cpc))
     :delta (delta/make-delta-memory V V)
     :gla gla
     :gla-state (when gla (gla/init-stream-state gla))
     :controller controller
     :calibrator calibrator
     :burst-temperature? (boolean burst-temperature?)
     :apical-input-size apo
     :apical-source source
     :n-experts (if gla 3 2)
     :pool (blend/make-pool (if gla 3 2)
                            (pool-options {:pool-discount pool-discount
                                           :pool-temper pool-temper}))
     :temp (double temp)
     :readout-lr (double readout-lr)
     :delta-beta (double delta-beta)
     :spatial-pooler-state sp-state}
      (seq fps) (assoc :feature-providers fps))))

(defn- delta-forecast ^doubles [{:keys [^long vocab ^double temp] :as h} prev]
  (if (nil? prev)
    (uniform (long (:vocab h)))
    (let [scores (delta/read (:delta h) (onehot (long (:vocab h)) (long prev)))
          logits (double-array (alength scores))]
      (dotimes [i (alength scores)] (aset logits i (* temp (aget scores i))))
      (softmax logits))))

(defn step-token
  "Process one token `x` in a sequence context [prev ctx]. `learn?` controls
  whether experts and pool update. Optional `opts`:
    :mix-temperature  multiplicative temperature applied to the issued
                      mixture (>1 flattens; default 1).
  With :burst-temperature? enabled the issued mixture also warms with the
  previous step's TM burst rate; it is recalibrated rank-preservingly when
  `:calibrator` is present in the hybrid.
  Returns [hybrid' info] where info has the issued mixture, raw/pre-calibration
  mixture, per-expert losses, selected experts, correctness, surprise
  (-log mixture probability of x), uncertainty and sweep count."
  ([h prev ctx x learn?] (step-token h prev ctx x learn? {}))
  ([{:keys [^long vocab symbols gla controller] :as h} prev ctx x learn? opts]
   (let [V (long vocab)
         x (long x)
         apo (long (or (:apical-input-size h) 0))
         fps (:feature-providers h)
         prov-res (when (seq fps)
                    (providers/collect-features
                     fps
                     {:prev prev :ctx ctx :tokens (vec ctx) :gla gla
                      :gla-state (:gla-state h)}
                     (if (pos? apo) apo (long (:width (first fps))))))
         apical0 (when (pos? apo) (apical-input-sdr h prev ctx opts))
         apical (if (and prov-res (pos? apo))
                  (providers/merge-bits apical0 (:bits prov-res))
                  apical0)
         n-exp (long (:n-experts h))
         pred-cells (tm/get-next-predicted-cells (:tm h))
         prev-burst (metrics/burst-rate (:tm h))
         p-tm (ro/predict (:readout h) pred-cells)
         p-delta (delta-forecast h prev)
         p-gla (when gla
                 (if-let [gs (:gla-state h)]
                   (let [^doubles probs (:probs gs)] probs)
                   (gla/next-probs gla ctx)))
         expert-probs (if p-gla [p-tm p-delta p-gla] [p-tm p-delta])
         w (blend/weights (:pool h))
         shared-top1? (= :shared-top1 (or (:routing-mode controller) :symmetric))
         sel-res (when controller
                   (let [shared-id (long (or (:shared-id controller) 0))
                         cands (vec (for [i (range n-exp)]
                                      {:id i :weight (aget w i)
                                       :shared? (= i shared-id)
                                       :uncertainty (norm-entropy ^doubles (nth expert-probs i))}))]
                     (ctl/select-experts controller cands nil)))
         selected (if controller
                    (let [sel (:selected sel-res)]
                      (if (seq sel) sel (vec (range n-exp))))
                    (vec (range n-exp)))
         mix-raw (if (and controller (< (count selected) n-exp))
                   (selected-mix w expert-probs selected V)
                   (if controller
                     (blend/pool-probs (:pool h) expert-probs)
                     (if learn?
                       (blend/observe! (:pool h) expert-probs x)
                       (blend/pool-probs (:pool h) expert-probs))))
         _ (when (and controller learn?)
             (blend/observe! (:pool h) expert-probs x))
         sp-pair (when-let [p (:spatial-pooler-state h)]
                   (sp/step! p (nth symbols x) learn?))
         sym (if sp-pair
               (:active-columns (second sp-pair))
               (nth symbols x))
         input-temp (double (or (:mix-temperature opts) 1.0))
         ;; optional TM burst-rate warmth: a surprising context flattens it
         burst-mult (if (:burst-temperature? h)
                      (+ 1.0 (* 0.15 (double prev-burst)))
                      1.0)
         temp (max 0.25 (min 4.0 (* input-temp burst-mult)))
         mix-temp (apply-temperature mix-raw temp)
         calibrator (:calibrator h)
         pre-cal-conf (max-prob mix-temp)
         calibrated-conf (if calibrator (cal/calibrate calibrator pre-cal-conf) pre-cal-conf)
         mix (if calibrator (recalibrate-top mix-temp calibrated-conf) mix-temp)
         ll (fn [^doubles p] (- (Math/log (Math/max eps (aget p x)))))
         loss-h (ll mix) loss-tm (ll p-tm) loss-d (ll p-delta)
         loss-g (if p-gla (ll p-gla) 0.0)
         ;; label comes from the pre-calibration mixture, never from the
         ;; calibrator's own output
         correct (if (= (argmax mix-temp) x) 1 0)
         uncertainty (norm-entropy mix)
         sweeps (if controller (ctl/allocate-sweeps controller uncertainty) 1)
         calibrator' (when calibrator
                       (if learn? (cal/observe! calibrator pre-cal-conf correct) calibrator))
         h (if sp-pair (assoc h :spatial-pooler-state (first sp-pair)) h)
         h (if learn?
             (-> h
                 (assoc :readout (do (dotimes [_ sweeps]
                                      (ro/observe! (:readout h) pred-cells x (:readout-lr h)))
                                     (:readout h)))
                 (assoc :delta (if (nil? prev)
                                 (:delta h)
                                 (delta/observe! (:delta h) (onehot V (long prev))
                                                 (onehot V x) (:delta-beta h) 1.0)))
                 (assoc :tm (if (pos? apo)
                              (tm/compute (:tm h) sym apical apical true)
                              (tm/compute (:tm h) sym nil nil true))))
             (assoc h :tm (if (pos? apo)
                            (tm/compute (:tm h) sym apical apical false)
                            (tm/compute (:tm h) sym nil nil false))))
         burst (metrics/burst-rate (:tm h))
         h (if calibrator (assoc h :calibrator calibrator') h)
         h (if gla
             (assoc h :gla-state
                    (gla/stream-advance gla
                                        (or (:gla-state h) (gla/init-stream-state gla))
                                        x))
             h)]
     [h (let [info {:mix mix :raw-mix mix-raw :pre-calibration-mix mix-temp
                    :mix-temperature temp :burst-rate burst
                    :pre-calibration-confidence pre-cal-conf
                    :calibrated-confidence calibrated-conf
                    :loss loss-h :tm-loss loss-tm :delta-loss loss-d :gla-loss loss-g
                    :correct correct :selected selected :surprise loss-h
                    :uncertainty uncertainty :sweeps sweeps}
               info (if controller
                      (cond-> (assoc info :active-count (count selected))
                        shared-top1? (assoc :routing-mode :shared-top1
                                            :shared-expert (:shared sel-res)
                                            :specialist (:specialist sel-res)))
                      info)
               info (if prov-res
                      (assoc info :feature-sources (:sources prov-res)
                                  :feature-provider-diagnostics (:diagnostics prov-res)
                                  :feature-bits (vec (:bits prov-res)))
                      info)
               info (if sp-pair (assoc info :spatial-columns sym) info)]
          (if (pos? apo) (assoc info :apical-input (vec apical)) info))])))

(defn run-sequence
  "Run one token sequence through the hybrid predictor. With learn? true every
  local expert and the pool update online (a supplied GLA expert is static);
  with learn? false the state advances but no weights or memories change.
  Returns [hybrid' scores]."
  [{:keys [^long vocab] :as h} tokens learn?]
  (let [h0 (cond-> (assoc h :tm (tm/reset (:tm h)))
             (:gla h) (assoc :gla-state (gla/init-stream-state (:gla h))))
        [_ h _ acc]
        (reduce
         (fn [[prev h ctx acc] t]
           (let [x (long t)
                 [h info] (step-token h prev ctx x learn?)
                 n-sel (count (:selected info))
                 shared-id (:shared-expert info)
                 [shared-on spec-on]
                 [(if (and (some? shared-id)
                           (some #{shared-id} (:selected info))) 1 0)
                  (if (some? (:specialist info)) 1 0)]]
             [x h (conj ctx x)
              (-> acc
                  (update :hybrid-loss + (:loss info))
                  (update :tm-loss + (:tm-loss info))
                  (update :delta-loss + (:delta-loss info))
                  (update :gla-loss + (:gla-loss info))
                  (update :correct + (:correct info))
                  (update :active + n-sel)
                  (update :shared-active + shared-on)
                  (update :specialist-active + spec-on)
                  (update :n inc))]))
         [nil h0 [] {:hybrid-loss 0.0 :tm-loss 0.0 :delta-loss 0.0 :gla-loss 0.0
                     :correct 0 :active 0 :shared-active 0
                     :specialist-active 0 :n 0}]
         (mapv long tokens))
        n (max 1 (long (:n acc)))]
    [h (-> acc
           (assoc :hybrid-loss (/ (:hybrid-loss acc) (double n)))
           (assoc :tm-loss (/ (:tm-loss acc) (double n)))
           (assoc :delta-loss (/ (:delta-loss acc) (double n)))
           (assoc :gla-loss (/ (:gla-loss acc) (double n)))
           (assoc :accuracy (/ (double (:correct acc)) (double n)))
           (assoc :mean-active (/ (double (:active acc)) (double n)))
           (assoc :mean-shared-active (/ (double (:shared-active acc)) (double n)))
           (assoc :mean-specialist-active
                  (/ (double (:specialist-active acc)) (double n))))]))

(defn evaluate
  "Run sequences without learning; returns mean hybrid/tm/delta/(gla) log
  loss and accuracy."
  [h sequences]
  (let [res (mapv (fn [seq] (second (run-sequence h seq false))) sequences)
        wsum (reduce + (map :n res))
        w (fn [k] (/ (reduce + (map (fn [r] (* (get r k 0.0) (:n r))) res)) (double (max 1 wsum))))]
    {:hybrid-loss (w :hybrid-loss)
     :tm-loss (w :tm-loss)
     :delta-loss (w :delta-loss)
     :gla-loss (w :gla-loss)
     :accuracy (w :accuracy)
     :mean-active (w :mean-active)
     :mean-shared-active (w :mean-shared-active)
     :mean-specialist-active (w :mean-specialist-active)}))

(defn train
  "Train online for `epochs` passes over `sequences`. TM resets at each
  sequence boundary; delta memory, pool and (if present) GLA are carried
  across. Returns the updated hybrid."
  [h sequences epochs]
  (reduce (fn [h _]
            (reduce (fn [h seq] (first (run-sequence h seq true))) h sequences))
          h (range epochs)))
