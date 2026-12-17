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
    reported), while the pool still tracks all experts' evidence.

  This is the hybrid sequence-model vertical slice: no global backprop through
  the whole system, each expert learns locally and the pool decides how much
  to trust each by track record."
  (:require [holon.columns.metrics :as metrics]
            [holon.columns.temporal-memory :as tm]
            [holon.controller :as ctl]
            [holon.experts.blend :as blend]
            [holon.lattice.calibrate :as cal]
            [holon.memory.delta :as delta]
            [holon.memory.gla :as gla]
            [holon.readout :as ro]
            [holon.rng :as rng]
            [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(def ^:private eps 1e-300)

(defn- onehot ^doubles [^long V ^long c]
  (let [a (double-array V)] (aset a c 1.0) a))

(defn- uniform ^doubles [^long V]
  (let [a (double-array V) u (/ 1.0 (double V))]
    (dotimes [i V] (aset a i u))
    a))

(defn- softmax ^doubles [^doubles z]
  (let [n (alength z)
        mx (loop [i 0 m (- (Double/MAX_VALUE))]
             (if (< i n) (recur (inc i) (Math/max (double m) (aget z i))) m))
        out (double-array n)
        s (loop [i 0 s 0.0]
            (if (< i n)
              (let [e (Math/exp (- (aget z i) mx))]
                (aset out i e)
                (recur (inc i) (+ s e)))
              s))]
    (dotimes [i n] (aset out i (/ (aget out i) s)))
    out))

(defn- argmax ^long [^doubles p]
  (let [n (alength p)]
    (loop [i 0 bi 0 bv (- (Double/MAX_VALUE))]
      (if (< i n)
        (if (> (aget p i) bv) (recur (inc i) i (aget p i)) (recur (inc i) bi bv))
        bi))))

(defn- norm-entropy ^double [^doubles p]
  (let [V (alength p)
        e (loop [i 0 s 0.0]
            (if (< i V)
              (let [pi (aget p i)]
                (recur (inc i) (if (> pi 1e-12) (- s (* pi (Math/log pi))) s)))
              s))]
    (if (<= V 1) 0.0 (Math/min 1.0 (Math/max 0.0 (/ e (Math/log (double V))))))))

(defn- selected-mix
  "Weighted mixture of the selected expert distributions using pool weights
  renormalised over the selection."
  [^doubles w expert-probs selected ^long V]
  (let [out (double-array V)
        total (loop [ids selected acc 0.0]
                (if (seq ids)
                  (let [i (long (first ids)) wi (aget w i)]
                    (recur (next ids) (+ acc wi)))
                  acc))]
    (if (<= total 1e-12)
      (let [u (/ 1.0 (double V))] (dotimes [c V] (aset out c u)) out)
      (do
        (doseq [id selected]
          (let [i (long id) wi (/ (aget w i) total)
                ^doubles p (nth expert-probs i)]
            (dotimes [c V] (aset out c (+ (aget out c) (* wi (aget p c)))))))
        out))))

(defn- max-prob ^double [^doubles p]
  (let [n (alength p)]
    (loop [i 0 m 0.0]
      (if (< i n) (recur (inc i) (max m (aget p i))) m))))

(defn- apply-temperature
  "Temperature-scale a probability distribution: p^(1/beta), renormalized.
  beta > 1 flattens (raises entropy); beta < 1 sharpens."
  ^doubles [^doubles p ^double beta]
  (if (< (Math/abs (- beta 1.0)) 1e-9)
    p
    (let [n (alength p)
          out (double-array n)
          inv (/ 1.0 beta)
          total (loop [i 0 s 0.0]
                  (if (< i n)
                    (let [v (Math/pow (Math/max eps (aget p i)) inv)]
                      (aset out i v)
                      (recur (inc i) (+ s v)))
                    s))]
      (dotimes [i n] (aset out i (/ (aget out i) total)))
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
      (let [scale (/ (- 1.0 q-top) rest-mass)
            out (double-array n)]
        (dotimes [i n]
          (aset out i (if (= i top) q-top (* (aget p i) scale))))
        out)

      :else
      (let [denom (- p-top uniform)]
        (if (<= denom 1e-15)
          p
          (let [lam (/ (- p-top q-top) denom)
                out (double-array n)]
            (dotimes [i n]
              (aset out i (+ (* (- 1.0 lam) (aget p i)) (* lam uniform))))
            out))))))

(defn make-hybrid
  "Create a hybrid predictor. Options: :vocab :column-count :sym-width
  :cells-per-column :seed :temp (delta readout temperature) :readout-lr
  :delta-beta :calibrator (optional online confidence calibrator)."
  [{:keys [vocab column-count sym-width cells-per-column seed temp readout-lr delta-beta gla controller calibrator burst-temperature?]
    :or {vocab 6 column-count 128 sym-width 12 cells-per-column 8 seed 61
         temp 4.0 readout-lr 0.15 delta-beta 0.8}}]
  (let [V (long vocab)
        n (long column-count)
        w (long sym-width)
        cpc (long cells-per-column)
        r (rng/make-rng seed)
        symbols (mapv (fn [_] (sdr/sdr (rng/sample-indices r n w))) (range V))
        tm-model (tm/sequence-memory
                  {:column-count n :cells-per-column cpc
                   :min-threshold 6 :activation-threshold 6 :reduced-basal-threshold 6
                   :sample-size 8 :initial-permanence 0.5 :connected-permanence 0.6
                   :permanence-increment 0.1 :permanence-decrement 0.02
                   :seed (inc (long seed)) :apical-input-size 0})]
    {:vocab V
     :symbols symbols
     :tm tm-model
     :readout (ro/make-readout V (* n cpc))
     :delta (delta/make-delta-memory V V)
     :gla gla
     :gla-state (when gla (gla/init-stream-state gla))
     :controller controller
     :calibrator calibrator
     :burst-temperature? (boolean burst-temperature?)
     :n-experts (if gla 3 2)
     :pool (blend/make-pool (if gla 3 2) {:discount 0.995 :temper 1.0})
     :temp (double temp)
     :readout-lr (double readout-lr)
     :delta-beta (double delta-beta)}))

(defn- delta-forecast ^doubles [{:keys [^long vocab ^doubles temp] :as h} prev]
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
         n-exp (long (:n-experts h))
         pred-cells (tm/get-next-predicted-cells (:tm h))
         burst (metrics/burst-rate (:tm h))
         p-tm (ro/predict (:readout h) pred-cells)
         p-delta (delta-forecast h prev)
         p-gla (when gla
                 (if-let [gs (:gla-state h)]
                   ^double-array (:probs gs)
                   (gla/next-probs gla ctx)))
         expert-probs (if p-gla [p-tm p-delta p-gla] [p-tm p-delta])
         w (blend/weights (:pool h))
         selected (if controller
                    (let [cands (vec (for [i (range n-exp)]
                                       {:id i :weight (aget w i)
                                        :uncertainty (norm-entropy ^doubles (nth expert-probs i))}))
                          sel (:selected (ctl/select-experts controller cands nil))]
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
         input-temp (double (or (:mix-temperature opts) 1.0))
         ;; optional TM burst-rate warmth: a surprising context flattens it
         burst-mult (if (:burst-temperature? h)
                      (+ 1.0 (* 0.15 (double burst)))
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
         h (if learn?
             (-> h
                 (assoc :readout (do (dotimes [_ sweeps]
                                      (ro/observe! (:readout h) pred-cells x (:readout-lr h)))
                                     (:readout h)))
                 (assoc :delta (if (nil? prev)
                                 (:delta h)
                                 (delta/observe! (:delta h) (onehot V (long prev))
                                                 (onehot V x) (:delta-beta h) 1.0)))
                 (assoc :tm (tm/compute (:tm h) (nth symbols x) nil nil true)))
             (assoc h :tm (tm/compute (:tm h) (nth symbols x) nil nil false)))
         h (if calibrator (assoc h :calibrator calibrator') h)
         h (if gla
             (assoc h :gla-state
                    (gla/stream-advance gla
                                        (or (:gla-state h) (gla/init-stream-state gla))
                                        x))
             h)]
     [h {:mix mix :raw-mix mix-raw :pre-calibration-mix mix-temp
         :mix-temperature temp :burst-rate burst
         :pre-calibration-confidence pre-cal-conf
         :calibrated-confidence calibrated-conf
         :loss loss-h :tm-loss loss-tm :delta-loss loss-d :gla-loss loss-g
         :correct correct :selected selected :surprise loss-h
         :uncertainty uncertainty :sweeps sweeps}])))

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
                 n-sel (count (:selected info))]
             [x h (conj ctx x)
              (-> acc
                  (update :hybrid-loss + (:loss info))
                  (update :tm-loss + (:tm-loss info))
                  (update :delta-loss + (:delta-loss info))
                  (update :gla-loss + (:gla-loss info))
                  (update :correct + (:correct info))
                  (update :active + n-sel)
                  (update :n inc))]))
         [nil h0 [] {:hybrid-loss 0.0 :tm-loss 0.0 :delta-loss 0.0 :gla-loss 0.0
                     :correct 0 :active 0 :n 0}]
         (mapv long tokens))]
    (let [n (max 1 (long (:n acc)))]
      [h (-> acc
             (assoc :hybrid-loss (/ (:hybrid-loss acc) (double n)))
             (assoc :tm-loss (/ (:tm-loss acc) (double n)))
             (assoc :delta-loss (/ (:delta-loss acc) (double n)))
             (assoc :gla-loss (/ (:gla-loss acc) (double n)))
             (assoc :accuracy (/ (double (:correct acc)) (double n)))
             (assoc :mean-active (/ (double (:active acc)) (double n))))])))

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
     :mean-active (w :mean-active)}))

(defn train
  "Train online for `epochs` passes over `sequences`. TM resets at each
  sequence boundary; delta memory, pool and (if present) GLA are carried
  across. Returns the updated hybrid."
  [h sequences epochs]
  (reduce (fn [h _]
            (reduce (fn [h seq] (first (run-sequence h seq true))) h sequences))
          h (range epochs)))
