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

  This is the hybrid sequence-model vertical slice: no global backprop through
  the whole system, each expert learns locally and the pool decides how much
  to trust each by track record."
  (:require [holon.columns.temporal-memory :as tm]
            [holon.experts.blend :as blend]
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

(defn make-hybrid
  "Create a hybrid predictor. Options: :vocab :column-count :sym-width
  :cells-per-column :seed :temp (delta readout temperature) :readout-lr
  :delta-beta."
  [{:keys [vocab column-count sym-width cells-per-column seed temp readout-lr delta-beta gla]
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

(defn run-sequence
  "Run one token sequence through the hybrid predictor. With learn? true every
  local expert and the pool update online (a supplied GLA expert is static);
  with learn? false the state advances but no weights or memories change.
  Returns [hybrid' scores] with mean log losses (:hybrid-loss :tm-loss
  :delta-loss and :gla-loss if a GLA expert is present) and :accuracy."
  [{:keys [^long vocab symbols gla] :as h} tokens learn?]
  (let [V (long vocab)
        toks (mapv long tokens)
        [_ h _ acc]
        (reduce
         (fn [[prev h ctx acc] t]
           (let [x (long t)
                 pred-cells (tm/get-next-predicted-cells (:tm h))
                 p-tm (ro/predict (:readout h) pred-cells)
                 p-delta (delta-forecast h prev)
                 p-gla (when gla (gla/next-probs gla ctx))
                 expert-probs (if p-gla [p-tm p-delta p-gla] [p-tm p-delta])
                 mix (if learn?
                       (blend/observe! (:pool h) expert-probs x)
                       (blend/pool-probs (:pool h) expert-probs))
                 ll (fn [^doubles p] (- (Math/log (Math/max eps (aget p x)))))
                 loss-h (ll mix) loss-tm (ll p-tm) loss-d (ll p-delta)
                 loss-g (if p-gla (ll p-gla) 0.0)
                 correct (if (= (argmax mix) x) 1 0)
                 ctx' (conj ctx x)
                 h (if learn?
                     (-> h
                         (assoc :readout (do (ro/observe! (:readout h) pred-cells x (:readout-lr h))
                                             (:readout h)))
                         (assoc :delta (if (nil? prev)
                                         (:delta h)
                                         (delta/observe! (:delta h) (onehot V (long prev))
                                                         (onehot V x) (:delta-beta h) 1.0)))
                         (assoc :tm (tm/compute (:tm h) (nth symbols x) nil nil true)))
                     (assoc h :tm (tm/compute (:tm h) (nth symbols x) nil nil false)))]
             [x h ctx' (-> acc
                            (update :hybrid-loss + loss-h)
                            (update :tm-loss + loss-tm)
                            (update :delta-loss + loss-d)
                            (update :gla-loss + loss-g)
                            (update :correct + correct)
                            (update :n inc))]))
         [nil (assoc h :tm (tm/reset (:tm h))) [] 
          {:hybrid-loss 0.0 :tm-loss 0.0 :delta-loss 0.0 :gla-loss 0.0 :correct 0 :n 0}]
         toks)]
    (let [n (max 1 (long (:n acc)))]
      [h (-> acc
             (assoc :hybrid-loss (/ (:hybrid-loss acc) (double n)))
             (assoc :tm-loss (/ (:tm-loss acc) (double n)))
             (assoc :delta-loss (/ (:delta-loss acc) (double n)))
             (assoc :gla-loss (/ (:gla-loss acc) (double n)))
             (assoc :accuracy (/ (double (:correct acc)) (double n))))])))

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
     :accuracy (w :accuracy)}))

(defn train
  "Train online for `epochs` passes over `sequences`. TM resets at each
  sequence boundary; delta memory, pool and (if present) GLA are carried
  across. Returns the updated hybrid."
  [h sequences epochs]
  (reduce (fn [h _]
            (reduce (fn [h seq] (first (run-sequence h seq true))) h sequences))
          h (range epochs)))
