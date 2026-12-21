(ns holon.agent.consolidation
  "Provenance-safe realized-trajectory queue, quiet-boundary scheduler, and
  deterministic HTM replay for complementary-learning consolidation."
  (:require [clojure.edn :as edn]
            [holon.canonical :as canon]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def defaults
  {:enabled? false :queue-cap 64 :baseline-cap 16
   :max-consolidations-per-ep 3 :max-replay-steps 64
   :prior-cap 2.0 :prior-shrink 5.0 :prior-floor 1.0e-3
   :pi0-sample-cap 64 :pi0-eta 0.1 :pi0-ratio-clamp 1.25
   :duration-prior-cap 2.0 :seed 20261221})

(defn make-state
  ([] (make-state {}))
  ([opts]
   (let [cfg (merge defaults opts)]
     {:schema-version 1 :type :consolidation :config cfg
      :pending [] :baseline [] :layout-epoch 0 :regime-epoch 0
      :wing-statistics {} :pi0-samples [] :rng-state (long (:seed cfg))
      :priors-consolidated? false :last-quiet-tick nil
      :counters {:realized-enqueued 0 :rejected-recalled 0
                 :consolidations 0 :last-tick nil}})))

(defn enqueue-realized!
  "Append one direct realized trajectory; recalled provenance is rejected."
  [state trajectory]
  (if (not= :realized (:provenance trajectory))
    (update-in state [:counters :rejected-recalled] (fnil inc 0))
    (let [queue-cap (long (get-in state [:config :queue-cap]))
          baseline-cap (long (get-in state [:config :baseline-cap]))
          sequence (long (get-in state [:counters :realized-enqueued] 0))
          item (assoc trajectory
                      :trajectory-id (or (:trajectory-id trajectory)
                                         [:realized (long (:tick trajectory 0)) sequence])
                      :consolidated-count (get-in state [:counters :consolidations] 0)
                      :priors-consolidated? (boolean (:priors-consolidated? state)))]
      (-> state
          (update :pending #(vec (take-last queue-cap (conj (vec %) item))))
          (update :baseline #(vec (take-last baseline-cap (conj (vec %) item))))
          (update-in [:counters :realized-enqueued] (fnil inc 0))))))

(defn quiet-boundary?
  "Return :terminal, :macro-option, :idle, or nil when no quiet consolidation
  is allowed. Idle boundaries occur only on 500-tick cadence."
  [state {:keys [terminal? kind tick]}]
  (let [cfg (:config state)
        count (get-in state [:counters :consolidations] 0)
        tick (long (or tick 0))
        last-idle (:last-quiet-tick state)]
    (when (and (:enabled? cfg)
               (seq (:pending state))
               (< count (long (:max-consolidations-per-ep cfg))))
      (cond
        terminal? :terminal
        (= :option-terminated kind) :macro-option
        (and (zero? (mod tick 500))
             (not= last-idle tick)) :idle))))

(defn mark-consolidated!
  "Record one quiet consolidation, clear pending replay work, and preserve the
  bounded realized baseline for future trajectories."
  [state tick]
  (-> state
      (assoc :pending [] :last-quiet-tick (long tick))
      (update-in [:counters :consolidations] (fnil inc 0))
      (assoc-in [:counters :last-tick] (long tick))))

(defn update-wing-statistics!
  "Update bounded Welford statistics for one named wing value."
  [state wing value]
  (let [old (get-in state [:wing-statistics wing] {:n 0 :mean 0.0 :m2 0.0})
        n (inc (long (:n old)))
        x (double value)
        delta (- x (double (:mean old)))
        mean (+ (double (:mean old)) (/ delta (double n)))
        m2 (+ (double (:m2 old)) (* delta (- x mean)))]
    (assoc-in state [:wing-statistics wing] {:n n :mean mean :m2 m2})))

(defn record-pi0-sample!
  "Append one quiet-consolidation precision-prior sample with a hard cap."
  [state value]
  (let [cap (long (get-in state [:config :pi0-sample-cap] 64))]
    (update state :pi0-samples
            (fn [xs] (vec (take-last cap (conj (vec xs) (double value))))))))

(defn shrunk-dirichlet-prior
  ([counts] (shrunk-dirichlet-prior counts {}))
  ([counts opts]
   (let [cfg (merge defaults opts)
         cs (mapv double counts)
         k (count cs)
         cap (double (:prior-cap cfg))
         shrink (double (:prior-shrink cfg))
         floor (double (:prior-floor cfg))]
     (when (or (zero? k)
               (not-every? #(and (canon/finite-number? %) (>= (double %) 0.0)) cs))
       (throw (ex-info "shrunk Dirichlet prior needs finite non-negative counts"
                       {:counts counts})))
     (let [total (reduce + 0.0 cs)
           w (/ total (+ total shrink))
           ps (mapv (fn [c]
                      (+ (/ (- 1.0 w) k)
                         (* w (/ (+ c floor) (+ total (* k floor)))))) cs)
           mass (reduce + 0.0 ps)]
       (mapv #(* cap (/ (double %) mass)) ps)))))

(defn- trimmed-median [xs]
  (let [xs (vec (sort (map double xs)))
        trim (long (Math/floor (* 0.1 (count xs))))
        kept (subvec xs trim (- (count xs) trim))
        n (count kept)
        mid (quot n 2)]
    (if (odd? n)
      (nth kept mid)
      (/ (+ (nth kept (dec mid)) (nth kept mid)) 2.0))))

(defn update-pi0-edge
  [pi0 samples opts]
  (let [cfg (merge defaults opts)
        old (double pi0)
        lo (double (:min-pi opts 0.05))
        hi (double (:max-pi opts 20.0))]
    (when-not (and (canon/finite-number? old) (pos? old)
                   (every? #(and (canon/finite-number? %) (pos? (double %))) samples))
      (throw (ex-info "pi0 and its samples must be positive finite"
                      {:pi0 pi0 :samples samples})))
    (if (< (count samples) 5)
      old
      (let [samples (take-last (long (:pi0-sample-cap cfg)) samples)
            med (trimmed-median samples)
            eta (double (:pi0-eta cfg))
            ratio (double (:pi0-ratio-clamp cfg))
            raw (Math/exp (+ (* (- 1.0 eta) (Math/log old))
                             (* eta (Math/log med))))
            target (min (* ratio old) (max (/ old ratio) raw))]
        (min hi (max lo target))))))

(defn update-wing-duration-prior
  [model wing kind {:keys [n mean m2]}]
  (if (< (long (or n 0)) 2)
    model
    (let [n (long n)
          mean (double mean)
          m2 (double m2)
          mu (max 1.0e-3 (- mean 1.0))
          variance (max 1.0e-3 (/ m2 (double (dec n))))
          cap (double (:duration-prior-cap model 2.0))
          shape (min cap (/ (* mu mu) variance))
          rate (min cap (/ mu variance))]
      (assoc-in model [:group-duration-priors :priors wing kind]
                {:shape shape :rate rate}))))

(defn snapshot [state]
  (edn/read-string (pr-str state)))


(defn- trajectory-salience [trajectory]
  (+ (double (:surprise trajectory 0.0))
     (double (:log-score-lift trajectory 0.0))
     (double (:drive-reduction trajectory 0.0))))

(defn- replay-batch [state]
  (let [by-id (into {} (map (fn [t] [(:trajectory-id t) t]) (:pending state)))
        salient (vec (take 3 (sort-by (fn [[id t]]
                                        [(- (trajectory-salience t)) (str id)])
                                      by-id)))
        salient-ids (set (map first salient))
        baseline-candidates (vec (remove #(contains? salient-ids (first %)) by-id))
        rng-state (long-array [(:rng-state state)])
        order (vec (rng/permutation rng-state (count baseline-candidates)))
        baseline (vec (take 2 (map #(nth baseline-candidates %) order)))
        salient (mapv second salient)
        baseline (mapv second baseline)]
    {:trajectories
     (vec (keep identity [(nth salient 0 nil) (nth baseline 0 nil)
                          (nth salient 1 nil) (nth baseline 1 nil)
                          (nth salient 2 nil)]))
     :rng-state (rng/state rng-state)}))

(defn select-replay-trajectories
  "Select three salient and two seeded baseline trajectories, interleaved in a
  deterministic order. Each replay item retains at most 64 steps."
  [state]
  (:trajectories (replay-batch state)))

(defn replay-consolidation
  "Replay the selected trajectories with gentle HTM learning and persistent
  deterministic baseline selection, then mark the quiet consolidation complete."
  ([tm state] (replay-consolidation tm state tm/replay-trajectory))
  ([tm state replay-fn]
   (if (empty? (:pending state))
     {:tm tm :state state}
     (let [{:keys [trajectories rng-state]} (replay-batch state)
           tm' (reduce (fn [tm trajectory]
                         (replay-fn tm trajectory {:perm-scale 0.35}))
                       tm trajectories)
           tick (long (or (:tick (last (:pending state))) 0))
           state' (-> state
                      (assoc :rng-state rng-state)
                      (mark-consolidated! tick))]
       {:tm tm' :state state'})))
)