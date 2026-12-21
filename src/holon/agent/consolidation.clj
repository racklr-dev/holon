(ns holon.agent.consolidation
  "Provenance-safe realized-trajectory queue and quiet-boundary scheduler for
  complementary-learning consolidation. Contains no replay or host handles."
  (:require [clojure.edn :as edn]))

(set! *unchecked-math* true)

(def defaults
  {:enabled? false :queue-cap 64 :baseline-cap 16
   :max-consolidations-per-ep 3 :max-replay-steps 64
   :pi0-sample-cap 64 :seed 20261221})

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
          item (assoc trajectory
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

(defn snapshot [state]
  (edn/read-string (pr-str state)))
