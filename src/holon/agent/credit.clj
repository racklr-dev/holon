(ns holon.agent.credit
  "Reward composition and adaptive scaling. Drive reduction, environment
  reward and teacher feedback are combined with weights, then scaled by a
  running EMA of the magnitude so the scalar sent to the learner stays
  bounded even when one source is large or intermittent."
  (:refer-clojure :exclude [update]))

(set! *unchecked-math* true)

(defn make-credit
  ([] (make-credit {}))
  ([{:keys [w-drive w-env w-feedback scale-rate scale-floor]
     :or {w-drive 1.0 w-env 1.0 w-feedback 1.0
          scale-rate 0.05 scale-floor 1.0}}]
   {:w-drive (double w-drive)
    :w-env (double w-env)
    :w-feedback (double w-feedback)
    :scale-rate (double scale-rate)
    :scale-floor (double scale-floor)
    :ema 0.0
    :scale (double scale-floor)
    :last-raw 0.0}))

(defn raw-reward
  "Weighted sum of {:drive-reduction :env-reward :feedback} signals."
  ^double [{:keys [w-drive w-env w-feedback]} signals]
  (+ (* (double w-drive) (double (:drive-reduction signals 0.0)))
     (* (double w-env) (double (:env-reward signals 0.0)))
     (* (double w-feedback) (double (:feedback signals 0.0)))))

(defn compose
  "Combine signals and update the running scale. Returns [credit' reward]
  where reward is raw divided by max(scale-floor, ema(|raw|)); the first
  large spike is bounded by about 1/scale-rate and sustained magnitudes
  converge to unit scale."
  [credit signals]
  (let [raw (raw-reward credit signals)
        rate (double (:scale-rate credit))
        ema (+ (* (- 1.0 rate) (double (:ema credit)))
               (* rate (Math/abs raw)))
        scale (max (double (:scale-floor credit)) ema)
        scaled (if (pos? scale) (/ raw scale) 0.0)]
    [(assoc credit :ema ema :scale scale :last-raw raw) scaled]))
