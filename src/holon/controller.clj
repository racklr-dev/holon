(ns holon.controller
  "A small active-set controller: chooses which experts/nodes run, how many
  internal recurrent sweeps to spend on a hard token, and when persistent
  surprise should allocate new structure (burst growth), all under a compute
  budget.

  A candidate (an expert or a lattice node) carries:
    :id
    :weight       evidence / track record (e.g. a log-score or pool weight)
    :uncertainty  0..1 (predictive uncertainty or expected information gain)
    :cost         0..1 relative compute cost (default 0)
    :code         optional SDR; if a context SDR is passed, its relevance is
                  the overlap with the context (otherwise :relevance, default 1)

  utility = weight * relevance + uncertainty-weight * uncertainty
            - cost-weight * cost

  Selection takes the best candidates above the weight floor up to the active
  set budget. Sweeps scale with uncertainty between 1 and :max-sweeps. The
  growth policy counts consecutive high-surprise steps; after :growth-streak
  of them it recommends allocating structure, if budget remains."
  (:require [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(def defaults
  {:max-experts 4
   :uncertainty-weight 0.35
   :cost-weight 0.25
   :min-utility -1e9
   :max-sweeps 3
   :sweep-threshold 0.35
   :surprise-threshold 0.75
   :growth-streak 3
   :growth-budget 1})

(defn make-controller
  ([] (make-controller {}))
  ([overrides]
   (merge defaults overrides
          {:surprise-streak 0 :growths 0 :steps 0})))

(defn- relevance ^double [candidate context]
  (if (and context (:code candidate))
    (let [a ^longs (:code candidate)
          b ^longs context
          denom (max 1 (max (alength a) (alength b)))]
      (/ (double (sdr/overlap a b)) (double denom)))
    (double (or (:relevance candidate) 1.0))))

(defn utility
  "Utility of one candidate under `controller` for `context` (optional SDR)."
  ^double [{:keys [uncertainty-weight cost-weight]} candidate context]
  (+ (* (double (or (:weight candidate) 0.0)) (relevance candidate context))
     (* (double uncertainty-weight) (double (or (:uncertainty candidate) 0.0)))
     (- (* (double cost-weight) (double (or (:cost candidate) 0.0))))))

(defn select-experts
  "Choose up to :max-experts candidates by utility, skipping unavailable
  candidates (`:available? false`) and those below :min-utility. Returns
  {:selected [ids...] :utilities {id utility}}."
  [{:keys [max-experts min-utility] :as controller} candidates context]
  (let [scored (->> candidates
                    (filter #(not= false (:available? %)))
                    (map (fn [c] [(:id c) (utility controller c context)]))
                    (filter (fn [[_ u]] (>= (double u) (double min-utility))))
                    (sort-by (fn [[_ u]] (- (double u))))
                    vec)
        selected (vec (take (long max-experts) (map first scored)))]
    {:selected selected
     :utilities (into {} scored)}))

(defn allocate-sweeps
  "Number of internal sweeps for a token: 1 when uncertainty is at or below
  :sweep-threshold, otherwise scales up to :max-sweeps over uncertainty
  rescaled to (threshold, 1]: crossing the threshold grants a second sweep
  immediately and the bands split (threshold, 1] into (max-sweeps - 1)
  equal parts by ceil, extra = ceil((max-sweeps - 1) * (u - threshold) /
  (1 - threshold)), clamped to [1, max-sweeps]. Threshold is clamped to
  [0, 1] and uncertainty to [0, 1]; threshold 1 yields 1 sweep for every
  uncertainty. max-sweeps 2 therefore yields 2 sweeps for every uncertainty
  above the threshold."
  ^long [{:keys [max-sweeps sweep-threshold]} uncertainty]
  (let [u (Math/min 1.0 (Math/max 0.0 (double (or uncertainty 0.0))))
        ms (long max-sweeps)
        t (Math/min 1.0 (Math/max 0.0 (double (or sweep-threshold 0.0))))]
    (if (or (<= ms 1) (<= u t))
      1
      (let [span (- ms 1)
            scaled (/ (- u t) (- 1.0 t))
            ;; tolerance keeps exact band boundaries (e.g. 0.8 for
            ;; max-sweeps 4, threshold 0.4) in the lower band despite
            ;; floating-point rounding above the integer.
            extra (max 1 (min span (long (Math/ceil (- (* (double span) scaled) 1e-12)))))]
        (max 1 (min ms (+ 1 extra)))))))

(defn note-surprise!
  "Record one step's surprise: a high-surprise step extends the streak, a low
  one resets it. Returns controller'."
  [{:keys [surprise-threshold] :as controller} surprise]
  (let [high? (> (double (or surprise 0.0)) (double surprise-threshold))]
    (-> controller
        (update :steps inc)
        (assoc :surprise-streak (if high? (inc (long (:surprise-streak controller))) 0)))))

(defn should-grow?
  "True when the surprise streak has reached :growth-streak and growth budget
  remains."
  [{:keys [growth-streak growth-budget] :as controller}]
  (and (>= (long (:surprise-streak controller)) (long growth-streak))
       (< (long (:growths controller)) (long growth-budget))))

(defn grow!
  "Consume one growth budget unit and reset the surprise streak. Does nothing
  once the growth budget is exhausted."
  [{:keys [growths growth-budget] :as controller}]
  (if (< (long growths) (long growth-budget))
    (-> controller
        (update :growths inc)
        (assoc :surprise-streak 0))
    controller))
