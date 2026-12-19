(ns holon.agent.arbiter
  "Generic opt-in Bayesian priority arbiter over sparse binary features.

  Each active candidate has a diagonal Gaussian linear payoff model over
  features in [0, :feature-width) with active weight 1: per-feature posterior
  mean mu_j and variance v_j. Candidates can be added and retired dynamically
  with stable IDs and retained/restorable state; there is no fixed-K
  assumption. Existing engine defaults are untouched when the arbiter is not
  used."
  (:require [holon.rng :as rng]))

(set! *unchecked-math* true)

(def ^:private pi 3.141592653589793)

(def defaults
  {:prior-var 0.01
   :sigma2 0.02
   :forget 0.999
   :explore :thompson
   :tau 1.0
   :seed 20261219})

(defn- id-rank [x]
  (cond
    (number? x) 0
    (keyword? x) 1
    (string? x) 2
    :else 3))

(defn- compare-ids [a b]
  (let [ra (id-rank a) rb (id-rank b)]
    (cond
      (not= ra rb) (compare ra rb)
      (number? a) (compare (double a) (double b))
      :else (compare (pr-str a) (pr-str b)))))

(defn- sort-ids [ids]
  (vec (sort compare-ids ids)))

(defn- fresh-state [arb]
  {:mu (double-array (long (:feature-width arb)))
   :var (let [w (long (:feature-width arb))
              pv (double (:prior-var arb))
              a (double-array w)]
          (dotimes [i w] (aset a i pv))
          a)})

(defn make-arbiter
  "Create an arbiter. Options: :feature-width (required positive integer),
  :prior-var 0.01, :sigma2 0.02, :forget 0.999, :explore :thompson or
  :greedy, :tau 1.0, :seed 20261219."
  [opts]
  (let [opts (merge defaults opts)
        fw (:feature-width opts)
        _ (when-not (and (number? fw)
                         (pos? (long fw))
                         (== (double fw) (double (long fw))))
            (throw (ex-info "arbiter :feature-width must be a positive integer"
                            {:feature-width fw})))
        w (long fw)
        pv (:prior-var opts)
        s2 (:sigma2 opts)
        forget (:forget opts)
        explore (:explore opts)
        tau (:tau opts)
        seed (:seed opts)]
    (when-not (and (number? pv) (>= (double pv) 0.0))
      (throw (ex-info "arbiter :prior-var must be non-negative"
                      {:prior-var pv})))
    (when-not (and (number? s2) (pos? (double s2)))
      (throw (ex-info "arbiter :sigma2 must be positive" {:sigma2 s2})))
    (when-not (and (number? forget)
                   (pos? (double forget))
                   (<= (double forget) 1.0))
      (throw (ex-info "arbiter :forget must be in (0,1]" {:forget forget})))
    (when-not (contains? #{:thompson :greedy} explore)
      (throw (ex-info "arbiter :explore must be :thompson or :greedy"
                      {:explore explore})))
    (when-not (and (number? tau) (>= (double tau) 0.0))
      (throw (ex-info "arbiter :tau must be non-negative" {:tau tau})))
    (when-not (number? seed)
      (throw (ex-info "arbiter :seed must be numeric" {:seed seed})))
    {:feature-width w
     :prior-var (double pv)
     :sigma2 (double s2)
     :forget (double forget)
     :explore explore
     :tau (double tau)
     :seed (long seed)
     :rng (rng/make-rng (long seed))
     :active {}
     :archived {}}))

(defn active-candidates
  "Active candidate ids in deterministic lowest-id order."
  [arb]
  (sort-ids (keys (:active arb))))

(defn archived-candidates
  "Archived candidate ids in deterministic lowest-id order."
  [arb]
  (sort-ids (keys (:archived arb))))

(defn candidate-state
  "Inspect candidate posterior state without mutating the arbiter. Returns
  {:id id :active? bool :mu [..] :var [..]}. Works for active or archived ids;
  throws for unknown ids."
  [arb id]
  (let [active? (contains? (:active arb) id)
        st (or (get (:active arb) id) (get (:archived arb) id))]
    (when-not st
      (throw (ex-info "unknown arbiter candidate" {:id id})))
    {:id id
     :active? active?
     :mu (vec (:mu st))
     :var (vec (:var st))}))

(defn add-candidate
  "Add an active candidate. Errors if id is already active. If id is archived,
  restore its retained posterior state exactly; otherwise initialize fresh
  mu_j=0, v_j=prior-var."
  [arb id]
  (when (contains? (:active arb) id)
    (throw (ex-info "arbiter candidate already active" {:id id})))
  (if-let [st (get (:archived arb) id)]
    (-> arb
        (assoc-in [:active id] st)
        (update :archived dissoc id))
    (assoc-in arb [:active id] (fresh-state arb))))

(defn retire-candidate
  "Retire an active candidate. Default archives its state under the same id;
  option {:drop? true} discards it. Errors if id is not active."
  ([arb id] (retire-candidate arb id {}))
  ([arb id opts]
   (when-not (contains? (:active arb) id)
     (throw (ex-info "arbiter candidate is not active" {:id id})))
   (let [st (get-in arb [:active id])]
     (if (:drop? opts)
       (update arb :active dissoc id)
       (-> arb
           (update :active dissoc id)
           (assoc-in [:archived id] st))))))

(defn- sparse-features [features fw]
  (let [fs (vec features)]
    (doseq [j fs]
      (when-not (and (number? j)
                     (== (double j) (double (long j)))
                     (>= (long j) 0)
                     (< (long j) (long fw)))
        (throw (ex-info "arbiter feature index out of range"
                        {:feature j :feature-width fw}))))
    (when-not (= (count fs) (count (distinct fs)))
      (throw (ex-info "arbiter feature indices must be distinct"
                      {:features fs})))
    fs))

(defn- box-muller! ^double [^longs r]
  (let [u1 (double (rng/next-double! r))
        u2 (double (rng/next-double! r))
        rad (Math/sqrt (* -2.0 (Math/log (max u1 1.0e-12))))]
    (* rad (Math/cos (* 2.0 pi u2)))))

(defn select
  "Select one action/candidate over all active candidates using
  features-by-id (id -> sparse distinct feature indices). Thompson scores add
  tau*sqrt(max(pv,1e-12))*z with Box-Muller z from the arbiter RNG (two draws
  per active candidate in deterministic id order); greedy scores are posterior
  means and consume no RNG. Ties choose lowest id. Returns [arb' info] with
  :chosen :means :vars :sds :precisions :scores."
  [arb features-by-id]
  (let [ids (active-candidates arb)]
    (when (empty? ids)
      (throw (ex-info "arbiter has no active candidates" {})))
    (let [w (long (:feature-width arb))
          thompson? (= :thompson (:explore arb))
          tau (double (:tau arb))
          r (long-array [(rng/state (:rng arb))])
          fmap (into {}
                     (for [id ids]
                       (do
                         (when-not (contains? features-by-id id)
                           (throw (ex-info "missing features for active candidate"
                                           {:id id})))
                         [id (sparse-features (get features-by-id id) w)])))
          entries
          (mapv
           (fn [id]
             (let [st (get-in arb [:active id])
                   ^doubles mu (:mu st)
                   ^doubles var (:var st)
                   fs (get fmap id)
                   m (loop [i 0 acc 0.0]
                       (if (< i (count fs))
                         (recur (inc i) (+ acc (aget mu (long (nth fs i)))))
                         acc))
                   pv (max 0.0
                           (loop [i 0 acc 0.0]
                             (if (< i (count fs))
                               (recur (inc i) (+ acc (aget var (long (nth fs i)))))
                               acc)))
                   sd (Math/sqrt (max pv 1.0e-12))
                   z (if thompson? (box-muller! r) 0.0)
                   score (if thompson? (+ m (* tau sd z)) m)]
               [id m pv sd score]))
           ids)
          chosen-entry
          (reduce (fn [best e]
                    (if (> (double (nth e 4)) (double (nth best 4)))
                      e best))
                  (first entries) (rest entries))
          chosen (first chosen-entry)
          arb' (if thompson? (assoc arb :rng r) arb)
          info
          {:chosen chosen
           :means (into {} (map (fn [e] [(nth e 0) (double (nth e 1))]) entries))
           :vars (into {} (map (fn [e] [(nth e 0) (double (nth e 2))]) entries))
           :sds (into {} (map (fn [e] [(nth e 0) (Math/sqrt (max 0.0 (double (nth e 2))))]) entries))
           :precisions (into {}
                             (map (fn [e]
                                    [(nth e 0)
                                     (/ 1.0 (+ (double (nth e 2)) 1.0e-12))])
                                  entries))
           :scores (into {} (map (fn [e] [(nth e 0) (double (nth e 4))]) entries))}]
      [arb' info])))

(defn- copy-doubles ^doubles [^doubles a]
  (let [o (double-array (alength a))]
    (System/arraycopy a 0 o 0 (alength a))
    o))

(defn- forget-var
  "Forget one feature variance toward the prior variance by precision
  interpolation: tau' = gamma*tau + (1-gamma)/prior, v' = 1/tau'. Bounded by
  prior (v' in [v, prior] when v <= prior and prior > 0)."
  ^double [^double v ^double gamma ^double prior]
  (cond
    (== gamma 1.0) v
    (<= prior 0.0) 0.0
    (<= v 0.0) 0.0
    :else (/ (* v prior)
             (+ (* gamma prior) (* (- 1.0 gamma) v)))))

(defn observe
  "Observe reward y for active candidate id on its sparse active features.
  If forget != 1, first apply prior-returning precision forgetting to every
  feature variance of every active candidate (neglected candidates regain
  uncertainty; variances stay bounded by :prior-var); then exact diagonal
  Gaussian linear update on the observed candidate's active features."
  [arb id features y]
  (when-not (contains? (:active arb) id)
    (throw (ex-info "cannot observe inactive arbiter candidate" {:id id})))
  (let [w (long (:feature-width arb))
        fs (sparse-features features w)
        forget (double (:forget arb))
        prior (double (:prior-var arb))
        s2 (double (:sigma2 arb))
        yy (double y)
        active (if (== forget 1.0)
                 (:active arb)
                 (into {}
                       (for [[cid st] (:active arb)]
                         (let [^doubles oldv (:var st)
                               nv (double-array w)]
                           (dotimes [j w]
                             (aset nv j (forget-var (aget oldv j) forget prior)))
                           [cid (assoc st :var nv)]))))
        st (get active id)
        mu (copy-doubles (:mu st))
        var (copy-doubles (:var st))]
    (let [m (loop [i 0 acc 0.0]
              (if (< i (count fs))
                (recur (inc i) (+ acc (aget mu (long (nth fs i)))))
                acc))
          sum-v (loop [i 0 acc 0.0]
                  (if (< i (count fs))
                    (recur (inc i) (+ acc (aget var (long (nth fs i)))))
                    acc))
          denom (+ s2 sum-v)
          err (- yy m)]
      (doseq [j fs]
        (let [jj (long j)
              v (aget var jj)]
          (aset mu jj (+ (aget mu jj) (* (/ v denom) err)))
          (aset var jj (max 0.0 (* v (/ (+ s2 (- sum-v v)) denom))))))
      (-> arb
          (assoc :active active)
          (assoc-in [:active id] {:mu mu :var var})))))
