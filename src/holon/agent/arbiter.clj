(ns holon.agent.arbiter
  "Generic opt-in Bayesian priority arbiter over sparse binary features.

  Each active candidate has a diagonal Gaussian linear payoff model over
  features in [0, :feature-width) with active weight 1: per-feature posterior
  mean mu_j and variance v_j. Candidates can be added and retired dynamically
  with stable IDs and retained/restorable state; there is no fixed-K
  assumption. Existing engine defaults are untouched when the arbiter is not
  used.

  Ownership / read-purity contract:
  - Arbiter maps are immutable values. `select` (Thompson advances a fresh RNG
    array and returns arb') and `observe` return new arbiter maps without
    mutating the input arbiter or shared candidate maps; old arbs remain valid
    snapshots. `candidate-state`, `active-candidates`, `archived-candidates`
    are read-only and never mutate the arbiter.
  - Posterior state is stored sparsely per candidate:
    `{:feat {feature [mu variance timestamp]} :offset active-clock-offset}`
    for active candidates and `{:feat ... :local frozen-local-time}` for
    archived candidates. Features never touched have mean 0 and variance
    prior-var.
  - Forgetting is lazy and exact in closed form. Precision interpolation
    tau' = gamma*tau + (1-gamma)/prior applied dt times has closed form
    tau_dt = gamma^dt*tau + (1-gamma^dt)/prior, equivalently
    v_dt = v*prior / (gamma^dt*prior + (1-gamma^dt)*v). It is evaluated only
    for touched features at observe/select/candidate-state, never by scanning
    or copying all feature-width arrays per observe."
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
  {:feat {} :offset (long (:clock arb 0))})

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
     :clock 0
     :active {}
     :archived {}}))

(defn active-candidates
  "Active candidate ids in deterministic lowest-id order. Read-only."
  [arb]
  (sort-ids (keys (:active arb))))

(defn archived-candidates
  "Archived candidate ids in deterministic lowest-id order. Read-only."
  [arb]
  (sort-ids (keys (:archived arb))))

(defn migrate-legacy-state
  "Upgrade a decoded legacy v1 arbiter (dense :mu/:var arrays per candidate,
  no :clock) to the sparse per-feature representation with clock 0 and
  timestamps 0. Untouched features equal to prior variance are omitted; all
  non-prior entries retain exact mu/variance values. Idempotent for current
  sparse arbiters."
  [arb]
  (if-not (map? arb)
    arb
    (let [w (long (:feature-width arb 0))
          pv (double (:prior-var arb 0.0))
          dcls (Class/forName "[D")
          dense->sparse
          (fn [st active?]
            (if (:feat st)
              st
              (let [^doubles mu (:mu st)
                    ^doubles va (:var st)
                    m (min w (alength mu) (alength va))
                    feat (persistent!
                          (loop [j 0 acc (transient {})]
                            (if (< j m)
                              (let [muj (aget mu j)
                                    vj (aget va j)]
                                (recur (inc j)
                                       (if (or (not= muj 0.0) (not= vj pv))
                                         (assoc! acc j [muj vj 0])
                                         acc)))
                              acc)))]
                (if active?
                  {:feat feat :offset 0}
                  {:feat feat :local 0}))))]
      (if-let [active (:active arb)]
        (let [active' (into {} (for [[id st] active]
                                 [id (dense->sparse st true)]))
              archived' (into {} (for [[id st] (:archived arb {})]
                                   [id (dense->sparse st false)]))]
          (assoc arb :clock (long (or (:clock arb) 0))
                 :active active' :archived archived'))
        arb))))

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

(defn- forget-dt
  "Lazy per-feature forgetting by `dt` observes using the closed form of the
  precision interpolation (exact for dt=1 via forget-var)."
  ^double [^double v ^double gamma ^double prior ^long dt]
  (cond
    (== gamma 1.0) v
    (<= prior 0.0) 0.0
    (<= v 0.0) 0.0
    (<= dt 0) v
    (== v prior) prior
    (== dt 1) (forget-var v gamma prior)
    :else
    (let [gp (Math/pow gamma (double dt))]
      (if (== gp 0.0)
        prior
        (let [res (/ (* v prior)
                     (+ (* gp prior) (* (- 1.0 gp) v)))]
          (if (or (Double/isNaN res) (Double/isInfinite res))
            prior
            (let [lo (Math/min v prior)
                  hi (Math/max v prior)]
              (if (< res lo) lo (if (> res hi) hi res)))))))))

(defn candidate-state
  "Inspect candidate posterior state without mutating the arbiter. Returns
  {:id id :active? bool :mu [..] :var [..]}. Works for active or archived ids;
  throws for unknown ids. Archived candidates expose the frozen state at
  retirement; active untouched features expose lazily forgotten variances."
  [arb id]
  (let [active? (contains? (:active arb) id)
        st (or (get (:active arb) id) (get (:archived arb) id))]
    (when-not st
      (throw (ex-info "unknown arbiter candidate" {:id id})))
    (let [w (long (:feature-width arb))
          pv (double (:prior-var arb))
          forget (double (:forget arb))
          local (if active?
                  (- (long (:clock arb)) (long (:offset st)))
                  (long (:local st)))
          feat (:feat st)
          mu (double-array w)
          va (double-array w)]
      (dotimes [j w]
        (if-let [e (get feat j)]
          (do
            (aset mu j (double (nth e 0)))
            (aset va j (forget-dt (double (nth e 1)) forget pv
                                  (- local (long (nth e 2))))))
          (aset va j pv)))
      {:id id
       :active? active?
       :mu (vec mu)
       :var (vec va)})))

(defn add-candidate
  "Add an active candidate. Errors if id is already active. If id is archived,
  restore its retained posterior state exactly; otherwise initialize fresh
  mu_j=0, v_j=prior-var. Does not mutate the input arbiter."
  [arb id]
  (when (contains? (:active arb) id)
    (throw (ex-info "arbiter candidate already active" {:id id})))
  (if-let [st (get (:archived arb) id)]
    (let [clock (long (:clock arb))
          local (long (:local st))
          active-st {:feat (:feat st)
                     :offset (- clock local)}]
      (-> arb
          (assoc-in [:active id] active-st)
          (update :archived dissoc id)))
    (assoc-in arb [:active id] (fresh-state arb))))

(defn retire-candidate
  "Retire an active candidate. Default archives its state under the same id;
  option {:drop? true} discards it. Errors if id is not active. Does not
  mutate the input arbiter."
  ([arb id] (retire-candidate arb id {}))
  ([arb id opts]
   (when-not (contains? (:active arb) id)
     (throw (ex-info "arbiter candidate is not active" {:id id})))
   (let [st (get-in arb [:active id])]
     (if (:drop? opts)
       (update arb :active dissoc id)
       (let [local (- (long (:clock arb)) (long (:offset st)))
             archived-st {:feat (:feat st) :local local}]
         (-> arb
             (update :active dissoc id)
             (assoc-in [:archived id] archived-st)))))))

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
  :chosen :means :vars :sds :precisions :scores. Read-only on the input
  arbiter (greedy returns the same arbiter; Thompson returns arb' with a fresh
  RNG state array)."
  [arb features-by-id]
  (let [ids (active-candidates arb)]
    (when (empty? ids)
      (throw (ex-info "arbiter has no active candidates" {})))
    (let [w (long (:feature-width arb))
          forget (double (:forget arb))
          prior (double (:prior-var arb))
          clock (long (:clock arb))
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
                   feat (:feat st)
                   local (- clock (long (:offset st)))
                   fs (get fmap id)
                   k (count fs)
                   m (loop [i 0 acc 0.0]
                       (if (< i k)
                         (let [f (long (nth fs i))
                               e (get feat f)]
                           (recur (inc i)
                                  (+ acc (if e (double (nth e 0)) 0.0))))
                         acc))
                   pv (max 0.0
                           (loop [i 0 acc 0.0]
                             (if (< i k)
                               (let [f (long (nth fs i))
                                     e (get feat f)
                                     v (if e
                                         (forget-dt (double (nth e 1)) forget prior
                                                    (- local (long (nth e 2))))
                                         prior)]
                                 (recur (inc i) (+ acc v)))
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

(defn observe
  "Observe reward y for active candidate id on its sparse active features.
  If forget != 1, forgetting is applied lazily per feature in closed form only
  to the observed candidate's touched features; untouched candidates/features
  retain their stored variance+timestamp and are evaluated lazily at
  select/candidate-state (no W-length allocation/scan per observe). Then exact
  diagonal Gaussian linear update on the observed candidate's active
  features. Returns a new arbiter; does not mutate input arrays or maps."
  [arb id features y]
  (when-not (contains? (:active arb) id)
    (throw (ex-info "cannot observe inactive arbiter candidate" {:id id})))
  (let [w (long (:feature-width arb))
        fs (sparse-features features w)
        forget (double (:forget arb))
        prior (double (:prior-var arb))
        s2 (double (:sigma2 arb))
        yy (double y)
        new-clock (inc (long (:clock arb)))
        st (get-in arb [:active id])
        local (- new-clock (long (:offset st)))
        feat (:feat st)
        k (count fs)
        vbuf (double-array k)
        m (loop [i 0 acc 0.0]
            (if (< i k)
              (let [f (long (nth fs i))
                    e (get feat f)]
                (recur (inc i) (+ acc (if e (double (nth e 0)) 0.0))))
              acc))
        sum-v (loop [i 0 acc 0.0]
                (if (< i k)
                  (let [f (long (nth fs i))
                        e (get feat f)
                        v (if e
                            (forget-dt (double (nth e 1)) forget prior
                                       (- local (long (nth e 2))))
                            prior)]
                    (aset vbuf i v)
                    (recur (inc i) (+ acc v)))
                  acc))
        denom (+ s2 sum-v)
        err (- yy m)
        feat' (loop [i 0 fm feat]
                (if (< i k)
                  (let [f (long (nth fs i))
                        e (get feat f)
                        mu-f (if e (double (nth e 0)) 0.0)
                        v (aget vbuf i)
                        new-mu (+ mu-f (* (/ v denom) err))
                        new-v (max 0.0 (* v (/ (+ s2 (- sum-v v)) denom)))]
                    (recur (inc i) (assoc fm f [new-mu new-v local])))
                  fm))
        st' (assoc st :feat feat')]
    (-> arb
        (assoc :clock new-clock)
        (assoc-in [:active id] st'))))
