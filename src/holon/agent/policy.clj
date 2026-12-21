(ns holon.agent.policy
  "Per-group softmax actor over sparse features with eligibility traces and
  reward-modulated updates.

  For each action group g:
      logits_g[a] = sum_{i in phi} W_g[a, i]
      pi_g = softmax(logits_g / tau)
      trace_g[i, a] <- rho * (decay^gap * trace_g[i, a]
                              + (1[a = a*_g] - pi_g[a]))
      W_g[a, i] += eta * delta * trace_g[i, a]

  With mixed epsilon-greedy behavior b(a)=(1-eps)*pi(a)+eps/|A|, the new
  current-step increment uses the unclipped importance ratio rho_t=pi(a*_t)/b(a*_t)
  while carried eligibility traces (including inactive features via lazy
  rho-product history) use min(1, rho_t), so a low-probability exploratory
  action attenuates old traces and E_b[rho*(e_a*-pi)] = E_pi[e_a*-pi] (zero
  drift for constant advantage; no drift toward uniform) with ratio bounded by
  1/(1-eps). With epsilon 0/absent rho=1 and the update is the usual on-policy
  softmax policy gradient.

  Traces live in a bounded sparse table keyed by (group, feature) with one
  action-sized vector and a timestamp, decayed lazily by gamma*lambda per
  step. `act!` selects one action per group and updates traces; `update!`
  applies a scalar reward/TD delta to every trace entry's weights, advances
  entry timestamps to the current step, and prunes tiny or excess entries.
  Native kernels match the `*-pure!` references bit-for-bit. Policy values
  are single-owner mutable state: older policy maps/returned values are stale
  after `act!`/`update!` because weight and trace arrays mutate in place.
  Read functions (`probabilities`, `effective-tau`, `trace-count`,
  `trace-entry`, `trace-contains?`, `trace-features`) never mutate the policy,
  its arrays, or the supplied feature array. `clear-traces` replaces trace
  tables with `{}` without mutating prior tables.

  Sparse trace table layout per group (empty table is `{}`):
    {:ids  long-array   ; slot -> feature id
     :slot long-array   ; feature id -> slot+1 (0 = absent), width n-inputs
     :vals double-array ; dense action rows, slot-major (* capacity actions)
     :ts   long-array   ; slot -> step timestamp
     :n    long}        ; active slot count"
  (:require [holon.numeric :as numeric]
            [holon.rng :as rng]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

;; --- native kernels with pure references -----------------------------------------------

(defn logits-pure!
  [^doubles out ^doubles weights ^longs phi ^long n-inputs]
  (let [na (alength out)
        m (alength phi)]
    (dotimes [a na]
      (let [off (* (long a) n-inputs)]
        (loop [i 0 acc 0.0]
          (if (< i m)
            (recur (inc i) (+ acc (aget weights (+ off (aget phi i)))))
            (aset out a acc))))))
  nil)

(defn logits!
  [^doubles out ^doubles weights ^longs phi ^long n-inputs]
  (native [^doubles out ^doubles weights ^longs phi ^long n-inputs]
    (let [na (alength out)
          m (alength phi)]
      (dotimes [a na]
        (let [off (* a n-inputs)]
          (loop [i 0 acc 0.0]
            (if (< i m)
              (recur (inc i) (+ acc (aget weights (+ off (aget phi i)))))
              (aset out a acc))))))
    nil))

(defn softmax-pure!
  [^doubles out ^doubles logits ^double tau]
  (let [n (alength logits)
        mx (loop [i 0 m -1.7976931348623157E308]
             (if (< i n)
               (let [v (aget logits i)]
                 (recur (inc i) (if (> v m) v m)))
               m))
        total (loop [i 0 s 0.0]
                (if (< i n)
                  (let [e (Math/exp (/ (- (aget logits i) mx) tau))]
                    (aset out i e)
                    (recur (inc i) (+ s e)))
                  s))]
    (dotimes [i n]
      (aset out i (/ (aget out i) total))))
  nil)

(defn softmax!
  [^doubles out ^doubles logits ^double tau]
  (native [^doubles out ^doubles logits ^double tau]
    (let [n (alength logits)
          mx (loop [i 0 m -1.7976931348623157E308]
               (if (< i n)
                 (let [v (aget logits i)]
                   (recur (inc i) (if (> v m) v m)))
                 m))
          total (loop [i 0 s 0.0]
                  (if (< i n)
                    (let [e (Math/exp (/ (- (aget logits i) mx) tau))]
                      (aset out i e)
                      (recur (inc i) (+ s e)))
                    s))]
      (dotimes [i n]
        (aset out i (/ (aget out i) total))))
    nil))

(defn trace-step-pure!
  "Update `m` rows of action traces: row i <- factors[i] * row + (e_a* - probs)."
  [^doubles traces ^doubles factors ^doubles probs ^longs chosen ^long m ^long na]
  (let [a* (aget chosen 0)]
    (dotimes [i m]
      (let [f (aget factors i)
            off (* (long i) na)]
        (dotimes [a na]
          (let [idx (+ off a)
                g (if (= a a*) 1.0 0.0)]
            (aset traces idx
                  (+ (* f (aget traces idx)) (- g (aget probs a)))))))))
  nil)

(defn trace-step!
  [^doubles traces ^doubles factors ^doubles probs ^longs chosen ^long m ^long na]
  (native [^doubles traces ^doubles factors ^doubles probs ^longs chosen
           ^long m ^long na]
    (let [a* (aget chosen 0)]
      (dotimes [i m]
        (let [f (aget factors i)
              off (* i na)]
          (dotimes [a na]
            (let [idx (+ off a)
                  g (if (= a a*) 1.0 0.0)]
              (aset traces idx
                    (+ (* f (aget traces idx)) (- g (aget probs a)))))))))
    nil))

(defn trace-step-scaled-pure!
  "Update `m` rows of action traces with importance gain applied to both the
  carried trace and the new increment:
  row i <- gain * (factors[i] * row + (e_a* - probs))."
  [^doubles traces ^doubles factors ^doubles probs ^longs chosen ^long m ^long na
   ^double gain]
  (let [a* (aget chosen 0)]
    (dotimes [i m]
      (let [f (aget factors i)
            off (* (long i) na)]
        (dotimes [a na]
          (let [idx (+ off a)
                g (if (= a a*) 1.0 0.0)]
            (aset traces idx
                  (* gain (+ (* f (aget traces idx))
                             (- g (aget probs a))))))))))
  nil)

(defn trace-step-scaled!
  [^doubles traces ^doubles factors ^doubles probs ^longs chosen ^long m ^long na
   ^double gain]
  (native [^doubles traces ^doubles factors ^doubles probs ^longs chosen
           ^long m ^long na ^double gain]
    (let [a* (aget chosen 0)]
      (dotimes [i m]
        (let [f (aget factors i)
              off (* i na)]
          (dotimes [a na]
            (let [idx (+ off a)
                  g (if (= a a*) 1.0 0.0)]
              (aset traces idx
                    (* gain (+ (* f (aget traces idx))
                               (- g (aget probs a))))))))))
    nil))

(defn weight-update-pure!
  "weights[a * n-inputs + feature] += eta * delta * trace[slot, a]."
  [^doubles weights ^longs active ^doubles traces ^long n-inputs ^long na
   ^double eta ^double delta]
  (let [m (alength active)
        ed (* eta delta)]
    (dotimes [i m]
      (let [f (aget active i)
            off (* (long i) na)]
        (dotimes [a na]
          (let [idx (+ (* (long a) n-inputs) f)]
            (aset weights idx (+ (aget weights idx) (* ed (aget traces (+ off a))))))))))
  nil)

(defn weight-update!
  [^doubles weights ^longs active ^doubles traces ^long n-inputs ^long na
   ^double eta ^double delta]
  (native [^doubles weights ^longs active ^doubles traces ^long n-inputs
           ^long na ^double eta ^double delta]
    (let [m (alength active)
          ed (* eta delta)]
      (dotimes [i m]
        (let [f (aget active i)
              off (* i na)]
          (dotimes [a na]
            (let [idx (+ (* a n-inputs) f)]
              (aset weights idx
                    (+ (aget weights idx) (* ed (aget traces (+ off a))))))))))
    nil))

;; Slot-indexed variants update only the rows for active features phi without
;; copying rows into a temporary map/table.

(defn trace-step-slots-pure!
  "Update rows `slots[i]` of dense `traces`: row i <- factors[i] * row +
  (e_a* - probs)."
  [^doubles traces ^longs slots ^doubles factors ^doubles probs ^longs chosen
   ^long m ^long na]
  (let [a* (aget chosen 0)]
    (dotimes [i m]
      (let [f (aget factors i)
            off (* (long (aget slots i)) na)]
        (dotimes [a na]
          (let [idx (+ off a)
                g (if (= a a*) 1.0 0.0)]
            (aset traces idx
                  (+ (* f (aget traces idx)) (- g (aget probs a)))))))))
  nil)

(defn trace-step-slots!
  [^doubles traces ^longs slots ^doubles factors ^doubles probs ^longs chosen
   ^long m ^long na]
  (native [^doubles traces ^longs slots ^doubles factors ^doubles probs
           ^longs chosen ^long m ^long na]
    (let [a* (aget chosen 0)]
      (dotimes [i m]
        (let [f (aget factors i)
              off (* (long (aget slots i)) na)]
          (dotimes [a na]
            (let [idx (+ off a)
                  g (if (= a a*) 1.0 0.0)]
              (aset traces idx
                    (+ (* f (aget traces idx)) (- g (aget probs a)))))))))
    nil))

(defn trace-step-slots-scaled-pure!
  [^doubles traces ^longs slots ^doubles factors ^doubles probs ^longs chosen
   ^long m ^long na ^double gain]
  (let [a* (aget chosen 0)]
    (dotimes [i m]
      (let [f (aget factors i)
            off (* (long (aget slots i)) na)]
        (dotimes [a na]
          (let [idx (+ off a)
                g (if (= a a*) 1.0 0.0)]
            (aset traces idx
                  (* gain (+ (* f (aget traces idx))
                             (- g (aget probs a))))))))))
  nil)

(defn trace-step-slots-scaled!
  [^doubles traces ^longs slots ^doubles factors ^doubles probs ^longs chosen
   ^long m ^long na ^double gain]
  (native [^doubles traces ^longs slots ^doubles factors ^doubles probs
           ^longs chosen ^long m ^long na ^double gain]
    (let [a* (aget chosen 0)]
      (dotimes [i m]
        (let [f (aget factors i)
              off (* (long (aget slots i)) na)]
          (dotimes [a na]
            (let [idx (+ off a)
                  g (if (= a a*) 1.0 0.0)]
              (aset traces idx
                    (* gain (+ (* f (aget traces idx))
                               (- g (aget probs a))))))))))
    nil))

(defn weight-update-m-pure!
  "weights[a*n-inputs + active[i]] += eta*delta*traces[i*na + a] for i in
  [0,m). Allows passing capacity-sized `active`/`traces` arrays directly."
  [^doubles weights ^longs active ^doubles traces ^long m ^long n-inputs
   ^long na ^double eta ^double delta]
  (let [ed (* eta delta)]
    (dotimes [i m]
      (let [f (aget active i)
            off (* (long i) na)]
        (dotimes [a na]
          (let [idx (+ (* (long a) n-inputs) f)]
            (aset weights idx
                  (+ (aget weights idx) (* ed (aget traces (+ off a))))))))))
  nil)

(defn weight-update-m!
  [^doubles weights ^longs active ^doubles traces ^long m ^long n-inputs
   ^long na ^double eta ^double delta]
  (native [^doubles weights ^longs active ^doubles traces ^long m ^long n-inputs
           ^long na ^double eta ^double delta]
    (let [ed (* eta delta)]
      (dotimes [i m]
        (let [f (aget active i)
              off (* i na)]
          (dotimes [a na]
            (let [idx (+ (* a n-inputs) f)]
              (aset weights idx
                    (+ (aget weights idx) (* ed (aget traces (+ off a))))))))))
    nil))

;; --- policy state --------------------------------------------------------------------

(defn make-advantage-baseline
  "Initial R1 advantage-baseline state for a rolling median window of
  `window` TD errors (positive integer, default 101)."
  ([] (make-advantage-baseline 101))
  ([window]
   (let [w (long window)]
     (when-not (pos? w)
       (throw (ex-info "advantage-baseline window must be positive"
                       {:window window})))
     {:window w :history [] :baseline nil :last-advantage nil})))

(defn- median-of [xs]
  (let [sorted (vec (sort xs))
        n (count sorted)
        mid (quot n 2)]
    (if (not (zero? (mod n 2)))
      (double (nth sorted mid))
      (* 0.5 (+ (double (nth sorted (dec mid)))
                (double (nth sorted mid)))))))

(defn update-advantage-baseline
  "R1 baseline update. The baseline is the median of the PREVIOUS history
  (before inserting `delta`; middle value for odd count, mean of middle two
  for even), so it is action-independent. Advantage = delta - baseline;
  `delta` is then appended to the history capped at :window. The single
  warm-start step (empty history) uses baseline = delta and advantage = 0;
  that is the only action-dependent step."
  [{:keys [window history]} ^double delta]
  (let [w (long window)
        prev (vec history)
        baseline (if (empty? prev)
                   delta ; single warm-start step: advantage 0
                   (median-of prev))
        advantage (- delta baseline)
        hist0 (conj prev delta)
        hist (if (> (count hist0) w)
               (subvec hist0 (- (count hist0) w))
               hist0)]
    [{:window w :history hist :baseline baseline
      :last-advantage advantage}
     advantage]))

(defn make-advantage-scale
  "R3 advantage scale/clip state; fixed option keys :rate, :inner-clip,
  :floor, :clip (defaults 0.05, 3.0, 1.0, 5.0). Requires R1 baseline at
  make-policy."
  [opts]
  (when-not (map? opts)
    (throw (ex-info "advantage-scale must be a map" {:advantage-scale opts})))
  (let [rate (double (or (:rate opts) 0.05))
        inner-clip (double (or (:inner-clip opts) 3.0))
        floor (double (or (:floor opts) 1.0))
        clip (double (or (:clip opts) 5.0))]
    (when-not (and (pos? rate) (<= rate 1.0))
      (throw (ex-info "advantage-scale :rate must be in (0,1]" {:rate rate})))
    (when-not (and (pos? inner-clip) (pos? floor) (pos? clip))
      (throw (ex-info "advantage-scale clip/floor must be positive"
                      {:inner-clip inner-clip :floor floor :clip clip})))
    {:rate rate :inner-clip inner-clip :floor floor :clip clip
     :loc nil :s nil :samples 0 :last-advantage nil
     :last-scaled nil :last-clamped nil}))

(defn update-advantage-scale
  "Update R3 state with centered advantage `a`; returns [state' scaled] where
  scaled is clamped to [-clip, clip]. First sample warm-starts loc=a, s=|a|;
  later samples clip a to loc +/- inner-clip*max(floor,s), move loc toward
  clamped at :rate, EMA s toward |clamped| at :rate, then scaled =
  clamp(a / max(floor, s'), -clip, clip)."
  [state ^double a]
  (let [rate (double (:rate state))
        inner-clip (double (:inner-clip state))
        floor (double (:floor state))
        clip (double (:clip state))
        first? (nil? (:loc state))
        old-loc (double (or (:loc state) 0.0))
        old-s (double (or (:s state) 0.0))
        clamped (if first?
                  a
                  (let [robust (Math/max floor old-s)]
                    (Math/max (- old-loc (* inner-clip robust))
                              (Math/min (+ old-loc (* inner-clip robust)) a))))
        loc (if first? a (+ old-loc (* rate (- clamped old-loc))))
        s (if first? (Math/abs a)
              (+ (* (- 1.0 rate) old-s) (* rate (Math/abs clamped))))
        denom (Math/max floor s)
        scaled (Math/max (- clip) (Math/min clip (/ a denom)))]
    [(assoc state
            :loc loc :s s
            :samples (inc (long (or (:samples state) 0)))
            :last-advantage a
            :last-scaled scaled
            :last-clamped clamped)
     scaled]))

(defn make-policy
  "Create a policy over `groups` (action counts or {:id :actions maps}) and
  a sparse feature space of `n-inputs` bits. Options: :eta (learning rate),
  :lambda (trace decay), :gamma (discount for trace decay), :tau (softmax
  temperature), :trace-cap (max sparse trace entries per group),
  :trace-prune (drop entries whose max |trace| is below this after update),
  :advantage-baseline optional {:window w} R1 median TD-error baseline
  subtracted from the policy update only (default off),
  :advantage-scale optional R3 map {:rate :inner-clip :floor :clip}
  (requires :advantage-baseline; default off),
  :epsilon optional mixed epsilon-greedy behavior sampling in act! in [0,1]
  (default off/0; with probability epsilon choose a uniform random action per
  group, else sample from softmax logits/tau; reported :probs remain the
  softmax policy probabilities and traces accumulate the importance-weighted
  policy-gradient increment rho_c*(e_a*-pi) with V-trace/Retrace-style
  clipped ratio rho_c = min(1, pi(a*)/b(a*)) for mixed behavior b; the same
  clipped ratios scale carried/inactive traces through :rho-history),
  :tau-schedule optional {:start :end :decisions} linear tau annealing
  tau(n)=max(end, start-(start-end)*min(1,(n-1)/decisions)) for 1-based
  decision n (default off, fixed :tau),
  :step-normalize? default true divides the per-step eta by max(1,|phi|)
  from the latest act! (bounded effective gain on dense SDRs; false opts
  into legacy unscaled per-bit updates)."
  ([groups n-inputs] (make-policy groups n-inputs {}))
  ([groups n-inputs {:keys [eta lambda gamma tau trace-cap trace-prune
                            advantage-baseline advantage-scale epsilon
                            tau-schedule step-normalize?]
                     :or {eta 0.05 lambda 0.8 gamma 0.95 tau 1.0
                          trace-cap 4096 trace-prune 1e-5}}]
   (let [n (long n-inputs)
         _ (when (and (some? tau-schedule)
                      (not (and (map? tau-schedule)
                                (number? (:start tau-schedule))
                                (number? (:end tau-schedule))
                                (number? (:decisions tau-schedule))
                                (>= (double (:start tau-schedule)) 0.0)
                                (>= (double (:end tau-schedule)) 0.0)
                                (<= (double (:end tau-schedule))
                                    (double (:start tau-schedule)))
                                (pos? (long (:decisions tau-schedule))))))
             (throw (ex-info "invalid :tau-schedule" {:tau-schedule tau-schedule})))
         _ (when (and (some? epsilon)
                      (not (and (number? epsilon)
                                (>= (double epsilon) 0.0)
                                (<= (double epsilon) 1.0))))
             (throw (ex-info "policy :epsilon must be in [0,1]"
                             {:epsilon epsilon})))
         _ (when-not (pos? n)
             (throw (ex-info "policy n-inputs must be positive" {:n-inputs n})))
         _ (when (and advantage-baseline (not (map? advantage-baseline)))
             (throw (ex-info "advantage-baseline must be a map or nil/false"
                             {:advantage-baseline advantage-baseline})))
         _ (when (and advantage-scale (not (map? advantage-scale)))
             (throw (ex-info "advantage-scale must be a map or nil/false"
                             {:advantage-scale advantage-scale})))
         _ (when (and advantage-scale (not advantage-baseline))
             (throw (ex-info "advantage-scale requires advantage-baseline"
                             {:advantage-scale advantage-scale})))
         ab (when advantage-baseline
              (make-advantage-baseline (or (:window advantage-baseline) 101)))
         as (when advantage-scale (make-advantage-scale advantage-scale))
         gs (vec (map-indexed
                  (fn [i g]
                    (let [m (if (map? g) g {:actions g})
                          id (or (:id m) (keyword (str "group" (long i))))
                          na (long (:actions m))]
                      (when-not (pos? na)
                        (throw (ex-info "policy group needs positive :actions"
                                        {:group g})))
                      {:id id :actions na :weights (double-array (* na n))}))
                  groups))]
     (when-not (= (count gs) (count (distinct (map :id gs))))
       (throw (ex-info "duplicate policy group ids" {:ids (mapv :id gs)})))
     (cond-> {:n-inputs n
              :groups gs
              :traces (into {} (for [g gs] [(:id g) {}]))
              :step 0
              :eta (double eta)
              :lambda (double lambda)
              :gamma (double gamma)
              :tau (double tau)
              :trace-cap (long trace-cap)
              :trace-prune (double trace-prune)}
       ab (assoc :advantage-baseline ab)
       as (assoc :advantage-scale as)
       (some? epsilon) (assoc :epsilon (double epsilon))
       (and (some? epsilon) (pos? (double epsilon)))
       (assoc :rho-history {})
       (some? tau-schedule)
       (assoc :tau-schedule
              {:start (double (:start tau-schedule))
               :end (double (:end tau-schedule))
               :decisions (long (:decisions tau-schedule))})
       (false? step-normalize?)
       (assoc :step-normalize? false)))))

(defn effective-tau
  "Policy temperature for 1-based decision n; linear tau-schedule when set,
  otherwise fixed :tau. Default no-schedule path is unchanged."
  [policy n]
  (if-let [sched (:tau-schedule policy)]
    (let [start (double (:start sched))
          end (double (:end sched))
          decisions (double (max 1 (long (:decisions sched))))
          frac (min 1.0 (/ (double (max 0 (dec (long n)))) decisions))]
      (max end (- start (* (- start end) frac))))
    (double (:tau policy))))

(defn clear-traces
  "Return `policy` with every group's eligibility trace table emptied.
  Weights and `:step` are left untouched; used at episode boundaries so
  terminal reward updates cannot leak into the next episode's updates. Also
  resets per-step importance-ratio history when present."
  [policy]
  (cond-> (assoc policy :traces
                 (into {} (for [g (:groups policy)] [(:id g) {}])))
    (contains? policy :rho-history) (assoc :rho-history {})))

(defn- sample-action ^long [^doubles probs ^longs r]
  (let [n (alength probs)
        u (rng/next-double! r)]
    (loop [i 0 acc 0.0]
      (let [acc2 (+ acc (aget probs i))]
        (if (or (= i (dec n)) (< u acc2))
          i
          (recur (inc i) acc2))))))

(defn probabilities
  "Greedy-evaluation probabilities for each group at sparse features `phi`
  without updating traces or sampling. Returns a vector of double-arrays."
  [policy ^longs phi]
  (let [n (long (:n-inputs policy))
        tau (effective-tau policy (inc (long (:step policy))))
        soft? (> tau 0.0)]
    (mapv (fn [{:keys [actions weights]}]
            (let [na (long actions)
                  logits (double-array na)
                  probs (double-array na)
                  _ (logits! logits ^doubles weights phi n)]
              (if soft?
                (softmax! probs logits tau)
                (aset probs (numeric/argmax logits) 1.0))
              probs))
          (:groups policy))))

(defn- rho-cum [hist step]
  (or (get hist (long step)) {:log 0.0 :zero 0}))

(defn- rho-product-between
  "Product of per-step importance ratios over steps (s, e]; 1 when s >= e."
  ^double [hist s e]
  (let [s (long s) e (long e)]
    (if (>= s e)
      1.0
      (let [a (rho-cum hist s)
            b (get hist e)]
        (if (nil? b)
          1.0
          (if (not= (long (:zero a)) (long (:zero b)))
            0.0
            (Math/exp (- (double (:log b)) (double (:log a))))))))))

(defn- append-rho
  "Append the cumulative log of the *clipped* per-step importance ratio
  min(1, rho) at step t. Cumulative logs are non-positive and products are
  bounded <= 1, so carried traces cannot grow exponentially off-policy."
  [hist t ^double rho]
  (let [t (long t)
        prev (rho-cum hist (dec t))
        zero? (<= rho 0.0)
        cum {:log (if zero?
                    (double (:log prev))
                    (+ (double (:log prev)) (Math/log rho)))
             :zero (if zero?
                     (inc (long (:zero prev)))
                     (long (:zero prev)))}]
    (assoc hist t cum)))

(defn- compact-rho-history [rh t]
  (when rh
    (into {}
          (for [[gid hist] rh]
            [gid (if-let [cum (get hist (long t))]
                   {(long t) cum}
                   hist)]))))

;; --- flat primitive sparse trace table helpers -----------------------------------------

(defn- table? [t]
  (contains? t :n))

(defn- new-table [^long n-inputs ^long na]
  {:ids (long-array 8)
   :slot (long-array n-inputs)
   :vals (double-array (* 8 na))
   :ts (long-array 8)
   :n 0})

(defn- grow-table [table ^long need ^long na]
  (let [^longs ids (:ids table)
        cap (alength ids)]
    (if (<= need cap)
      table
      (let [newcap (loop [c (* cap 2)]
                     (if (< c need) (recur (* c 2)) c))
            n (long (:n table))
            nids (long-array newcap)
            nvals (double-array (* newcap na))
            nts (long-array newcap)]
        (System/arraycopy ids 0 nids 0 n)
        (System/arraycopy ^doubles (:vals table) 0 nvals 0 (* n na))
        (System/arraycopy ^longs (:ts table) 0 nts 0 n)
        (assoc table :ids nids :vals nvals :ts nts)))))

(defn- lookup-slot ^long [table ^long f]
  (if (and table (contains? table :slot) (>= f 0))
    (let [^longs sm (:slot table)]
      (if (< f (alength sm))
        (let [lp (aget sm f)]
          (if (pos? lp) (dec lp) -1))
        -1))
    -1))

(defn- ensure-slot [table ^long f ^long na]
  (let [slot (long (lookup-slot table f))]
    (if (>= slot 0)
      [table slot]
      (let [n (long (:n table))
            table (grow-table table (inc n) na)
            slot n
            ^longs ids (:ids table)
            ^longs sm (:slot table)
            ^longs ts (:ts table)
            ^doubles vals (:vals table)]
        (aset ids slot f)
        (aset sm f (inc slot))
        (aset ts slot 0)
        (let [off (* slot na)]
          (dotimes [a na]
            (aset vals (+ off a) 0.0)))
        [(assoc table :n (inc n)) slot]))))

(defn trace-count
  "Number of stored sparse trace entries for policy group `group-id`."
  ^long [policy group-id]
  (let [t (get (:traces policy) group-id)]
    (if (and t (table? t)) (long (:n t)) 0)))

(defn trace-contains?
  "True when field `feature` has a stored trace entry in group `group-id`."
  [policy group-id feature]
  (let [t (get (:traces policy) group-id)]
    (and t (table? t) (>= (long (lookup-slot t (long feature))) 0))))

(defn trace-entry
  "Read-only snapshot of the trace entry for feature in group:
  `{:step t :v [double ...]}`, or nil when absent."
  [policy group-id feature]
  (let [t (get (:traces policy) group-id)]
    (when (and t (table? t))
      (let [slot (long (lookup-slot t (long feature)))]
        (when (>= slot 0)
          (let [na (long (:actions (first (filter #(= group-id (:id %))
                                                 (:groups policy)))))
                off (* slot na)
                ^doubles vals (:vals t)]
            {:step (long (aget ^longs (:ts t) slot))
             :v (vec (for [a (range na)] (aget vals (+ off a))))}))))))

(defn trace-features
  "Vector of feature ids with stored trace entries in group `group-id`."
  [policy group-id]
  (let [t (get (:traces policy) group-id)]
    (if (and t (table? t))
      (let [^longs ids (:ids t)
            m (long (:n t))]
        (vec (for [i (range m)] (aget ids i))))
      [])))

(defn- legacy-trace->table
  "Convert a pre-c1t.6 feature->{:step :v double-array} trace map to the flat
  primitive table layout, preserving sorted feature/slot order and steps."
  [legacy n-inputs na]
  (let [entries (sort-by (comp long key) legacy)
        m (count entries)
        cap (loop [c 8] (if (< c m) (recur (* c 2)) c))
        ids (long-array cap)
        vals (double-array (* cap na))
        ts (long-array cap)
        slot (long-array (long n-inputs))
        dcls (Class/forName "[D")
        varr (fn [v]
               (cond
                 (instance? dcls v) v
                 (sequential? v) (double-array (map double v))
                 :else (double-array (repeat na (double (or v 0.0))))))]
    (loop [i 0 xs entries]
      (if (seq xs)
        (let [[f e] (first xs)
              fi (long f)
              arr (varr (:v e))
              off (* i na)]
          (aset ids i fi)
          (aset ts i (long (or (:step e) 0)))
          (dotimes [a na]
            (aset vals (+ off a) (aget ^doubles arr a)))
          (when (and (>= fi 0) (< fi (long n-inputs)))
            (aset ^longs slot fi (inc i)))
          (recur (inc i) (rest xs)))
        nil))
    {:ids ids :slot slot :vals vals :ts ts :n m}))

(defn migrate-legacy-state
  "Upgrade a decoded legacy v1 policy (persistent map traces) to flat
  primitive sparse trace tables. Idempotent for current tables and empty maps;
  preserves every feature's values and step timestamps."
  [policy]
  (if-not (map? policy)
    policy
    (let [traces (:traces policy)]
      (if-not (map? traces)
        policy
        (let [n (long (:n-inputs policy 0))
              actions-by-id (into {} (for [g (:groups policy)] [(:id g) (long (:actions g))]))
              traces' (reduce-kv
                       (fn [m gid t]
                         (let [na (long (get actions-by-id gid 0))]
                           (if (and na (pos? na) (map? t) (seq t)
                                    (not (table? t)))
                             (assoc m gid (legacy-trace->table t n na))
                             m)))
                       traces traces)]
          (assoc policy :traces traces'))))))

(defn- row-max-abs ^double [^doubles vals ^long off ^long na]
  (loop [a 0 mx 0.0]
    (if (< a na)
      (let [v (Math/abs (aget vals (+ off a)))]
        (recur (inc a) (if (> v mx) v mx)))
      mx)))

(defn- worse-policy?
  "True when slot i is worse than slot j under ascending key [(- mx) f]
  (smallest mx, tie largest feature id)."
  [^double mxi ^long fi ^double mxj ^long fj]
  (or (< mxi mxj) (and (== mxi mxj) (> fi fj))))

(defn- prune-cap-policy-table
  "Prune rows below `prune` (inclusive keep >=) and cap at `cap` entries by
  largest max-|trace| with deterministic feature-id tie break. Mutates table
  arrays in place and returns the updated table map or `{}` when empty."
  [table ^double prune ^long cap ^long na]
  (let [^longs ids (:ids table)
        ^doubles vals (:vals table)
        ^longs ts (:ts table)
        ^longs sm (:slot table)
        n0 (long (:n table))
        nw (loop [read 0 write 0]
             (if (< read n0)
               (let [f (aget ids read)
                     mx (row-max-abs vals (* (long read) na) na)]
                 (if (>= mx prune)
                   (do
                     (when (not= write read)
                       (aset ids write f)
                       (System/arraycopy vals (* (long read) na)
                                         vals (* (long write) na) na)
                       (aset ts write (aget ts read)))
                     (aset sm f (inc write))
                     (recur (inc read) (inc write)))
                   (do
                     (aset sm f 0)
                     (recur (inc read) write))))
               write))
        table1 (assoc table :n nw)]
    (if (<= nw cap)
      (if (zero? nw) {} table1)
      (let [excess (- nw cap)]
        (if (<= excess 8)
          (let [n (loop [n nw k excess]
                    (if (zero? k)
                      n
                      (let [wi (loop [i 1 wi 0
                                      wmx (row-max-abs vals 0 na)
                                      wf (aget ids 0)]
                                 (if (< i n)
                                   (let [mx (row-max-abs vals (* (long i) na) na)
                                         f (aget ids i)]
                                     (if (worse-policy? mx f wmx wf)
                                       (recur (inc i) i mx f)
                                       (recur (inc i) wi wmx wf)))
                                   wi))
                            removed (aget ids wi)
                            last (dec n)]
                        (aset sm removed 0)
                        (when (not= wi last)
                          (let [moved (aget ids last)]
                            (aset ids wi moved)
                            (System/arraycopy vals (* (long last) na)
                                              vals (* (long wi) na) na)
                            (aset ts wi (aget ts last))
                            (aset sm moved (inc wi))))
                        (recur last (dec k)))))]
            (if (zero? n) {} (assoc table1 :n n)))
          (let [mxarr (double-array nw)]
            (dotimes [i nw]
              (aset mxarr i (row-max-abs vals (* (long i) na) na)))
            (let [order (sort-by (fn [slot]
                                   [(- (aget mxarr (long slot)))
                                    (aget ids (long slot))])
                                 (range nw))
                  mark (long-array nw)]
              (doseq [slot (take cap order)]
                (aset mark (long slot) 1))
              (let [write (loop [read 0 write 0]
                            (if (< read nw)
                              (if (pos? (aget mark read))
                                (let [f (aget ids read)]
                                  (when (not= write read)
                                    (aset ids write f)
                                    (System/arraycopy vals (* (long read) na)
                                                      vals (* (long write) na) na)
                                    (aset ts write (aget ts read)))
                                  (aset sm f (inc write))
                                  (recur (inc read) (inc write)))
                                (do
                                  (aset sm (aget ids read) 0)
                                  (recur (inc read) write)))
                              write))]
                (if (zero? write) {} (assoc table1 :n write))))))))))

(defn act!
  "Select one action per group for sparse features `phi`. `rng` may be nil
  for greedy argmax; otherwise actions are sampled from the mixed behavior
  distribution (epsilon uniform, else softmax logits/tau). For epsilon > 0
  and a sampled action the new policy gradient increment is weighted by the
  unclipped ratio pi(a*)/b(a*) while the carried trace uses the clipped
  V-trace/Retrace-style ratio min(1, pi(a*)/b(a*)); inactive traces are
  lazily adjusted in update! using per-step clipped rho history.
  Also records :step-norm = max(1, |phi|) for update! step-size normalization
  unless :step-normalize? is false. Updates eligibility traces for the active
  features and returns [policy' {:actions [..] :probs [double-array ..]
  :logits [double-array ..]}]."
  [policy ^longs phi rng]
  ;; Mutates trace table arrays in place and returns the updated policy; older
  ;; policy values are stale after this call.
  (let [t (inc (long (:step policy)))
        n (long (:n-inputs policy))
        tau (effective-tau policy t)
        eps (double (or (:epsilon policy) 0.0))
        track? (pos? eps)
        rho-hist0 (when track? (or (:rho-history policy) {}))
        decay (* (double (:lambda policy)) (double (:gamma policy)))
        _ (when-not (and (>= decay 0.0) (<= decay 1.0))
            (throw (ex-info "lambda*gamma must be in [0,1]"
                            {:lambda (:lambda policy) :gamma (:gamma policy)})))
        m (alength phi)
        soft? (> tau 0.0)]
    (loop [gs (:groups policy)
           traces (:traces policy)
           rho-hist rho-hist0
           actions-out []
           probs-out []
           logits-out []]
      (if (seq gs)
        (let [{:keys [id weights] gactions :actions} (first gs)
              na (long gactions)
              ^doubles w weights
              logits (double-array na)
              _ (logits! logits w phi n)
              probs (double-array na)
              _ (if soft?
                  (softmax! probs logits tau)
                  (let [a* (numeric/argmax logits)]
                    (aset probs a* 1.0)))
              a* (cond
                   (nil? rng) (numeric/argmax probs)
                   (and (pos? eps) (< (rng/next-double! rng) eps))
                   (rng/next-int! rng na)
                   :else (sample-action probs rng))
              rho (if (and rng (pos? eps))
                    (let [pa (aget probs a*)
                          b (+ (* (- 1.0 eps) pa)
                               (/ eps (double na)))]
                      (if (pos? b) (/ pa b) 0.0))
                    1.0)
              rho-carry (min 1.0 rho)
              carry-ratio (if (pos? rho) (/ rho-carry rho) 0.0)
              hist-g (when track? (get rho-hist id {}))
              chosen (long-array [a*])
              old-table (get traces id {})
              table0 (if (table? old-table)
                       old-table
                       (if (pos? m) (new-table n na) old-table))
              slots (long-array m)
              factors (double-array m)
              [table k]
              (if (pos? m)
                (loop [table table0 i 0 k0 0]
                  (if (< i m)
                    (let [f (long (aget phi i))
                          [table slot] (ensure-slot table f na)
                          ^longs ts (:ts table)
                          s (aget ts slot)]
                      (if (== s t)
                        ;; Duplicate feature already processed this step.
                        (recur table (inc i) k0)
                        (let [factor (if (zero? s)
                                       1.0
                                       (let [gap (- t s)
                                             base (if (zero? gap) 1.0
                                                      (Math/pow decay (double gap)))
                                             rho-gap (if track?
                                                       (rho-product-between
                                                        hist-g s (dec t))
                                                       1.0)]
                                         (* base rho-gap carry-ratio)))]
                          (aset ^longs slots k0 slot)
                          (aset ^doubles factors k0 factor)
                          (aset ts slot t)
                          (recur table (inc i) (inc k0)))))
                    [table k0]))
                [table0 0])
              table (if (pos? k)
                      (let [^doubles vals (:vals table)]
                        (if (== rho 1.0)
                          (trace-step-slots! vals slots factors probs chosen
                                             (long k) na)
                          (trace-step-slots-scaled! vals slots factors probs chosen
                                                    (long k) na rho))
                        (assoc table :n (long (:n table))))
                      table0)
              new-table (if (zero? m) old-table table)
              rho-hist' (if track?
                          (assoc rho-hist id (append-rho hist-g t rho-carry))
                          rho-hist)]
          (recur (next gs)
                 (assoc traces id new-table)
                 rho-hist'
                 (conj actions-out a*)
                 (conj probs-out probs)
                 (conj logits-out logits)))
        [(cond-> (assoc policy :step t :traces traces)
           track? (assoc :rho-history rho-hist)
           (not (false? (:step-normalize? policy)))
           (assoc :step-norm (max 1 (long m))))
         {:actions actions-out :probs probs-out :logits logits-out}]))))

(defn- normalized-eta ^double [policy]
  (let [eta (double (:eta policy))]
    (if (false? (:step-normalize? policy))
      eta
      (let [norm (max 1.0 (double (or (:step-norm policy) 1)))]
        (if (== norm 1.0) eta (/ eta norm))))))

(defn update-with-stats!
  "Same update as `update!`, returning [policy' stats] where stats is
  {:advantage a :groups {group-id {:trace-norm ||trace||_2
  :update-norm ||delta W||_2}}}. Trace norm is measured after lazy decay on
  the trace entries used for the weight update; update norm is
  eta*|advantage|*trace-norm (exact L2 norm of delta W for the group).
  Mutates weight and trace table arrays in place (single-owner contract)."
  [policy ^double delta]
  (let [ab-state (:advantage-baseline policy)
        [policy advantage]
        (if ab-state
          (let [[ab' adv] (update-advantage-baseline ab-state delta)]
            [(assoc policy :advantage-baseline ab') adv])
          [policy delta])
        as-state (:advantage-scale policy)
        [policy signal scale-state]
        (if as-state
          (let [[as' scaled] (update-advantage-scale as-state advantage)]
            [(assoc policy :advantage-scale as') scaled as'])
          [policy advantage nil])
        t (long (:step policy))
        decay (* (double (:lambda policy)) (double (:gamma policy)))
        eta (normalized-eta policy)
        n (long (:n-inputs policy))
        prune (double (:trace-prune policy))
        cap (long (:trace-cap policy))
        rho-hist-all (:rho-history policy)
        step-scale (Math/abs (* eta signal))
        [traces group-stats]
        (loop [gs (:groups policy)
               traces (:traces policy)
               stats {}]
          (if (seq gs)
            (let [{:keys [id weights] gactions :actions} (first gs)
                  na (long gactions)
                  gtraces (get traces id {})
                  hist (when rho-hist-all (get rho-hist-all id))
                  m (if (and gtraces (table? gtraces))
                      (long (:n gtraces))
                      0)]
              (if (zero? m)
                (recur (next gs) traces
                       (assoc stats id {:trace-norm 0.0 :update-norm 0.0}))
                (let [^longs ids (:ids gtraces)
                      ^doubles vals (:vals gtraces)
                      ^longs ts (:ts gtraces)
                      trace-sq
                      (loop [i 0 sq 0.0]
                        (if (< i m)
                          (let [s (aget ts i)
                                gap (- t s)
                                base (Math/pow decay (double gap))
                                rho-gap (if hist
                                          (rho-product-between hist s t)
                                          1.0)
                                factor (* base rho-gap)
                                off (* (long i) na)
                                sq' (if (not= factor 1.0)
                                      (loop [a 0 sq sq]
                                        (if (< a na)
                                          (let [idx (+ off a)
                                                v (* factor (aget vals idx))]
                                            (aset vals idx v)
                                            (recur (inc a) (+ sq (* v v))))
                                          sq))
                                      (loop [a 0 sq sq]
                                        (if (< a na)
                                          (let [v (aget vals (+ off a))]
                                            (recur (inc a) (+ sq (* v v))))
                                          sq)))]
                            (aset ts i t)
                            (recur (inc i) sq'))
                          sq))
                      trace-norm (Math/sqrt trace-sq)
                      update-norm (* (double step-scale) trace-norm)]
                  (when (not= signal 0.0)
                    (weight-update-m! weights ids vals m n na eta signal))
                  (let [table' (prune-cap-policy-table
                                (assoc gtraces :n m) prune cap na)]
                    (recur (next gs) (assoc traces id table')
                           (assoc stats id {:trace-norm trace-norm
                                            :update-norm update-norm}))))))
            [traces stats]))
        policy' (assoc policy :traces traces)
        policy' (if (contains? policy :rho-history)
                  (assoc policy' :rho-history
                         (compact-rho-history (:rho-history policy) t))
                  policy')]
    [policy'
     {:advantage (double advantage)
      :update-signal (double signal)
      :advantage-scale-state scale-state
      :groups group-stats}]))

(defn update!
  "Apply reward/TD `delta` (or its R1 advantage when :advantage-baseline is
  enabled) to all trace entries: W += (eta/max(1,|phi|)) * delta * trace
  (unless :step-normalize? false for legacy unscaled updates). Decays traces
  lazily to the current step using clipped importance ratios, prunes entries
  below :trace-prune, and caps each group's sparse table at :trace-cap
  entries (dropping the smallest max-|trace| entries). Weights and trace
  tables update in place; returns policy' with updated traces and
  advantage-baseline state."
  [policy ^double delta]
  (first (update-with-stats! policy delta)))
