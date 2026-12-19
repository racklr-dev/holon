(ns holon.agent.policy
  "Per-group softmax actor over sparse features with eligibility traces and
  reward-modulated updates.

  For each action group g:
      logits_g[a] = sum_{i in phi} W_g[a, i]
      pi_g = softmax(logits_g / tau)
      trace_g[i, a] <- rho * (decay^gap * trace_g[i, a]
                              + (1[a = a*_g] - pi_g[a]))
      W_g[a, i] += eta * delta * trace_g[i, a]

  With mixed epsilon-greedy behavior b(a)=(1-eps)*pi(a)+eps/|A|, updates use
  per-decision importance weighting rho_t=pi(a*_t)/b(a*_t) on both the new
  trace increment and carried eligibility traces (including inactive features
  via lazy rho-product history), so a low-probability exploratory action
  attenuates old traces and E_b[rho*(e_a*-pi)] = E_pi[e_a*-pi] (zero drift for
  constant advantage; no drift toward uniform). With epsilon 0/absent rho=1
  and the update is the usual on-policy softmax policy gradient.

  Traces live in a bounded sparse table keyed by (group, feature) with one
  action-sized vector and a timestamp, decayed lazily by gamma*lambda per
  step. `act!` selects one action per group and updates traces; `update!`
  applies a scalar reward/TD delta to every trace entry's weights, advances
  entry timestamps to the current step, and prunes tiny or excess entries.
  Native kernels match the `*-pure!` references bit-for-bit. Policy values
  are single-owner mutable state: older policy maps/returned values are stale
  after `act!`/`update!` because weight and trace arrays mutate in place."
  (:require [holon.rng :as rng]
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
  policy-gradient increment rho*(e_a*-pi), rho=pi/b, for mixed behavior b),
  :tau-schedule optional {:start :end :decisions} linear tau annealing
  tau(n)=max(end, start-(start-end)*min(1,(n-1)/decisions)) for 1-based
  decision n (default off, fixed :tau)."
  ([groups n-inputs] (make-policy groups n-inputs {}))
  ([groups n-inputs {:keys [eta lambda gamma tau trace-cap trace-prune
                            advantage-baseline advantage-scale epsilon
                            tau-schedule]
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
               :decisions (long (:decisions tau-schedule))})))))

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

(defn- argmax ^long [^doubles probs]
  (let [n (alength probs)]
    (loop [i 1 bi 0 bv (aget probs 0)]
      (if (< i n)
        (let [v (aget probs i)]
          (recur (inc i) (if (> v bv) i bi) (if (> v bv) v bv)))
        bi))))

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
                (aset probs (argmax logits) 1.0))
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

(defn- append-rho [hist t ^double rho]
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

(defn act!
  "Select one action per group for sparse features `phi`. `rng` may be nil
  for greedy argmax; otherwise actions are sampled from the mixed behavior
  distribution (epsilon uniform, else softmax logits/tau). For epsilon > 0
  and a sampled action the trace update is importance-weighted by
  rho = pi(a*)/b(a*) applied to both the carried trace and the new policy
  gradient increment; inactive traces are lazily adjusted in update! using
  per-step rho history. Updates eligibility traces for the active features
  and returns [policy' {:actions [..] :probs [double-array ..] :logits
  [double-array ..]}]."
  [policy ^longs phi rng]
  ;; Mutates trace arrays in place and returns the updated policy; older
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
                  (let [a* (argmax logits)]
                    (aset probs a* 1.0)))
              a* (cond
                   (nil? rng) (argmax probs)
                   (and (pos? eps) (< (rng/next-double! rng) eps))
                   (rng/next-int! rng na)
                   :else (sample-action probs rng))
              rho (if (and rng (pos? eps))
                    (let [pa (aget probs a*)
                          b (+ (* (- 1.0 eps) pa)
                               (/ eps (double na)))]
                      (if (pos? b) (/ pa b) 0.0))
                    1.0)
              hist-g (when track? (get rho-hist id {}))
              chosen (long-array [a*])
              old-map (get traces id {})
              new-map (if (pos? m)
                        (let [trbuf (double-array (* (long m) na))
                              factors (double-array m)]
                          (dotimes [i m]
                            (let [f (aget phi i)
                                  entry (get old-map f)]
                              (if entry
                                (let [^doubles arr (:v entry)
                                      s (long (:step entry))
                                      gap (- t s)
                                      base (if (zero? gap) 1.0
                                               (Math/pow decay (double gap)))
                                      rho-gap (if track?
                                                (rho-product-between
                                                 hist-g s (dec t))
                                                1.0)]
                                  (aset factors i (* base rho-gap))
                                  (System/arraycopy arr 0 trbuf (* (long i) na) na))
                                (aset factors i 1.0))))
                          (if (== rho 1.0)
                            (trace-step! trbuf factors probs chosen m na)
                            (trace-step-scaled! trbuf factors probs chosen m na rho))
                          (loop [i 0 nm old-map]
                            (if (< i m)
                              (let [f (aget phi i)
                                    entry (get old-map f)
                                    ^doubles arr (if entry (:v entry)
                                                     (double-array na))]
                                (System/arraycopy trbuf (* (long i) na) arr 0 na)
                                (recur (inc i) (assoc nm f {:step t :v arr})))
                              nm)))
                        old-map)
              rho-hist' (if track?
                          (assoc rho-hist id (append-rho hist-g t rho))
                          rho-hist)]
          (recur (next gs)
                 (assoc traces id new-map)
                 rho-hist'
                 (conj actions-out a*)
                 (conj probs-out probs)
                 (conj logits-out logits)))
        [(cond-> (assoc policy :step t :traces traces)
           track? (assoc :rho-history rho-hist))
         {:actions actions-out :probs probs-out :logits logits-out}]))))

(defn- max-abs ^double [^doubles a]
  (let [n (alength a)]
    (loop [i 0 mx 0.0]
      (if (< i n)
        (let [v (Math/abs (aget a i))]
          (recur (inc i) (if (> v mx) v mx)))
        mx))))

(defn update-with-stats!
  "Same update as `update!`, returning [policy' stats] where stats is
  {:advantage a :groups {group-id {:trace-norm ||trace||_2
  :update-norm ||delta W||_2}}}. Trace norm is measured after lazy decay on
  the trace entries used for the weight update; update norm is
  eta*|advantage|*trace-norm (exact L2 norm of delta W for the group)."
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
        eta (double (:eta policy))
        n (long (:n-inputs policy))
        prune (double (:trace-prune policy))
        cap (long (:trace-cap policy))
        rho-hist-all (:rho-history policy)
        step-scale (Math/abs (* eta signal))]
    (let [[traces group-stats]
          (loop [gs (:groups policy)
                 traces (:traces policy)
                 stats {}]
            (if (seq gs)
              (let [{:keys [id weights] gactions :actions} (first gs)
                    na (long gactions)
                    gtraces (get traces id {})
                    hist (when rho-hist-all (get rho-hist-all id))
                    feats (vec (sort (keys gtraces)))
                    m (count feats)]
                (if (zero? m)
                  (recur (next gs) traces
                         (assoc stats id {:trace-norm 0.0 :update-norm 0.0}))
                  (let [active (long-array m)
                        flat (double-array (* (long m) na))
                        infos (loop [i 0 infos []]
                                (if (< i m)
                                  (let [f (long (nth feats i))
                                        entry (get gtraces f)
                                        ^doubles arr (:v entry)
                                        s (long (:step entry))
                                        gap (- t s)
                                        base (Math/pow decay (double gap))
                                        rho-gap (if hist
                                                  (rho-product-between hist s t)
                                                  1.0)
                                        factor (* base rho-gap)]
                                    (when (not= factor 1.0)
                                      (dotimes [a na]
                                        (aset arr a (* factor (aget arr a)))))
                                    (System/arraycopy arr 0 flat (* (long i) na) na)
                                    (aset active i f)
                                    (recur (inc i)
                                           (conj infos [f {:step t :v arr} (max-abs arr)])))
                                  infos))
                        trace-sq (loop [i 0 s 0.0]
                                   (if (< i (alength flat))
                                     (let [v (aget flat i)]
                                       (recur (inc i) (+ s (* v v))))
                                     s))
                        trace-norm (Math/sqrt trace-sq)
                        update-norm (* (double step-scale) trace-norm)]
                    (when (not= signal 0.0)
                      (weight-update! weights active flat n na eta signal))
                    (let [kept (filterv (fn [[_ _ mx]] (>= (double mx) prune)) infos)
                          kept (if (> (count kept) cap)
                                 (vec (take cap (sort-by (fn [[f _ mx]]
                                                           [(- (double mx)) (long f)])
                                                         kept)))
                                 kept)
                          nm (into {} (map (fn [[f e _]] [f e])) kept)]
                      (recur (next gs) (assoc traces id nm)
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
        :groups group-stats}])))

(defn update!
  "Apply reward/TD `delta` (or its R1 advantage when :advantage-baseline is
  enabled) to all trace entries: W += eta * delta * trace. Decays traces
  lazily to the current step, prunes entries below :trace-prune, and caps
  each group's sparse table at :trace-cap entries (dropping the smallest
  max-|trace| entries). Weights are updated in place; returns policy' with
  updated traces and advantage-baseline state."
  [policy ^double delta]
  (first (update-with-stats! policy delta)))
