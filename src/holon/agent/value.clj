(ns holon.agent.value
  "TD(0)/TD(lambda) critic over sparse features: V(s) = sum_i w_i x_i.
  Weights are updated in place; the critic map carries optional TD(lambda)
  sparse eligibility traces and visit counts for visit-scaled steps.

  Ownership / read-purity contract:
  - Critic maps are single-owner mutable handles for learning calls.
    `learn-with-stats!` / `learn!` mutate `:weights`, `:visits` and the trace
    table arrays in place; an older critic map sharing those arrays is stale
    after a learning call. Clone arrays before retaining a snapshot.
  - Read functions (`estimate`, `td-error`, `trace-norm`, `trace-count`,
    `trace-entry`, `trace-contains?`, `trace-features`) never mutate the
    critic, its arrays, or the supplied feature arrays.
  - `clear-traces` returns a critic with an empty trace table without
    mutating the prior trace table (weights and step are untouched).

  Eligibility traces use a flat primitive sparse table:
    {:ids  long-array   ; slot -> feature id
     :slot long-array   ; feature id -> slot+1 (0 = absent), width n-inputs
     :vals double-array ; dense trace values, slot-major
     :ts   long-array   ; slot -> step timestamp
     :n    long}        ; active slot count
  An empty table is `{}`. There are no per-feature maps or map rebuilds per
  step; decay is applied lazily over dense slots."
  )

(set! *unchecked-math* true)

(def ^:private trace-cap 4096)
(def ^:private trace-prune 1e-5)

(defn make-critic
  "Create a critic. Options: :alpha (default 0.05), :gamma (default 1.0),
  :lambda (default 0.0 = TD(0), bit-identical and no trace state),
  :visit-kappa (default nil = off; C2 visit-scaled step),
  :step-normalize? (default true; divide the per-step alpha by max(1,|phi|)
  so dense SDR updates keep bounded effective gain; false opts into legacy
  unscaled per-bit updates)."
  ([n] (make-critic n {}))
  ([n {:keys [alpha gamma lambda visit-kappa step-normalize?]
       :or {alpha 0.05 gamma 1.0}}]
   (let [n (long n)
         lam (double (or lambda 0.0))
         _ (when-not (and (>= lam 0.0) (<= lam 1.0))
             (throw (ex-info "critic :lambda must be in [0,1]" {:lambda lambda})))
         _ (when (and visit-kappa (neg? (double visit-kappa)))
             (throw (ex-info "critic :visit-kappa must be non-negative"
                             {:visit-kappa visit-kappa})))
         c (cond-> {:n n
                    :weights (double-array n)
                    :alpha (double alpha)
                    :gamma (double gamma)}
             (pos? lam)
             (assoc :lambda lam :step 0 :traces {})
             (some? visit-kappa)
             (assoc :visit-kappa (double visit-kappa)
                    :visits (long-array n))
             (false? step-normalize?)
             (assoc :step-normalize? false))]
     c)))

;; --- flat primitive sparse trace table helpers -----------------------------------------

(defn- new-table [^long n-inputs]
  {:ids (long-array 8)
   :slot (long-array n-inputs)
   :vals (double-array 8)
   :ts (long-array 8)
   :n 0})

(defn- table? [t]
  (contains? t :n))

(defn- grow-table [table ^long need]
  (let [^longs ids (:ids table)
        cap (alength ids)]
    (if (<= need cap)
      table
      (let [newcap (loop [c (* cap 2)]
                     (if (< c need) (recur (* c 2)) c))
            n (long (:n table))
            nids (long-array newcap)
            nvals (double-array newcap)
            nts (long-array newcap)]
        (System/arraycopy ids 0 nids 0 n)
        (System/arraycopy ^doubles (:vals table) 0 nvals 0 n)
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

(defn- ensure-slot [table ^long f]
  (let [slot (long (lookup-slot table f))]
    (if (>= slot 0)
      [table slot]
      (let [n (long (:n table))
            table (grow-table table (inc n))
            slot n
            ^longs ids (:ids table)
            ^longs sm (:slot table)
            ^longs ts (:ts table)
            ^doubles vals (:vals table)]
        (aset ids slot f)
        (aset sm f (inc slot))
        (aset ts slot 0)
        (aset vals slot 0.0)
        [(assoc table :n (inc n)) slot]))))

;; --- public read-only trace inspection --------------------------------------------------

(defn trace-count
  "Number of stored sparse eligibility trace entries (active slots)."
  ^long [critic]
  (let [t (:traces critic)]
    (if (and t (table? t)) (long (:n t)) 0)))

(defn trace-contains?
  "True when feature `f` currently has a stored eligibility trace."
  [critic f]
  (let [t (:traces critic)]
    (and t (table? t) (>= (long (lookup-slot t (long f))) 0))))

(defn trace-entry
  "Read-only snapshot of the trace entry for feature `f`:
  `{:step t :v value}`, or nil when absent."
  [critic f]
  (let [t (:traces critic)]
    (when (and t (table? t))
      (let [slot (long (lookup-slot t (long f)))]
        (when (>= slot 0)
          {:step (long (aget ^longs (:ts t) slot))
           :v (double (aget ^doubles (:vals t) slot))})))))

(defn trace-features
  "Vector of feature ids with stored trace entries (table slot order)."
  [critic]
  (let [t (:traces critic)]
    (if (and t (table? t))
      (let [^longs ids (:ids t)
            n (long (:n t))]
        (vec (for [i (range n)] (aget ids i))))
      [])))

(defn- legacy-trace->table
  "Convert a pre-c1t.6 feature->{:step :v scalar} trace map to the flat table
  layout, preserving sorted feature/slot order and step timestamps."
  [legacy n-inputs]
  (let [entries (sort-by (comp long key) legacy)
        m (count entries)
        cap (loop [c 8] (if (< c m) (recur (* c 2)) c))
        ids (long-array cap)
        vals (double-array cap)
        ts (long-array cap)
        slot (long-array (long n-inputs))]
    (loop [i 0 xs entries]
      (if (seq xs)
        (let [[f e] (first xs)
              fi (long f)]
          (aset ids i fi)
          (aset vals i (double (or (:v e) 0.0)))
          (aset ts i (long (or (:step e) 0)))
          (when (and (>= fi 0) (< fi (long n-inputs)))
            (aset ^longs slot fi (inc i)))
          (recur (inc i) (rest xs)))
        nil))
    {:ids ids :slot slot :vals vals :ts ts :n m}))

(defn migrate-legacy-state
  "Upgrade a decoded legacy v1 critic (persistent map traces) to a flat
  primitive sparse trace table. Idempotent for current tables and empty maps;
  preserves values and step timestamps."
  [critic]
  (if-not (map? critic)
    critic
    (let [t (:traces critic)]
      (if (and (map? t) (seq t) (not (table? t)))
        (assoc critic :traces (legacy-trace->table t (long (:n critic 0))))
        critic))))

;; --- public read functions --------------------------------------------------------------

(defn estimate
  "V(s) for sparse feature bits `phi`. Read-only: does not mutate the critic
  or `phi`."
  ^double [{:keys [weights]} ^longs phi]
  (let [^doubles w weights]
    (loop [i 0 acc 0.0]
      (if (< i (alength phi))
        (recur (inc i) (+ acc (aget w (aget phi i))))
        acc))))

(defn td-error
  "r + gamma * (1 - done) * V(next) - V(s). Read-only."
  ^double [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [v (estimate critic phi)
        vn (if done? 0.0 (estimate critic next-phi))
        gamma (double (:gamma critic))]
    (+ reward (- (* gamma vn) v))))

(defn clear-traces
  "Empty a critic's TD(lambda) trace table at episode boundaries. Returns the
  critic unchanged (including no new keys) when TD(lambda) is off. Does not
  mutate the previous trace table; weights and step are preserved."
  [critic]
  (if (contains? critic :traces)
    (assoc critic :traces {})
    critic))

(defn trace-norm
  "L2 norm of the stored TD(lambda) trace table (0.0 when off). Read-only."
  ^double [critic]
  (let [t (:traces critic)]
    (if (and t (table? t))
      (let [^doubles vals (:vals t)
            n (long (:n t))]
        (Math/sqrt
         (loop [i 0 s 0.0]
           (if (< i n)
             (let [v (aget vals i)]
               (recur (inc i) (+ s (* v v))))
             s))))
      0.0)))

(defn- feature-alpha ^double [visits ^double alpha0 ^double kappa ^long f]
  (if visits
    (* alpha0 (+ 1.0 (/ kappa (+ 1.0 (double (aget ^longs visits f))))))
    alpha0))

(defn- scaled-alpha ^double [^double a ^double norm]
  (if (== norm 1.0) a (/ a norm)))

(defn- alpha-stats-map [n ^double mn ^double mx ^double sum]
  {:n n
   :min (if (pos? n) mn 0.0)
   :max (if (pos? n) mx 0.0)
   :mean (if (pos? n) (/ sum (double n)) 0.0)})

(defn- worse-value?
  "True when slot `i` is worse for trace-cap eviction than slot `j` using
  ascending key [(- |v|) feature-id] (worst is largest: smallest |v|, then
  largest feature id)."
  [^double vi ^long fi ^double vj ^long fj]
  (or (< vi vj) (and (== vi vj) (> fi fj))))

(defn- cap-table
  "Drop the worst excess entries when the sparse table exceeds trace-cap.
  Values in `vals` are already decayed/current."
  [table]
  (let [^longs ids (:ids table)
        ^doubles vals (:vals table)
        ^longs ts (:ts table)
        ^longs sm (:slot table)
        n0 (long (:n table))
        cap (long trace-cap)]
    (if (<= n0 cap)
      table
      (let [excess (- n0 cap)]
        (if (<= excess 8)
          (let [n (loop [n n0 k excess]
                    (if (zero? k)
                      n
                      (let [wi (loop [i 1 wi 0
                                      wabs (Math/abs (aget vals 0))
                                      wf (aget ids 0)]
                                 (if (< i n)
                                   (let [ab (Math/abs (aget vals i))
                                         f (aget ids i)]
                                     (if (worse-value? ab f wabs wf)
                                       (recur (inc i) i ab f)
                                       (recur (inc i) wi wabs wf)))
                                   wi))
                            removed (aget ids wi)
                            last (dec n)]
                        (aset sm removed 0)
                        (when (not= wi last)
                          (let [moved (aget ids last)]
                            (aset ids wi moved)
                            (aset vals wi (aget vals last))
                            (aset ts wi (aget ts last))
                            (aset sm moved (inc wi))))
                        (recur last (dec k)))))]
            (if (zero? n) {} (assoc table :n n)))
          ;; Large eviction batch: keep top cap by key [(- |v|) id].
          (let [order (sort-by (fn [slot]
                                 [(- (Math/abs (aget vals (long slot))))
                                  (aget ids (long slot))])
                               (range n0))
                keep-n cap
                kept (vec (take keep-n order))
                mark (long-array n0)]
            (doseq [slot kept] (aset mark (long slot) 1))
            (let [write (loop [read 0 write 0]
                          (if (< read n0)
                            (if (pos? (aget mark read))
                              (let [f (aget ids read)]
                                (when (not= write read)
                                  (aset ids write f)
                                  (aset vals write (aget vals read))
                                  (aset ts write (aget ts read)))
                                (aset sm f (inc write))
                                (recur (inc read) (inc write)))
                              (do
                                (aset sm (aget ids read) 0)
                                (recur (inc read) write)))
                            write))]
              (assoc table :n write))))))))

(defn learn-with-stats!
  "One critic update. Returns [critic' delta stats] where stats has
  :trace-norm (L2 norm of trace entries used for the update; 0 when TD(0))
  and :alpha-stats {:n :min :mean :max} over updated features. With lambda=0
  and visit-kappa off this is the exact TD(0) path and critic' is bit-identical
  to the input critic map.

  Mutates weights/visits and trace table arrays in place (single-owner
  contract); older critic maps are stale after this call. Read-only phi
  inputs are not modified."
  [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [delta (td-error critic phi reward next-phi done?)
        lambda (double (or (:lambda critic) 0.0))
        visits (:visits critic)
        kappa (double (or (:visit-kappa critic) 0.0))
        alpha0 (double (:alpha critic))
        ^doubles w (:weights critic)
        gamma (double (:gamma critic))
        nphi (alength phi)
        norm (if (false? (:step-normalize? critic))
               1.0
               (max 1.0 (double nphi)))
        eff-alpha0 (scaled-alpha alpha0 norm)]
    (if (and (<= lambda 0.0) (nil? visits))
      ;; Exact original TD(0) path (bit-identical, no trace/step state).
      (let [nphi (alength phi)]
        (dotimes [i nphi]
          (let [idx (aget phi i)]
            (aset w idx (+ (aget w idx) (* eff-alpha0 delta)))))
        [critic delta
         {:trace-norm 0.0
          :alpha-stats {:n nphi :min eff-alpha0 :mean eff-alpha0 :max eff-alpha0}}])
      (let [nphi (alength phi)]
        (if (pos? lambda)
          ;; TD(lambda): lazy-decay dense sparse-table traces, set active to 1,
          ;; update weights for every trace entry in slot order, then
          ;; prune/cap stored traces. Visits count only features active in the
          ;; current phi (matching TD(0)), not inactive decayed trace entries.
          (let [t (inc (long (or (:step critic) 0)))
                base (* gamma lambda)
                n-inputs (long (:n critic))
                old-t (or (:traces critic) {})
                table0 (if (table? old-t) old-t (new-table n-inputs))
                ^longs ids (:ids table0)
                ^doubles vals (:vals table0)
                ^longs ts (:ts table0)
                n0 (long (:n table0))]
            ;; 1. Lazily decay every stored entry to step t.
            (dotimes [i n0]
              (let [gap (- t (aget ts i))
                    factor (if (zero? gap) 1.0
                               (Math/pow base (double gap)))
                    v (* factor (aget vals i))]
                (aset vals i v)
                (aset ts i t)))
            ;; 2. Mark active features with value 1.0. Negative ts is a
            ;; temporary in-step active marker (t >= 1 always).
            (loop [table table0
                   i 0]
              (if (< i nphi)
                (let [f (long (aget phi i))
                      [table slot] (ensure-slot table f)]
                  (aset ^doubles (:vals table) slot 1.0)
                  (aset ^longs (:ts table) slot -1)
                  (recur table (inc i)))
                ;; 3. Update weights and accumulate stats in slot order.
                (let [^longs ids (:ids table)
                      ^doubles vals (:vals table)
                      ^longs ts (:ts table)
                      n (long (:n table))
                      {cnt' :n mn' :mn mx' :mx sum' :sum tsq :tsq}
                      (loop [i 0 cnt 0
                             mn Double/POSITIVE_INFINITY
                             mx Double/NEGATIVE_INFINITY
                             sum 0.0 tsq 0.0]
                        (if (< i n)
                          (let [f (aget ids i)
                                active? (< (aget ts i) 0)
                                e (aget vals i)
                                a (scaled-alpha (feature-alpha visits alpha0 kappa f)
                                                norm)
                                _ (when (and visits active?)
                                    (aset ^longs visits f
                                          (inc (aget ^longs visits f))))
                                _ (aset w f (+ (aget w f) (* a delta e)))
                                _ (when active? (aset ts i t))]
                            (recur (inc i)
                                   (inc cnt)
                                   (min mn a)
                                   (max mx a)
                                   (+ sum a)
                                   (+ tsq (* e e))))
                          {:n cnt :mn mn :mx mx :sum sum :tsq tsq}))
                      trace-norm (Math/sqrt (double tsq))
                      table1 (assoc table :n n)
                      ;; 4. Prune below trace-prune and cap at trace-cap.
                      table2 (let [^longs ids (:ids table1)
                                   ^doubles vals (:vals table1)
                                   ^longs ts (:ts table1)
                                   ^longs sm (:slot table1)
                                   write
                                   (loop [read 0 write 0]
                                     (if (< read n)
                                       (let [f (aget ids read)
                                             v (aget vals read)]
                                         (if (>= (Math/abs v) trace-prune)
                                           (do
                                             (when (not= write read)
                                               (aset ids write f)
                                               (aset vals write v)
                                               (aset ts write t))
                                             (aset sm f (inc write))
                                             (recur (inc read) (inc write)))
                                           (do
                                             (aset sm f 0)
                                             (recur (inc read) write))))
                                       write))]
                               (if (zero? write)
                                 {}
                                 (cap-table (assoc table1 :n write))))]
                  [(assoc critic :step t :traces table2) delta
                   {:trace-norm trace-norm
                    :alpha-stats (alpha-stats-map cnt' mn' mx' sum')}]))))
          ;; C2 only (TD(0) with per-feature visit-scaled step)
          (let [active (let [a (long-array nphi)]
                         (loop [i 0 k 0]
                           (if (< i nphi)
                             (let [f (long (aget phi i))
                                   seen? (loop [j 0]
                                           (if (< j k)
                                             (if (= f (aget a j)) true (recur (inc j)))
                                             false))]
                               (if seen?
                                 (recur (inc i) k)
                                 (do (aset a k f) (recur (inc i) (inc k)))))
                             (if (= k nphi) a (java.util.Arrays/copyOf a k)))))
                k (alength active)
                {cnt' :n mn' :mn mx' :mx sum' :sum}
                (loop [i 0 cnt 0
                       mn Double/POSITIVE_INFINITY
                       mx Double/NEGATIVE_INFINITY
                       sum 0.0]
                  (if (< i k)
                    (let [f (aget active i)
                          a (scaled-alpha (feature-alpha visits alpha0 kappa f)
                                          norm)
                          _ (aset ^longs visits f (inc (aget ^longs visits f)))
                          _ (aset w f (+ (aget w f) (* a delta)))]
                      (recur (inc i) (inc cnt)
                             (min mn a) (max mx a) (+ sum a)))
                    {:n cnt :mn mn :mx mx :sum sum}))]
            [critic delta
             {:trace-norm 0.0
              :alpha-stats (alpha-stats-map cnt' mn' mx' sum')}]))))))

(defn learn-with-state!
  "One update returning [critic' delta]; see learn-with-stats! for details."
  [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [[c d _] (learn-with-stats! critic phi reward next-phi done?)]
    [c d]))

(defn learn!
  "One TD(0)/TD(lambda) update; updates weights (and visits) in place and
  returns the TD error. For TD(lambda) prefer learn-with-state! so the
  returned critic map carrying updated traces is retained."
  ^double [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [[_ d _] (learn-with-stats! critic phi reward next-phi done?)]
    d))
