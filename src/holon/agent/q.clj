(ns holon.agent.q
  "Generic per-group linear Q(lambda) actor option for holon.agent:
  Watkins' Q(lambda) with sparse eligibility traces, epsilon-greedy argmax
  with decaying epsilon, tie lowest action index. Traces live in bounded
  per-group flat primitive sparse tables keyed by (action * n-inputs +
  feature) with lazy decay by gamma*lambda; strictly suboptimal
  (exploratory) actions cut the group's traces while tied actions do not.
  Per-step weight updates normalize eta by max(1, |phi|) (default
  :step-normalize? true; false opts into legacy unscaled per-bit updates).
  Traces are bounded per group by :trace-cap (dropping smallest max-|trace|
  entries) and :trace-prune. Targets use the composed learning reward passed
  by the loop/credit layer (needs/event shaping/credit apply). Opt-in; no
  defaults changed when unused.

  Ownership / read-purity contract:
  - Q actor maps are single-owner mutable handles for `update`: weights and
    sparse trace table arrays mutate in place, so older q maps sharing the
    actor's weights/traces are stale after an update. `act` advances the shared
    RNG state array in place (seeded stream semantics unchanged) and returns
    q' with updated counters/epsilon.
  - Read functions (`action-probabilities`, `trace-count`, `trace-entry`,
    `trace-contains?`, `trace-keys`) never mutate q, its weights/traces/RNG,
    or the supplied feature array.
  - `clear-traces` replaces each group's trace table with `{}` without
    mutating the previous table arrays; weights/epsilon/update step stay
    unchanged.

  Trace table layout (empty table is `{}`):
    {:ids    long-array   ; slot -> key (action * n-inputs + feature)
     :lookup long-array   ; key -> slot+1 (0 = absent), width actions*n-inputs
     :vals   double-array ; slot -> trace value
     :ts     long-array   ; slot -> step timestamp
     :n      long}        ; active slot count"
  (:refer-clojure :exclude [update])
  (:require [holon.numeric :as numeric]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def defaults
  {:eta 0.01 :lambda 0.8 :gamma 0.95 :epsilon 0.1
   :epsilon-min 0.02 :epsilon-decay 0.9995 :rng-seed 17
   :trace-cap 4096 :trace-prune 1e-12})

(def ^:private trace-prune 1e-12)

(defn make-q-actor
  [groups n-inputs opts]
  (let [seed (long (or (:rng-seed opts) (:seed opts) 17))
        opts (merge defaults opts)
        n (long n-inputs)
        eps (double (:epsilon opts))
        eps-min (double (:epsilon-min opts))
        eps-dec (double (:epsilon-decay opts))
        lam (double (:lambda opts))
        gam (double (:gamma opts))
        eta (double (:eta opts))
        cap (long (or (:trace-cap opts) 4096))
        prune (double (or (:trace-prune opts) trace-prune))]
    (when-not (pos? n)
      (throw (ex-info "q-actor n-inputs must be positive" {:n-inputs n})))
    (when-not (and (>= eps 0.0) (<= eps 1.0)
                   (>= eps-min 0.0) (<= eps-min eps)
                   (pos? eps-dec) (<= eps-dec 1.0))
      (throw (ex-info "q-actor epsilon options out of range" {:options opts})))
    (when-not (and (>= lam 0.0) (<= lam 1.0) (>= gam 0.0) (<= gam 1.0)
                   (pos? eta))
      (throw (ex-info "q-actor lambda/gamma/eta out of range" {:options opts})))
    (when-not (pos? cap)
      (throw (ex-info "q-actor :trace-cap must be positive" {:trace-cap cap})))
    (when-not (>= prune 0.0)
      (throw (ex-info "q-actor :trace-prune must be non-negative"
                      {:trace-prune prune})))
    (let [gs (vec (map-indexed
                   (fn [i g]
                     (let [m (if (map? g) g {:actions g})
                           id (or (:id m) (keyword (str "group" (long i))))
                           na (long (:actions m))]
                       (when-not (pos? na)
                         (throw (ex-info "q-actor group needs positive :actions" {:group g})))
                       {:id id :actions na
                        :w (double-array (* na n))
                        :tr {}}))
                   groups))]
      (when-not (= (count gs) (count (distinct (map :id gs))))
        (throw (ex-info "duplicate q-actor group ids" {:ids (mapv :id gs)})))
      (cond-> {:n-inputs n :groups gs
               :rng (rng/make-rng seed)
               :steps 0 :step 0 :epsilon eps :epsilon-min eps-min :epsilon-decay eps-dec
               :eta eta :lambda lam :gamma gam :rng-seed seed
               :trace-cap cap :trace-prune prune}
        (false? (:step-normalize? opts))
        (assoc :step-normalize? false)))))

(defn- q-values ^doubles [g ^longs phi n]
  (let [na (long (:actions g))
        ^doubles w (:w g)
        out (double-array na)]
    (dotimes [a na]
      (let [off (* a n)]
        (aset out a (loop [i 0 acc 0.0]
                      (if (< i (alength phi))
                        (recur (inc i) (+ acc (aget w (+ off (aget phi i)))))
                        acc)))))
    out))

(defn- sum-q ^double [^doubles w ^longs phi ^long n ^long a]
  (let [off (* a n)
        m (alength phi)]
    (loop [i 0 acc 0.0]
      (if (< i m)
        (recur (inc i) (+ acc (aget w (+ off (aget phi i)))))
        acc))))

(defn- max-q-direct ^double [^doubles w ^longs phi ^long n ^long na]
  (let [m (alength phi)
        q0 (loop [i 0 acc 0.0]
             (if (< i m)
               (recur (inc i) (+ acc (aget w (aget phi i))))
               acc))]
    (loop [a 1 mx q0]
      (if (< a na)
        (recur (inc a) (Math/max mx (sum-q w phi n a)))
        mx))))

(defn action-probabilities
  "Behavior probabilities per group for epsilon-greedy argmax (ties lowest
  index): epsilon/na uniform plus (1-epsilon) on the greedy action. Read-only:
  does not mutate q, weights/traces/RNG, or phi."
  [q ^longs phi]
  (let [n (long (:n-inputs q))
        eps (double (:epsilon q))]
    (mapv (fn [g]
            (let [na (long (:actions g))
                  qs (q-values g phi n)
                  best (numeric/argmax qs)
                  base (/ eps (double na))
                  probs (double-array na)]
              (dotimes [a na]
                (aset probs a (+ base (if (= a best) (- 1.0 eps) 0.0))))
              probs))
          (:groups q))))

(defn act
  "Epsilon-greedy argmax action selection; returns [q' action-indices].
  Advances the shared RNG state array in place (seeded stream semantics);
  does not mutate weights or traces."
  [q ^longs phi]
  (let [eps (double (:epsilon q))
        r (:rng q)
        n (long (:n-inputs q))
        q' (assoc q
                  :steps (inc (long (:steps q)))
                  :epsilon (max (double (:epsilon-min q))
                                (* eps (double (:epsilon-decay q)))))]
    [q'
     (mapv (fn [g]
             (let [na (long (:actions g))]
               (if (< (rng/next-double! r) eps)
                 (rng/next-int! r na)
                 (numeric/argmax (q-values g phi n)))))
           (:groups q))]))

;; --- flat primitive sparse trace table helpers -----------------------------------------

(defn- table? [t]
  (contains? t :n))

(defn- new-table [^long na ^long n-inputs]
  {:ids (long-array 8)
   :lookup (long-array (* na n-inputs))
   :vals (double-array 8)
   :ts (long-array 8)
   :n 0})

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

(defn- clear-table! [table]
  (when (table? table)
    (let [^longs ids (:ids table)
          ^longs lookup (:lookup table)
          n (long (:n table))]
      (loop [i 0]
        (if (< i n)
          (do (aset lookup (aget ids i) 0)
              (recur (inc i)))
          nil))))
  (if (table? table) (assoc table :n 0) table))

(defn- lookup-slot ^long [table ^long key]
  (if (and table (table? table) (>= key 0))
    (let [^longs lookup (:lookup table)]
      (if (< key (alength lookup))
        (let [lp (aget lookup key)]
          (if (pos? lp) (dec lp) -1))
        -1))
    -1))

(defn- trace-entry-slot [table ^long key]
  (let [slot (long (lookup-slot table key))]
    (if (>= slot 0)
      (let [^longs ids (:ids table)
            ^doubles vals (:vals table)
            ^longs ts (:ts table)]
        (when (= (aget ids slot) key)
          {:step (long (aget ts slot))
           :v (double (aget vals slot))}))
      nil)))

(defn trace-count
  "Number of stored sparse trace entries for group index `group-idx`."
  ^long [q group-idx]
  (let [g (nth (:groups q) (long group-idx))
        t (:tr g)]
    (if (and t (table? t)) (long (:n t)) 0)))

(defn trace-contains?
  "True when [action feature] has a stored trace in group `group-idx`."
  [q group-idx action feature]
  (let [g (nth (:groups q) (long group-idx))
        n (long (:n-inputs q))
        key (+ (* (long action) n) (long feature))
        t (:tr g)]
    (>= (long (lookup-slot t key)) 0)))

(defn trace-entry
  "Read-only snapshot `{:step t :v value}` for [action feature] in group
  `group-idx`, or nil when absent."
  [q group-idx action feature]
  (let [g (nth (:groups q) (long group-idx))
        n (long (:n-inputs q))
        key (+ (* (long action) n) (long feature))
        t (:tr g)]
    (trace-entry-slot t key)))

(defn trace-keys
  "Vector of stored [action feature] keys for group `group-idx` (slot order)."
  [q group-idx]
  (let [g (nth (:groups q) (long group-idx))
        n (long (:n-inputs q))
        t (:tr g)]
    (if (and t (table? t))
      (let [^longs ids (:ids t)
            m (long (:n t))]
        (vec (for [i (range m)
                   :let [key (aget ids i)]]
               [(quot key n) (mod key n)])))
      [])))

(defn- legacy-trace->table
  "Convert a pre-c1t.6 [action feature]->{:step :v scalar} trace map to the
  flat table layout keyed by action*n-inputs+feature, sorted by action then
  feature to match old deterministic weight-update order and steps."
  [legacy na n-inputs]
  (let [entries (sort-by (fn [[[a f] _]] [(long a) (long f)]) legacy)
        m (count entries)
        cap (loop [c 8] (if (< c m) (recur (* c 2)) c))
        ids (long-array cap)
        vals (double-array cap)
        ts (long-array cap)
        lookup (long-array (* (long na) (long n-inputs)))]
    (loop [i 0 xs entries]
      (if (seq xs)
        (let [[k e] (first xs)
              key (if (vector? k)
                    (+ (* (long (nth k 0)) (long n-inputs))
                       (long (nth k 1)))
                    (long k))]
          (aset ids i key)
          (aset vals i (double (or (:v e) 0.0)))
          (aset ts i (long (or (:step e) 0)))
          (when (and (>= key 0) (< key (alength lookup)))
            (aset ^longs lookup key (inc i)))
          (recur (inc i) (rest xs)))
        nil))
    {:ids ids :lookup lookup :vals vals :ts ts :n m}))

(defn migrate-legacy-state
  "Upgrade a decoded legacy v1 q actor (persistent map traces) to flat
  primitive sparse trace tables per group. Idempotent for current tables and
  empty maps; preserves keys/values/steps and sorted order."
  [q]
  (if-not (map? q)
    q
    (let [n (long (:n-inputs q 0))]
      (assoc q :groups
             (mapv (fn [g]
                     (let [t (:tr g)]
                       (if (and (map? t) (seq t) (not (table? t)))
                         (assoc g :tr (legacy-trace->table
                                       t (long (:actions g)) n))
                         g)))
                   (:groups q))))))

(defn- q-worse?
  "True when slot i is worse for cap eviction than slot j under ascending
  trace sort key [(- |v|) action feature] (worst is smallest |v|, then
  largest action/feature key)."
  [^double vi ^long ki ^double vj ^long kj]
  (or (< vi vj) (and (== vi vj) (> ki kj))))

(defn- cap-table [table ^long cap]
  (let [n0 (long (:n table))]
    (if (<= n0 cap)
      table
      (let [^longs ids (:ids table)
            ^doubles vals (:vals table)
            ^longs ts (:ts table)
            ^longs lookup (:lookup table)
            excess (- n0 cap)]
        (if (<= excess 4)
          (let [n (loop [n n0 k excess]
                    (if (zero? k)
                      n
                      (let [wi (loop [i 1 wi 0
                                      wabs (Math/abs (aget vals 0))
                                      wkey (aget ids 0)]
                                 (if (< i n)
                                   (let [ab (Math/abs (aget vals i))
                                         key (aget ids i)]
                                     (if (q-worse? ab key wabs wkey)
                                       (recur (inc i) i ab key)
                                       (recur (inc i) wi wabs wkey)))
                                   wi))
                            removed (aget ids wi)
                            last (dec n)]
                        (aset lookup removed 0)
                        (when (not= wi last)
                          (let [moved (aget ids last)]
                            (aset ids wi moved)
                            (aset vals wi (aget vals last))
                            (aset ts wi (aget ts last))
                            (aset lookup moved (inc wi))))
                        (recur last (dec k)))))]
            (if (zero? n) {} (assoc table :n n)))
          (let [order (sort-by (fn [slot]
                                 [(- (Math/abs (aget vals (long slot))))
                                  (aget ids (long slot))])
                               (range n0))
                kept (vec (take cap order))
                mark (long-array n0)]
            (doseq [slot kept] (aset mark (long slot) 1))
            (let [write (loop [read 0 write 0]
                          (if (< read n0)
                            (if (pos? (aget mark read))
                              (let [key (aget ids read)]
                                (when (not= write read)
                                  (aset ids write key)
                                  (aset vals write (aget vals read))
                                  (aset ts write (aget ts read)))
                                (aset lookup key (inc write))
                                (recur (inc read) (inc write)))
                              (do
                                (aset lookup (aget ids read) 0)
                                (recur (inc read) write)))
                            write))]
              (if (zero? write) {} (assoc table :n write)))))))))

(defn distinct-features
  "Distinct active feature ids in first-occurrence order, primitive array."
  ^longs [^longs phi]
  (let [m (alength phi)
        a (long-array m)]
    (loop [i 0 k 0]
      (if (< i m)
        (let [f (long (aget phi i))
              seen? (loop [j 0]
                      (if (< j k)
                        (if (= f (aget a j)) true (recur (inc j)))
                        false))]
          (if seen?
            (recur (inc i) k)
            (do (aset a k f) (recur (inc i) (inc k)))))
        (if (= k m) a (java.util.Arrays/copyOf a (int k)))))))

(defn trace-map->table
  "Convert EDN-safe nested trace map {action {feature value}} into a flat
  primitive sparse trace table with timestamp `ts` on existing entries."
  [trace-map ^long na ^long n-inputs ^long ts]
  (let [entries (vec (sort-by (fn [[a f _]] [(long a) (long f)])
                              (for [[a row] (or trace-map {})
                                    [f v] row
                                    :let [a (long a) f (long f) v (double v)]
                                    :when (not= 0.0 v)]
                                [a f v])))
        m (count entries)]
    (if (zero? m)
      {}
      (let [cap (loop [c 8] (if (< c m) (recur (* c 2)) c))
            ids (long-array cap)
            vals (double-array cap)
            ts-arr (long-array cap)
            lookup (long-array (* na n-inputs))]
        (loop [i 0 xs entries]
          (if (seq xs)
            (let [[a f v] (first xs)
                  _ (when-not (and (>= a 0) (< a na) (>= f 0) (< f n-inputs))
                      (throw (ex-info "trace map key out of range"
                                      {:action a :feature f :n-inputs n-inputs})))
                  key (+ (* a n-inputs) f)]
              (aset ids i key)
              (aset vals i v)
              (aset ts-arr i ts)
              (aset lookup key (inc i))
              (recur (inc i) (rest xs)))
            {:ids ids :lookup lookup :vals vals :ts ts-arr :n m}))))))

(defn table->trace-map
  "Convert a flat primitive sparse trace table back to an EDN-safe nested
  map {action {feature value}}, dropping entries at or below `prune`."
  [table ^long n-inputs ^double prune]
  (if (and table (table? table) (pos? (long (:n table 0))))
    (let [^longs ids (:ids table)
          ^doubles vals (:vals table)
          m (long (:n table))]
      (loop [i 0 out {}]
        (if (< i m)
          (let [key (aget ids i)
                v (aget vals i)]
            (if (> (Math/abs v) prune)
              (let [a (quot key n-inputs)
                    f (mod key n-inputs)]
                (let [row (get out a {})]
                  (recur (inc i) (assoc out a (assoc row f v)))))
              (recur (inc i) out)))
          out)))
    {}))

(defn update-group-sparse!
  "Shared primitive Watkins Q(lambda) update for one action group over dense
  weights `w` and sparse trace table `table`. Mutates `w` in place and returns
  {:table capped-table :delta td}. Mirrors `update` semantics: lazy trace
  decay by gamma*lambda, strictly suboptimal chosen action cuts traces before
  adding current features, trace-cap/prune enforced."
  [{:keys [w table phi active next-phi action reward done? gamma lambda eta
           n na t prune cap force-cut?]}]
  (let [^doubles w w
        ^longs phi phi
        ^longs active active
        ^longs next-phi next-phi
        a (long action)
        decay (* (double gamma) (double lambda))
        qsa (sum-q w phi n a)
        maxq (max-q-direct w phi n na)
        next-max (if done? 0.0 (max-q-direct w next-phi n na))
        delta (+ (double reward) (* (double gamma) next-max) (- qsa))
        cut? (or (boolean force-cut?) (< qsa maxq))
        old-tr (or table {})
        table0 (if (table? old-tr) old-tr (new-table na n))
        table1 (cond
                 cut? (clear-table! table0)
                 (== decay 1.0) table0
                 :else
                 (let [^longs ids (:ids table0)
                       ^doubles vals (:vals table0)
                       ^longs ts (:ts table0)
                       ^longs lookup (:lookup table0)
                       n0 (long (:n table0))
                       nw (loop [read 0 write 0]
                            (if (< read n0)
                              (let [key (aget ids read)
                                    gap (- (long t) (aget ts read))
                                    factor (if (zero? gap) 1.0
                                               (Math/pow decay (double gap)))
                                    v (* factor (aget vals read))]
                                (if (> (Math/abs v) (double prune))
                                  (do
                                    (when (not= write read)
                                      (aset ids write key))
                                    (aset vals write v)
                                    (aset ts write (long t))
                                    (aset lookup key (inc write))
                                    (recur (inc read) (inc write)))
                                  (do
                                    (aset lookup key 0)
                                    (recur (inc read) write))))
                              write))]
                   (assoc table0 :n nw)))
        table2 (loop [table table1
                      i 0]
                 (if (< i (alength active))
                   (let [f (aget active i)
                         key (+ (* a n) f)
                         ^longs lookup (:lookup table)
                         lp (aget lookup key)]
                     (if (pos? lp)
                       (let [slot (dec lp)
                             ^doubles vals (:vals table)
                             ^longs ts (:ts table)]
                         (aset vals slot (+ 1.0 (aget vals slot)))
                         (aset ts slot (long t))
                         (recur table (inc i)))
                       (let [n0 (long (:n table))
                             table (grow-table table (inc n0))
                             slot n0
                             ^longs ids (:ids table)
                             ^longs lookup (:lookup table)
                             ^doubles vals (:vals table)
                             ^longs ts (:ts table)]
                         (aset ids slot key)
                         (aset lookup key (inc slot))
                         (aset vals slot 1.0)
                         (aset ts slot (long t))
                         (recur (assoc table :n (inc n0))
                                (inc i)))))
                   table))
        _ (when (not= delta 0.0)
            (let [step (* (double eta) (double delta))
                  ^longs ids (:ids table2)
                  ^doubles vals (:vals table2)
                  m2 (long (:n table2))]
              (loop [i 0]
                (if (< i m2)
                  (let [idx (aget ids i)]
                    (aset w idx (+ (aget w idx)
                                   (* step (aget vals i))))
                    (recur (inc i)))
                  nil))))
        stored (let [tbl table2]
                 (if (zero? (long (:n tbl)))
                   {}
                   (cap-table tbl cap)))]
    {:table stored :delta delta}))

(defn update
  "Watkins' Q(lambda) update: lazily decay sparse traces by gamma*lambda,
  cut all traces for a group only when the chosen action is strictly
  suboptimal there (qsa < max Q, so tied actions do not cut), add current
  active features on the chosen action, then W += eta*delta*trace over all
  nonzero trace entries across all actions/features. Sparse trace tables are
  pruned below :trace-prune and capped at :trace-cap entries per group
  (dropping smallest max-|trace| entries deterministically). Optional `opts`
  map may carry {:eta effective-eta} to override the actor's :eta for this
  update. Weight updates are independent per [action feature] entry and run
  in flat slot order (no per-step key sort). Mutates weights and trace table
  arrays in place (single-owner contract); older q maps are stale. Returns q'."
  ([q ^longs phi action-indices reward next-phi done?]
   (update q phi action-indices reward next-phi done? nil))
  ([q ^longs phi action-indices reward next-phi done? opts]
   (let [gamma (double (:gamma q))
         lam (double (:lambda q))
         eta0 (double (if (and opts (number? (:eta opts)))
                        (:eta opts)
                        (:eta q)))
         n (long (:n-inputs q))
         m (alength phi)
         norm (if (false? (:step-normalize? q))
                1.0
                (max 1.0 (double m)))
         eta (if (== norm 1.0) eta0 (/ eta0 norm))
         t (inc (long (or (:step q) 0)))
         prune (double (or (:trace-prune q) trace-prune))
         cap (long (or (:trace-cap q) 4096))
         active (distinct-features phi)
         groups' (loop [gs (:groups q) acts action-indices out []]
                   (if (seq gs)
                     (let [g (first gs)
                           a (long (first acts))
                           na (long (:actions g))
                           res (update-group-sparse!
                                {:w (:w g) :table (:tr g) :phi phi :active active
                                 :next-phi next-phi :action a :reward reward
                                 :done? done? :gamma gamma :lambda lam :eta eta
                                 :n n :na na :t t :prune prune :cap cap})
                           stored (:table res)]
                       (recur (next gs) (rest acts)
                              (conj out (assoc g :tr stored))))
                     out))]
     (assoc q :step t :groups groups'))))

(defn clear-traces
  "Empty sparse eligibility traces at episode boundaries; weights/epsilon/
  update step unchanged. Replaces each group's trace table with `{}` without
  mutating prior trace table arrays."
  [q]
  (assoc q :groups (mapv #(assoc % :tr {}) (:groups q))))
