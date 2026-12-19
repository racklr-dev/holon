(ns holon.region.affinity
  "Sparse affinity graph with EMA updates, bounded pair generation, lazy decay
  and an analytic due-event scheduler for active-edge hysteresis."
  (:require [holon.region.ids :as ids]))

(set! *unchecked-math* true)

(def alpha-co 0.05)
(def alpha-decay 0.001)
(def prune-threshold 0.005)
(def degree-cap 16)
(def touch-cap 64)
(def membership-patience 20)
(def a-enter 0.30)
(def a-exit 0.10)
(def decay-base 0.999)

(defn canonical-pair [a b]
  (if (<= (compare (pr-str a) (pr-str b)) 0) [a b] [b a]))

(def ^:private decay-pow-table
  (let [a (double-array 4097)]
    (dotimes [i 4097]
      (aset ^doubles a i (Math/pow (double decay-base) (double i))))
    a))

(defn- decay-pow
  "Bit-identical 0.999^dt via a precomputed Math/pow table for common non-
  negative integer dt, falling back to Math/pow beyond the table."
  [^long dt]
  (if (and (>= dt 0) (< dt 4097))
    (aget ^doubles decay-pow-table (int dt))
    (Math/pow decay-base (double dt))))

(defn effective-pow ^double [dt] (decay-pow (long dt)))

(defn effective-a
  "Effective affinity at event t from a stored edge map."
  [edge t]
  (let [dt (- (long t) (long (:last edge 1)))]
    (if (>= dt 0)
      (if (zero? dt)
        (double (get edge :a 0.0))
        (* (double (get edge :a 0.0)) (decay-pow dt)))
      (double (get edge :a 0.0)))))

(defn make-graph []
  (with-meta {:edges {} :adj {} :due {} :version 0 :promotions [] :evictions []}
    {::topology 0 ::candidate-cache {}}))

(defn bump-topology
  "Invalidate cached pair-topology-dependent views after an external edge map
  topology change."
  [aff]
  (let [m (or (meta aff) {})]
    (with-meta aff (assoc m
                          ::topology (inc (long (get m ::topology 0)))
                          ::candidate-cache {}))))

(defn- pair-compare [p q]
  (let [c (compare (pr-str (first p)) (pr-str (first q)))]
    (if (zero? c) (compare (pr-str (second p)) (pr-str (second q))) c)))

(defn- add-scheduled [aff edge pair due-event kind version]
  (update-in aff [:due due-event] (fnil conj [])
             {:pair pair :kind kind :version version :due due-event}))

(defn- unschedule [aff pair]
  (let [edge (get-in aff [:edges pair])
        sched (:scheduled edge)]
    (if (seq sched)
      (let [due (reduce (fn [d [ev kind ver]]
                          (let [entries (get d ev)
                                kept (vec (remove #(and (= pair (:pair %))
                                                        (= kind (:kind %))
                                                        (= ver (:version %)))
                                                  entries))]
                            (if (seq kept) (assoc d ev kept) (dissoc d ev))))
                        (:due aff) sched)]
        (assoc (assoc aff :due due)
               :edges (assoc-in (:edges aff) [pair :scheduled] [])))
      aff)))

(defn- local-remove-adj [adj a b]
  (let [sa (disj (get adj a #{}) b)
        adj (if (seq sa) (assoc adj a sa) (dissoc adj a))
        sb (disj (get adj b #{}) a)]
    (if (seq sb) (assoc adj b sb) (dissoc adj b))))

(defn- remove-edge [aff pair]
  (if (get-in aff [:edges pair])
    (let [aff (unschedule aff pair)
          [a b] pair]
      (-> aff
          (assoc :edges (dissoc (:edges aff) pair)
                 :adj (local-remove-adj (:adj aff) a b))
          bump-topology))
    aff))

(defn- add-adj [adj pair]
  (let [[a b] pair]
    (-> adj (update a (fnil conj #{}) b) (update b (fnil conj #{}) a))))

(defn- worst-incident-edge
  "Return [pair edge neighbor] for v's incident edge with smallest current
  effective affinity at t, tie lexicographically largest neighbor column ID."
  [edges adj v t]
  (reduce (fn [[best-pair best-eff best-nb] nb]
            (let [pair (canonical-pair v nb)
                  e (get edges pair)]
              (if-not e
                [best-pair best-eff best-nb]
                (let [eff (double (effective-a e t))]
                  (cond
                    (nil? best-pair) [pair eff nb]
                    (< eff best-eff) [pair eff nb]
                    (and (= eff best-eff)
                         (pos? (compare (pr-str nb) (pr-str best-nb))))
                    [pair eff nb]
                    :else [best-pair best-eff best-nb])))))
          [nil 0.0 nil]
          (get adj v #{})))

(defn- enforce-degree-cap-all [aff t]
  (let [verts (ids/sorted-ids (vec (keys (:adj aff))))]
    (loop [vs verts aff aff]
      (if-let [v (first vs)]
        (if (> (count (get-in aff [:adj v] #{})) (long degree-cap))
          (let [[wp] (worst-incident-edge (:edges aff) (:adj aff) v t)]
            (if wp
              (recur vs
                     (-> aff
                         (assoc :evictions
                                (conj (:evictions aff)
                                      {:pair wp :event (long t) :kind :evict}))
                         (remove-edge wp)))
              (recur (rest vs) aff)))
          (recur (rest vs) aff))
        aff))))

(defn first-k [pred-fn a]
  ;; smallest k >= 0 with pred? a*(0.999^k); returns nil if not found <= 200000
  (loop [k 0 raw (double a)]
    (if (pred-fn raw)
      k
      (if (> k 200000)
        nil
        (recur (inc k) (* raw decay-base))))))

(def ^:private log-decay (Math/log (double decay-base)))

(defn- exact-first-k-threshold
  "Reference O(k) repeated-multiply search for boundary fallback."
  [a threshold strict?]
  (loop [k 0 raw (double a)]
    (if (if strict? (< raw (double threshold)) (<= raw (double threshold)))
      k
      (if (> k 200000)
        nil
        (recur (inc k) (* raw decay-base))))))

(defn- first-k-threshold
  "Analytically locate first k with a*0.999^k (< or <=) threshold. Falls back
  to the exact repeated-multiply loop near the decision boundary so results are
  identical to iterating."
  [a threshold strict?]
  (let [a (double a)
        threshold (double threshold)]
    (if (if strict? (< a threshold) (<= a threshold))
      0
      (if (or (not (pos? a)) (not (pos? threshold)))
        (exact-first-k-threshold a threshold strict?)
        (let [ratio (/ (Math/log (/ threshold a)) log-decay)
              k0 (if strict?
                   (long (+ (Math/floor ratio) 1.0))
                   (long (Math/ceil ratio)))
              k0 (max 0 k0)]
          (if (> k0 200001)
            nil
            (let [raw-at (fn [k] (* a (decay-pow (long k))))
                  near? (fn [v] (<= (Math/abs (- (double v) threshold))
                                    (* threshold 1.0e-10)))
                  v0 (raw-at k0)]
              (if (or (near? v0)
                      (and (> k0 0) (near? (raw-at (dec k0))))
                      (near? (raw-at (inc k0))))
                (exact-first-k-threshold a threshold strict?)
                (let [ok? (fn [v] (if strict? (< v threshold) (<= v threshold)))
                      k1 (loop [k k0]
                           (if (and (> k 0) (ok? (raw-at (dec k))))
                             (recur (dec k))
                             k))
                      k2 (loop [k k1]
                           (if (ok? (raw-at k))
                             k
                             (if (> k 200000) nil (recur (inc k)))))]
                  k2)))))))))

(defn- first-below-enter [a]
  (first-k-threshold a a-enter true))

(defn- first-at-or-below-exit [a]
  (first-k-threshold a a-exit false))

(defn- cached-exit-k [kcache a]
  (if kcache
    (let [e (find @kcache a)]
      (if e
        (val e)
        (let [res (first-at-or-below-exit a)]
          (vswap! kcache assoc a res)
          res)))
    (first-at-or-below-exit a)))

(defn- schedule-plan
  "Pure scheduling plan for an edge at event t. Returns [edge' additions] where
  additions is a vector of [due-event kind version] entries to schedule."
  ([edge t] (schedule-plan edge t nil))
  ([edge t kcache]
   (let [version (long (:version edge))
         a (double (effective-a edge t))
         active? (:active? edge)]
     (if active?
       (let [start (:evict-start edge)]
         (if (<= a a-exit)
           (let [s (or start (long t))
                 completion (+ s (dec membership-patience))]
             (if (< t completion)
               (let [sched [[completion :evict-complete version]]]
                 [(assoc edge :evict-start s :promote-start nil :scheduled sched)
                  sched])
               [(assoc edge :evict-start s :promote-start nil :scheduled []) []]))
           (let [k (cached-exit-k kcache a)]
             (if k
               (let [d (+ (long t) (long k))
                     sched [[d :evict-cross version]]]
                 [(assoc edge :evict-start nil :promote-start nil :scheduled sched)
                  sched])
               [(assoc edge :evict-start nil :promote-start nil :scheduled []) []]))))
       (if (>= a a-enter)
         (let [s (or (:promote-start edge) (long t))
               completion (+ s (dec membership-patience))
               fail-k (first-below-enter a)
               fail-due (when fail-k (+ (long t) (long fail-k)))
               sched (cond-> []
                       (< t completion) (conj [completion :promote-complete version])
                       fail-due (conj [fail-due :promote-fail version]))]
           [(assoc edge :promote-start s :evict-start nil :scheduled sched) sched])
         [(assoc edge :promote-start nil :evict-start nil :scheduled []) []])))))

(defn- schedule-edge
  "Return [aff edge] with due entries for future events > t (or >=? t current)."
  [aff edge pair t]
  (let [[edge' additions] (schedule-plan edge t)
        aff (reduce (fn [a [ev kind ver]]
                      (add-scheduled a edge pair ev kind ver))
                    aff additions)]
    [(assoc aff :edges (assoc-in (:edges aff) [pair :scheduled] (:scheduled edge')))
     edge']))

(defn- init-edge
  [aff pair {:keys [a active? last promote-counter evict-counter]
             :or {a 0.0 active? false last 1}}]
  (let [version (inc (long (:version aff 0)))
        edge {:a (double a) :last (long last) :active? (boolean active?)
              :promote-start nil :evict-start nil
              :version version :scheduled []}
        raw1 (effective-a edge 1)
        edge (if (and (not active?) (>= raw1 a-enter))
               (assoc edge :promote-start 1)
               edge)
        edge (if (and active? (<= raw1 a-exit))
               (assoc edge :evict-start 1)
               edge)
        aff (-> aff
                (assoc :version version)
                (assoc-in [:edges pair] edge)
                (update :adj add-adj pair))
        [aff edge] (schedule-edge aff edge pair 1)]
    (assoc-in aff [:edges pair] edge)))

(defn init-graph
  "Build affinity graph from initial edge specs. Specs may be a map pair -> edge
  map, or a sequence of [a b weight] / [a b edge-map] / edge maps."
  [edge-specs]
  (let [specs (cond
                (map? edge-specs)
                (vec (for [[[a b] e] edge-specs]
                       [(canonical-pair a b) e]))
                (sequential? edge-specs)
                (vec (for [e edge-specs]
                       (cond
                         (and (vector? e) (>= (count e) 2)
                              (not (and (contains? e :a) (contains? e :b))))
                         (let [[a b w] e
                               base (cond (map? w) w
                                          (number? w) {:a (double w)}
                                          :else {})]
                           [(canonical-pair a b) base])
                         (map? e)
                         (let [base (dissoc e :a :b)]
                           [(canonical-pair (:a e) (:b e)) base])
                         :else [(canonical-pair nil nil) {}])))
                :else [])]
    (-> (reduce (fn [aff [pair e]]
                  (init-edge aff pair (update e :a #(double (or % 0.0)))))
                (make-graph)
                specs)
        (enforce-degree-cap-all 1))))

(defn edge [aff a b] (get-in aff [:edges (canonical-pair a b)]))
(defn edges [aff] (:edges aff))

(defn effective-counters
  "Counters as if every edge were evaluated at event t (analytic lazy view)."
  [edge t]
  (let [raw (effective-a edge t)
        pc (if (and (not (:active? edge))
                    (:promote-start edge)
                    (>= raw a-enter))
             (inc (- (long t) (long (:promote-start edge))))
             0)
        ec (if (and (:active? edge)
                    (:evict-start edge)
                    (<= raw a-exit))
             (inc (- (long t) (long (:evict-start edge))))
             0)]
    {:promote-counter pc :evict-counter ec}))

(defn- record-event! [aff k entry]
  (update aff k (fnil conj []) entry))

(defn- process-due
  ([aff t] (process-due aff t nil))
  ([aff t skip-at-t]
   (let [due (:due aff)
         due-keys (sort (filter #(<= (long %) (long t)) (keys due)))
         aff' (reduce
               (fn [aff dk]
                 (let [entries (sort-by (juxt (comp pr-str :pair) (comp pr-str :kind) :version)
                                        (get-in aff [:due dk]))]
                   (reduce
                    (fn [aff {:keys [pair kind version due]}]
                      (let [ed (get-in aff [:edges pair])
                            ed (if (and ed (= (long version) (long (:version ed)))) ed nil)]
                        (if-not ed
                          aff
                          (if (and skip-at-t
                                   (= (long due) (long t))
                                   (contains? skip-at-t pair)
                                   (or (= kind :evict-cross) (= kind :evict-complete)))
                            aff
                            (let [raw-t (effective-a ed t)]
                              (case kind
                                :promote-complete
                                (if (and (not (:active? ed)) (>= raw-t (- a-enter 1e-12)))
                                  (let [aff (-> aff
                                                (update-in [:edges pair] assoc :active? true
                                                           :promote-start nil :last-promote-counter membership-patience)
                                                (record-event! :promotions {:pair pair :event t :kind :promote}))
                                        e2 (get-in aff [:edges pair])
                                        e2 (update e2 :version inc)
                                        aff (assoc-in aff [:edges pair] e2)
                                        aff (assoc-in aff [:edges pair :scheduled] [])
                                        [aff e2] (schedule-edge aff e2 pair t)]
                                    (assoc-in aff [:edges pair] e2))
                                  aff)
                                :promote-fail
                                (if (and (not (:active? ed)) (< raw-t (+ a-enter 1e-12)))
                                  (assoc-in aff [:edges pair] (assoc ed :promote-start nil))
                                  aff)
                                :evict-cross
                                (if (and (:active? ed) (<= raw-t (+ a-exit 1e-12)))
                                  (let [s (long due)
                                        e2 (assoc ed :evict-start s :scheduled [])
                                        completion (+ s (dec membership-patience))
                                        version (long (:version ed))
                                        aff (assoc-in aff [:edges pair] e2)
                                        aff (if (< t completion)
                                              (let [aff (add-scheduled aff e2 pair completion :evict-complete version)]
                                                (assoc aff :edges (assoc-in (:edges aff) [pair :scheduled]
                                                                            [[completion :evict-complete version]])))
                                              aff)]
                                    aff)
                                  aff)
                                :evict-complete
                                (if (and (:active? ed) (<= raw-t (+ a-exit 1e-12)))
                                  (let [aff (-> aff
                                                (update-in [:edges pair] assoc :active? false
                                                           :evict-start nil :promote-start nil
                                                           :last-evict-counter membership-patience)
                                                (record-event! :evictions {:pair pair :event t :kind :evict}))
                                        e2 (get-in aff [:edges pair])
                                        e2 (update e2 :version inc)
                                        aff (assoc-in aff [:edges pair] e2)
                                        aff (assoc-in aff [:edges pair :scheduled] [])
                                        [aff e2] (schedule-edge aff e2 pair t)]
                                    (assoc-in aff [:edges pair] e2))
                                  aff)
                                aff))))))
                    aff entries)))
               aff due-keys)]
     (update aff' :due #(apply dissoc % due-keys)))))

(defn process-due-at
  ([aff t] (process-due aff t))
  ([aff t skip-pairs-at-t] (process-due aff t skip-pairs-at-t)))

;; --- bounded pair generation and touch updates -----------------------------

(defn- hint-pairs [hints active-cols]
  (let [norm-pair (fn [a b] (canonical-pair a b))
        entries (transient [])]
    (letfn [(add-pairs! [pairs w]
              (doseq [p pairs]
                (let [[a b] (if (vector? p) [(first p) (second p)]
                                [(:a p) (:b p)])
                      ww (if (map? p) (double (or (:weight p) w)) (double w))]
                  (when (and a b (not= a b))
                    (conj! entries [(norm-pair a b) (max 0.0 (min 1.0 ww))])))))]
      (when-let [rs (:relations hints)]
        (add-pairs! rs 1.0))
      (when-let [gs (:groups hints)]
        (let [groups (cond (map? gs) (vals gs)
                           (and (sequential? gs)
                                (every? #(or (sequential? %) (set? %)) gs)) gs
                           :else [gs])]
          (doseq [g groups]
            (let [cs (vec (sort-by pr-str (filter #(contains? active-cols %) g)))]
              (add-pairs! (for [i (range (count cs)) j (range (inc i) (count cs))]
                            [(nth cs i) (nth cs j)]) 0.5)))))
      (when-let [hs (:hierarchy hints)]
        (let [groups (cond (map? hs) (vals hs)
                           (and (sequential? hs)
                                (every? #(or (sequential? %) (set? %)) hs)) hs
                           :else [hs])]
          (doseq [g groups]
            (let [cs (vec (sort-by pr-str (filter #(contains? active-cols %) g)))]
              (add-pairs! (for [i (range (count cs)) j (range (inc i) (count cs))]
                            [(nth cs i) (nth cs j)]) 0.5)))))
      (when-let [as (:affinity hints)]
        (let [items (if (map? as) as (map (fn [[a b w]] [[a b] w]) as))]
          (doseq [[k w] items]
            (let [[a b] (if (vector? k) k [(first k) (second k)])]
              (add-pairs! [[a b]] (double w))))))
      (persistent! entries))))

(defn- candidate-pairs-core
  "Return ordered candidate pairs with evidence for the event:
  {:pairs [pair...] :hint-evidence {pair weight} :ring #{pair} :active #{cols}}."
  [aff active hints]
  (let [hp (hint-pairs hints active)
        hint-max (reduce (fn [m [p w]] (update m p (fnil max 0.0) w)) {} hp)
        seen (volatile! #{})
        out (transient [])
        add-pair! (fn [p]
                    (when (and (< (count out) touch-cap) (not (contains? @seen p)))
                      (vswap! seen conj p)
                      (conj! out p)))]
    ;; priority 1: explicit hints, canonical pair order
    (doseq [p (sort pair-compare (keys hint-max))] (add-pair! p))
    ;; priority 2: existing edges adjacent to active columns
    (let [adj (:adj aff)
          existing (into #{}
                         (for [c active
                               n (get adj c)
                               :when n]
                           (canonical-pair c n)))]
      (doseq [p (sort pair-compare existing)] (add-pair! p)))
    ;; priority 3: deterministic ring co-activity pairs
    (let [sorted-active (vec (sort-by pr-str active))
          n (count sorted-active)
          existing-set (set (keys (:edges aff)))
          ring (loop [d 1 acc []]
                 (if (or (>= d n) (>= (count out) touch-cap))
                   acc
                   (let [pairs (for [i (range n)]
                                 (canonical-pair (nth sorted-active i)
                                                 (nth sorted-active (mod (+ i d) n))))]
                     (recur (inc d) (into acc pairs)))))]
      (doseq [p (distinct ring)]
        (when-not (contains? existing-set p)
          (add-pair! p))))
    (let [pairs (persistent! out)
          both (set (filter (fn [[a b]]
                              (and (contains? active a) (contains? active b)))
                            pairs))]
      (with-meta {:pairs pairs
                  :hint-evidence hint-max
                  :active active}
        {::both-active-pairs both}))))

(defn candidate-pairs
  "Return ordered candidate pairs with evidence for the event:
  {:pairs [pair...] :hint-evidence {pair weight} :ring #{pair} :active #{cols}}."
  [aff active-cols hints]
  (let [active (if (set? active-cols) active-cols (set active-cols))
        m (meta aff)
        topo (get m ::topology 0)
        cache (get m ::candidate-cache {})
        ck [active hints topo]]
    (if-let [hit (get cache ck)]
      hit
      (candidate-pairs-core aff active hints))))

(defn- add-due-addition [add-map ev pair kind version]
  (if-let [tv (get add-map ev)]
    (do (conj! tv {:pair pair :kind kind :version version :due ev})
        add-map)
    (assoc add-map ev (conj! (transient []) {:pair pair :kind kind :version version :due ev}))))

(defn- uniform-touch-active
  "Fast path for hint-free all-both-active batches whose existing edges are
  active with identical affinity/last-event, one matching evict-cross schedule
  at a common due event, and exactly aligned stale due entries. Returns
  [aff' n] or nil to fall back to the general active loop."
  [aff0 pairs t]
  (let [n (count pairs)
        edges0 (:edges aff0)
        t (long t)]
    (when (pos? n)
      (let [e0 (get edges0 (nth pairs 0))
            s0 (:scheduled e0)
            tr0 (when (and e0 (= 1 (count s0))) (nth s0 0))]
        (when (and e0 (:active? e0) tr0
                   (= :evict-cross (nth tr0 1))
                   (= (long (:version e0 0)) (long (nth tr0 2))))
          (let [ea (double (:a e0 0.0))
                el (long (:last e0 1))
                old-ev (long (nth tr0 0))
                raw-old (double (effective-a e0 t))
                a-new (max 0.0 (min 1.0 (+ (* (- 1.0 0.05) raw-old)
                                            (* 0.05 1.0))))]
            (when (> a-new 0.1)
              (let [k (first-at-or-below-exit a-new)
                    ev-due (when k (+ t (long k)))
                    base-ver (long (:version aff0 0))
                    due0 (:due aff0)
                    due-old (get due0 old-ev [])]
                (when (= n (count due-old))
                  (loop [i 0
                         edges edges0
                         new-entries (transient [])]
                    (if (>= i n)
                      (let [edges1 edges
                            entries (persistent! new-entries)
                            due1 (dissoc due0 old-ev)
                            due2 (if (seq entries)
                                   (let [existing (get due1 ev-due)]
                                     (assoc due1 ev-due
                                            (if (seq existing)
                                              (into existing entries)
                                              entries)))
                                   due1)
                            m1 (meta aff0)
                            m2 (assoc m1
                                      ::last-touched-pairs pairs
                                      ::uniform-edge [a-new t])]
                        [(with-meta (assoc aff0 :edges edges1 :adj (:adj aff0)
                                           :due due2 :version (+ base-ver n)
                                           :promotions (:promotions aff0)
                                           :evictions (:evictions aff0))
                           m2)
                         n])
                      (let [pair (nth pairs i)
                            old (get edges0 pair)
                            sch (when old (:scheduled old))
                            tr (when (= 1 (count sch)) (nth sch 0))
                            en (nth due-old i)]
                        (if (and old (:active? old)
                                 (= ea (:a old))
                                 (= el (:last old))
                                 tr
                                 (= old-ev (long (nth tr 0)))
                                 (identical? pair (:pair en))
                                 (= (:kind en) (nth tr 1))
                                 (= (long (:version en))
                                    (long (nth tr 2))))
                          (let [ver (+ base-ver i 1)
                                sched [[ev-due :evict-cross ver]]
                                edge {:a a-new :last t :active? true
                                      :promote-start nil :evict-start nil
                                      :version ver :scheduled sched}]
                            (recur (inc i)
                                   (assoc edges pair edge)
                                   (if k
                                     (conj! new-entries
                                            {:pair pair :kind :evict-cross
                                             :version ver :due ev-due})
                                     new-entries)))
                          nil)))))))))))))

(defn- fast-touch-active
  "Specialized update for hint-free batches where every candidate pair is
  both-active and already an active edge that stays active. Returns
  [aff' touched] or nil when the generic touch loop is required."
  [aff0 cp active t]
  (let [{:keys [pairs hint-evidence]} cp
        both-set (::both-active-pairs (meta cp))
        n (count pairs)]
    (when (and (pos? n)
               (empty? hint-evidence)
               both-set
               (= n (count both-set)))
      (or (uniform-touch-active aff0 pairs t)
          (let [edges0 (:edges aff0)
            due0 (:due aff0)
            base-ver (long (:version aff0 0))
            kcache (volatile! {})
            t-long (long t)]
        (loop [i 0
               edges edges0
               ver base-ver
               old-sched {}
               rm-evs #{}
               add-map {}
               add-ev nil
               add-tv nil
               touched 0
               prev-fa nil
               prev-fl nil
               prev-feff 0.0
               prev-anew nil
               last-ka nil
               last-kv nil
               first-anew nil
               same-anew? true]
          (if (>= i n)
            (let [edges1 edges
                  old-sched-map old-sched
                  rm-evs rm-evs
                  add-map1 (if add-tv
                             (assoc add-map add-ev (persistent! add-tv))
                             add-map)
                  due1 (if (empty? rm-evs)
                         due0
                         (reduce
                          (fn [d ev]
                            (let [entries (get d ev [])
                                  kept (loop [j 0 out (transient [])]
                                         (if (< j (count entries))
                                           (let [en (nth entries j)
                                                 sched (get old-sched-map (:pair en))
                                                 stale? (when sched
                                                          (some (fn [[ev0 kind ver0]]
                                                                  (and (= ev0 ev)
                                                                       (= kind (:kind en))
                                                                       (= ver0 (:version en))))
                                                                sched))]
                                             (recur (inc j)
                                                    (if stale? out (conj! out en))))
                                           (persistent! out)))]
                              (if (seq kept) (assoc d ev kept) (dissoc d ev))))
                          due0 rm-evs))
                  due2 (if (empty? add-map1)
                         due1
                         (reduce (fn [d [ev entries]]
                                   (update d ev (fnil into []) entries))
                                 due1 add-map1))
                  m1 (meta aff0)
                  m2 (cond-> (assoc m1 ::last-touched-pairs pairs)
                       (and same-anew? (some? first-anew))
                       (assoc ::uniform-edge [first-anew t]))]
              [(with-meta (assoc aff0 :edges edges1 :adj (:adj aff0) :due due2
                                 :version ver :promotions (:promotions aff0)
                                 :evictions (:evictions aff0))
                 m2)
               touched])
            (let [pair (nth pairs i)
                  existing (get edges0 pair)]
              (if-not (and existing (:active? existing))
                nil
                (let [ea (double (:a existing 0.0))
                      el (long (:last existing 1))
                      same-old? (and (some? prev-fa) (= ea prev-fa) (= el prev-fl))
                      raw-old (if same-old?
                                prev-feff
                                (double (effective-a existing t)))
                      a-new (if (and same-old? (some? prev-anew))
                              prev-anew
                              (max 0.0 (min 1.0 (+ (* (- 1.0 alpha-co) raw-old)
                                                    (* alpha-co 1.0)))))]
                  (if-not (> a-new a-exit)
                    nil
                    (let [k (if (and (some? last-ka) (= a-new last-ka))
                              last-kv
                              (cached-exit-k kcache a-new))
                          ev-due (when k (+ t-long (long k)))
                          version (inc ver)
                          sched (if k [[ev-due :evict-cross version]] [])
                          sched-old (:scheduled existing)
                          old-sched (if (seq sched-old)
                                      (assoc old-sched pair sched-old)
                                      old-sched)
                          rm-evs (if (seq sched-old)
                                   (reduce (fn [s [ev _ _]] (conj s (long ev)))
                                           rm-evs sched-old)
                                   rm-evs)
                          edge {:a a-new :last t-long :active? true
                                :promote-start nil :evict-start nil
                                :version version :scheduled sched}
                          add-entry {:pair pair :kind :evict-cross
                                     :version version :due ev-due}
                          [add-map add-ev add-tv]
                          (if k
                            (cond
                              (= ev-due add-ev)
                              (do (conj! add-tv add-entry)
                                  [add-map add-ev add-tv])
                              :else
                              (let [am (if add-tv
                                         (assoc add-map add-ev (persistent! add-tv))
                                         add-map)]
                                [am ev-due (conj! (transient []) add-entry)]))
                            [add-map add-ev add-tv])]
                      (recur (inc i) (assoc edges pair edge) version
                             old-sched rm-evs add-map add-ev add-tv (inc touched)
                             ea el raw-old a-new a-new k
                             (if (some? first-anew) first-anew a-new)
                             (if (some? first-anew)
                               (and same-anew? (= (double first-anew) (double a-new)))
                               true))))))))))))))

(defn touch-pairs
  "Update affinity graph for active columns and hints at event t.
  Returns [aff' touched-count]. Optional precomputed candidate-pairs avoids a
  duplicate cache lookup during commit."
  ([aff active-cols hints t]
   (touch-pairs aff active-cols hints t nil))
  ([aff active-cols hints t pre-cp]
   (let [active (if (set? active-cols) active-cols (set active-cols))
         m (or (meta aff) {})
         topo (long (get m ::topology 0))
         pre-fast (when (and pre-cp (= topo (::cache-topo (meta pre-cp))))
                    (fast-touch-active aff pre-cp active t))]
     (if pre-fast
       pre-fast
       (let [cache (get m ::candidate-cache {})
             ck [active hints topo]
             cached (get cache ck)
             cp (or pre-cp cached (candidate-pairs-core aff active hints))
             store? (and (nil? cached) (< (count cache) 16))
             cp-store (if store?
                        (with-meta cp (assoc (meta cp) ::cache-topo topo))
                        cp)
             aff0 (if store?
                    (with-meta aff (assoc m ::topology topo
                                          ::candidate-cache (assoc cache ck cp-store)))
                    (if (identical? (meta aff) m) aff (with-meta aff m)))
             fast (fast-touch-active aff0 cp active t)]
         (if fast
           fast
           (let [{:keys [pairs hint-evidence]} cp
         hint-empty? (empty? hint-evidence)
         both-set (or (::both-active-pairs (meta cp))
                      (set (filter (fn [[a b]]
                                     (and (contains? active a) (contains? active b)))
                                   pairs)))
         edges0 (:edges aff0)
         adj0 (:adj aff0)
         due0 (:due aff0)
         base-ver (long (:version aff0 0))
         kcache (volatile! {})
         [edges1r adj1r ver prom evict old-sched-map rm-evs add-map touched topology-changed?]
         (loop [ps pairs
                edges (transient edges0)
                adj adj0
                ver base-ver
                prom (:promotions aff0)
                evict (:evictions aff0)
                old-sched (transient {})
                rm-evs (transient #{})
                add-map {}
                touched 0
                topo-changed? false
                prev-fa nil
                prev-fl nil
                prev-feff 0.0
                last-ka nil
                last-kv nil]
           (if-let [pair (first ps)]
             (let [[a b] pair
                   existing (get edges pair)
                   both? (contains? both-set pair)
                   hint0 (if hint-empty? 0.0 (get hint-evidence pair 0.0))
                   e (double (max hint0 (if both? 1.0 0.0)))
                   ea (when existing (double (get existing :a 0.0)))
                   el (when existing (long (:last existing 1)))
                   raw-old (if existing
                             (if (and (some? prev-fa) (= ea prev-fa) (= el prev-fl))
                               prev-feff
                               (double (effective-a existing t)))
                             0.0)
                   a-new (max 0.0 (min 1.0 (+ (* (- 1.0 alpha-co) raw-old)
                                               (* alpha-co e))))
                   sched-old (:scheduled existing)
                   old-sched (if (seq sched-old)
                               (assoc! old-sched pair sched-old)
                               old-sched)
                   rm-evs (if (seq sched-old)
                            (reduce (fn [s [ev _ _]] (conj! s (long ev))) rm-evs sched-old)
                            rm-evs)
                   prev-fa' (if existing ea prev-fa)
                   prev-fl' (if existing el prev-fl)
                   prev-feff' (if existing raw-old prev-feff)]
               (if (< a-new prune-threshold)
                 (if existing
                   (recur (rest ps)
                          (dissoc! edges pair)
                          (-> adj (update a disj b) (update b disj a))
                          ver prom evict old-sched rm-evs add-map
                          (inc touched) true
                          prev-fa' prev-fl' prev-feff' last-ka last-kv)
                   (recur (rest ps) edges adj ver prom evict old-sched rm-evs add-map
                          (inc touched) topo-changed?
                          prev-fa' prev-fl' prev-feff' last-ka last-kv))
                 (let [version (inc ver)
                       old-active? (boolean (:active? existing))
                       old-pc-start (:promote-start existing)
                       old-ec-start (:evict-start existing)
                       add-adj? (not existing)]
                   (if (and old-active? (> a-new a-exit))
                     ;; common active edge stays active; direct schedule plan
                     (let [k (if (and (some? last-ka) (= a-new last-ka))
                               last-kv
                               (cached-exit-k kcache a-new))
                           ev (when k (+ (long t) (long k)))
                           sched (if k [[ev :evict-cross version]] [])
                           edge {:a a-new :last (long t) :active? true
                                 :promote-start nil :evict-start nil
                                 :version version :scheduled sched}
                           add-map (if k
                                     (add-due-addition add-map ev pair :evict-cross version)
                                     add-map)
                           edges (assoc! edges pair edge)
                           adj (if add-adj? (add-adj adj pair) adj)]
                       (recur (rest ps) edges adj version prom evict
                              old-sched rm-evs add-map (inc touched)
                              (or topo-changed? add-adj?)
                              prev-fa' prev-fl' prev-feff' a-new k))
                     (let [edge0 {:a a-new :last (long t) :active? old-active?
                                  :promote-start old-pc-start :evict-start old-ec-start
                                  :version version :scheduled []}
                           [edge1 prom evict]
                           (cond
                             old-active?
                             (if (<= a-new a-exit)
                               (let [s (or old-ec-start (long t))
                                     cnt (inc (- (long t) (long s)))]
                                 (if (>= cnt membership-patience)
                                   [(assoc edge0 :active? false :evict-start nil :promote-start nil
                                           :evicted-at t)
                                    prom
                                    (conj evict {:pair pair :event t :kind :evict})]
                                   [(assoc edge0 :evict-start s :promote-start nil) prom evict]))
                               [(assoc edge0 :evict-start nil :promote-start nil) prom evict])
                             :else
                             (if (>= a-new a-enter)
                               (let [s (if (and old-pc-start (>= raw-old a-enter)) old-pc-start (long t))
                                     cnt (inc (- (long t) (long s)))]
                                 (if (>= cnt membership-patience)
                                   [(assoc edge0 :active? true :promote-start nil :evict-start nil
                                           :promoted-at t)
                                    (conj prom {:pair pair :event t :kind :promote})
                                    evict]
                                   [(assoc edge0 :promote-start s :evict-start nil) prom evict]))
                               [(assoc edge0 :promote-start nil :evict-start nil) prom evict]))
                           [edge2 additions] (schedule-plan edge1 t kcache)
                           add-map (reduce (fn [am [ev kind ver0]]
                                             (add-due-addition am ev pair kind ver0))
                                           add-map additions)
                           edges (assoc! edges pair edge2)
                           adj (if add-adj? (add-adj adj pair) adj)]
                       (recur (rest ps) edges adj version prom evict
                              old-sched rm-evs add-map (inc touched)
                              (or topo-changed? add-adj?)
                              prev-fa' prev-fl' prev-feff' last-ka last-kv))))))
             [(persistent! edges) adj ver prom evict (persistent! old-sched) (persistent! rm-evs)
              (into {} (for [[ev tv] add-map] [ev (persistent! tv)]))
              touched topo-changed?]))
         added-pairs (when topology-changed?
                       (vec (for [p pairs
                                  :when (and (nil? (get edges0 p))
                                             (get edges1r p))]
                              p)))
         [edges1 adj1 evict old-sched-map rm-evs add-map topology-changed?]
         (if (empty? added-pairs)
           [edges1r adj1r evict old-sched-map rm-evs add-map topology-changed?]
           (loop [verts (ids/sorted-ids (vec (distinct (mapcat identity added-pairs))))
                  edges edges1r adj adj1r evict evict
                  old-sched old-sched-map rm rm-evs add add-map
                  topo? topology-changed?]
             (if-let [v (first verts)]
               (if (> (count (get adj v #{})) (long degree-cap))
                 (let [[wp] (worst-incident-edge edges adj v t)]
                   (if-not wp
                     (recur (rest verts) edges adj evict old-sched rm add topo?)
                     (let [edge (get edges wp)
                           sched (:scheduled edge)
                           old-sched (if (seq sched)
                                       (if (contains? old-sched wp)
                                         old-sched
                                         (assoc old-sched wp sched))
                                       old-sched)
                           rm (if (seq sched)
                                (reduce (fn [r [ev _ _]] (conj r (long ev))) rm sched)
                                rm)
                           add (if (seq add)
                                 (reduce (fn [am [ev entries]]
                                           (let [kept (vec (remove #(= wp (:pair %)) entries))]
                                             (if (seq kept) (assoc am ev kept) (dissoc am ev))))
                                         {} add)
                                 add)
                           [edges adj] [(dissoc edges wp)
                                        (local-remove-adj adj (first wp) (second wp))]
                           evict (conj evict {:pair wp :event t :kind :evict})]
                       (recur verts edges adj evict old-sched rm add true))))
                 (recur (rest verts) edges adj evict old-sched rm add topo?))
               [edges adj evict old-sched rm add topo?])))
         due1 (if (empty? rm-evs)
                due0
                (reduce (fn [d ev]
                          (let [entries (get d ev [])
                                kept (vec (remove (fn [en]
                                                    (when-let [sched (get old-sched-map (:pair en))]
                                                      (some (fn [[ev0 kind ver0]]
                                                              (and (= ev0 ev)
                                                                   (= kind (:kind en))
                                                                   (= ver0 (:version en))))
                                                            sched)))
                                                  entries))]
                            (if (seq kept) (assoc d ev kept) (dissoc d ev))))
                        due0 rm-evs))
         due2 (if (empty? add-map)
                due1
                (reduce (fn [d [ev entries]]
                          (update d ev (fnil into []) entries))
                        due1 add-map))
         adj2 (if topology-changed?
                (into {} (for [[k v] adj1 :when (seq v)] [k v]))
                adj1)
         m1 (meta aff0)
         m2 (dissoc (assoc (if topology-changed?
                             (assoc m1 ::topology (inc topo) ::candidate-cache {})
                             m1)
                           ::last-touched-pairs pairs)
                    ::uniform-edge)]
     [(with-meta (assoc aff0 :edges edges1 :adj adj2 :due due2
                        :version ver :promotions prom :evictions evict)
        m2)
      touched])))))))

(defn- edge-for-pair
  "Look up an edge map for [a b] without allocating pr-str canonical keys.
  Handles both kept orientations for callers that build graphs by hand."
  [edges a b]
  (or (get edges [a b]) (get edges [b a])))

(defn active-edge-components
  "Connected components of active columns using active edges."
  [aff cols]
  (if (empty? cols)
    []
    (let [edges (:edges aff)
          adj (if (or (empty? edges) (seq (:adj aff)))
                (:adj aff)
                ;; fallback for hand-built graphs lacking adjacency
                (reduce (fn [m [[a b] e]]
                          (if (:active? e)
                            (-> m (update a (fnil conj []) b) (update b (fnil conj []) a))
                            m))
                        {} edges))
          active-nbrs (if (empty? edges)
                        (fn [_ _] false)
                        (let [edges edges]
                          (fn [x y]
                            (let [e (edge-for-pair edges x y)]
                              (boolean (and e (:active? e)))))))
          comps (loop [pending (vec (sort-by pr-str (set cols))) out [] seen #{}]
                  (if-let [c (first pending)]
                    (if (contains? seen c)
                      (recur (rest pending) out seen)
                      (let [comp (loop [stack [c] acc #{}]
                                   (if-let [x (peek stack)]
                                     (if (contains? acc x)
                                       (recur (pop stack) acc)
                                       (let [acc (conj acc x)
                                             nbrs (filter (fn [nb]
                                                            (and (not (contains? acc nb))
                                                                 (not (contains? seen nb))
                                                                 (active-nbrs x nb)))
                                                          (get adj x))]
                                         (recur (into (pop stack) nbrs) acc)))
                                     acc))]
                        (recur (rest pending) (conj out comp) (into seen comp))))
                    out))]
      (ids/sort-id-vectors (mapv #(ids/sorted-ids %) comps)))))

(defn mean-active-affinity [aff component t]
  (let [edges (:edges aff)
        component (vec component)
        n (count component)
        [sum cnt] (loop [i 0 j 1 sum 0.0 cnt 0]
                    (cond
                      (>= i n) [sum cnt]
                      (>= j n) (recur (inc i) (+ i 2) sum cnt)
                      :else
                      (let [e (edge-for-pair edges (nth component i) (nth component j))]
                        (if (and e (:active? e))
                          (recur i (inc j) (+ sum (double (effective-a e t))) (inc cnt))
                          (recur i (inc j) sum cnt)))))]
    (if (pos? cnt) (/ sum (double cnt)) 0.0)))

(defn inter-region-affinity [aff A B t]
  (let [as (vec A) bs (vec B)
        denom (* (double (count as)) (double (count bs)))]
    (if (zero? denom)
      0.0
      (let [edges (:edges aff)
            sum (reduce (fn [acc a]
                          (reduce (fn [acc2 b]
                                    (if-let [e (edge-for-pair edges a b)]
                                      (+ acc2 (double (effective-a e t)))
                                      acc2))
                                  acc bs))
                        0.0 as)]
        (/ sum denom)))))

(defn unschedule-public [aff pair] (unschedule aff pair))
(defn remove-edge-public [aff pair] (remove-edge aff pair))
(defn prune-count [aff] (count (:edges aff)))
