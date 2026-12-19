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

(defn effective-a
  "Effective affinity at event t from a stored edge map."
  [edge t]
  (let [dt (- (long t) (long (:last edge 1)))]
    (if (>= dt 0)
      (* (double (:a edge 0.0)) (Math/pow decay-base (double dt)))
      (double (:a edge 0.0)))))

(defn make-graph []
  {:edges {} :adj {} :due {} :version 0 :promotions [] :evictions []})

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

(defn- remove-edge [aff pair]
  (let [edge (get-in aff [:edges pair])
        [a b] pair]
    (if edge
      (let [aff (unschedule aff pair)]
        (-> aff
            (update :edges dissoc pair)
            (update-in [:adj a] disj b)
            (update-in [:adj b] disj a)
            (update :adj (fn [m] (into {} (for [[k v] m :when (seq v)] [k v]))))))
      aff)))

(defn- add-adj [adj pair]
  (let [[a b] pair]
    (-> adj (update a (fnil conj #{}) b) (update b (fnil conj #{}) a))))

(defn first-k [pred-fn a]
  ;; smallest k >= 0 with pred? a*(0.999^k); returns nil if not found <= 200000
  (loop [k 0 raw (double a)]
    (if (pred-fn raw)
      k
      (if (> k 200000)
        nil
        (recur (inc k) (* raw decay-base))))))

(defn- first-below-enter [a]
  (first-k #(< (double %) a-enter) a))

(defn- first-at-or-below-exit [a]
  (first-k #(<= (double %) a-exit) a))

(defn- schedule-edge
  "Return [aff edge] with due entries for future events > t (or >=? t current)."
  [aff edge pair t]
  (let [version (long (:version edge))
        a (double (effective-a edge t))
        active? (:active? edge)]
    (if active?
      (let [start (:evict-start edge)]
        (if (<= a a-exit)
          (let [s (or start (long t))
                completion (+ s (dec membership-patience))]
            (if (< t completion)
              (let [aff (add-scheduled aff edge pair completion :evict-complete version)]
                [(assoc aff :edges (assoc-in (:edges aff) [pair :scheduled]
                                            [[completion :evict-complete version]]))
                 (assoc edge :evict-start s :promote-start nil)])
              [aff (assoc edge :evict-start s :promote-start nil)]))
          (let [k (first-at-or-below-exit a)]
            (if k
              (let [d (+ (long t) (long k))
                    aff (add-scheduled aff edge pair d :evict-cross version)]
                [(assoc aff :edges (assoc-in (:edges aff) [pair :scheduled]
                                            [[d :evict-cross version]]))
                 (assoc edge :evict-start nil :promote-start nil)])
              [aff (assoc edge :evict-start nil :promote-start nil)]))))
      (if (>= a a-enter)
        (let [s (or (:promote-start edge) (long t))
              completion (+ s (dec membership-patience))
              fail-k (first-below-enter a)
              fail-due (when fail-k (+ (long t) (long fail-k)))
              sched (cond-> []
                      (< t completion) (conj [completion :promote-complete version])
                      fail-due (conj [fail-due :promote-fail version]))
              aff (reduce (fn [a [ev kind ver]]
                            (add-scheduled a edge pair ev kind ver))
                          aff sched)]
          [(assoc aff :edges (assoc-in (:edges aff) [pair :scheduled] sched))
           (assoc edge :promote-start s :evict-start nil :scheduled sched)])
        [aff (assoc edge :promote-start nil :evict-start nil :scheduled [])]))))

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
                (update :adj add-adj pair))]
    (let [[aff edge] (schedule-edge aff edge pair 1)]
      (assoc-in aff [:edges pair] edge))))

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
    (reduce (fn [aff [pair e]]
              (init-edge aff pair (update e :a #(double (or % 0.0)))))
            (make-graph)
            specs)))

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

(defn- process-due [aff t]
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
              ;; drop processed due key entries later; only act on matching version
              (if-not ed
                aff
                (let [raw-t (effective-a ed t)]
                  (case kind
                    :promote-complete
                    (if (and (not (:active? ed)) (>= raw-t a-enter))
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
                    (if (and (not (:active? ed)) (< raw-t a-enter))
                      (assoc-in aff [:edges pair] (assoc ed :promote-start nil))
                      aff)
                    :evict-cross
                    (if (and (:active? ed) (<= raw-t a-exit))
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
                    (if (and (:active? ed) (<= raw-t a-exit))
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
                    aff)))))
          aff entries)))
     aff due-keys)]
    ;; clear processed due keys (keeping newly scheduled future entries)
    (update aff' :due #(apply dissoc % due-keys))))

(defn process-due-at [aff t] (process-due aff t))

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

(defn candidate-pairs
  "Return ordered candidate pairs with evidence for the event:
  {:pairs [pair...] :hint-evidence {pair weight} :ring #{pair} :active #{cols}}."
  [aff active-cols hints]
  (let [active (set active-cols)
        hp (hint-pairs hints active)
        hint-max (reduce (fn [m [p w]] (update m p (fnil max 0.0) w)) {} hp)
        seen (atom #{})
        out (transient [])
        add-pair! (fn [p]
                    (when (and (< (count out) touch-cap) (not (contains? @seen p)))
                      (swap! seen conj p)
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
    {:pairs (persistent! out)
     :hint-evidence hint-max
     :active active}))

(defn touch-pairs
  "Update affinity graph for active columns and hints at event t.
  Returns [aff' touched-count]."
  [aff active-cols hints t]
  (let [{:keys [pairs hint-evidence active]} (candidate-pairs aff active-cols hints)
        touched-count (atom 0)
        aff' (reduce
     (fn [aff pair]
       (let [[a b] pair
             existing (get-in aff [:edges pair])
             active-both? (and (contains? active a) (contains? active b))
             ring? (and (not existing) active-both?)
             hint0 (get hint-evidence pair 0.0)
             coact? (if existing active-both? ring?)
             e (double (max hint0 (if coact? 1.0 0.0)))
             a-eff (if existing (effective-a existing t) 0.0)
             a-new (max 0.0 (min 1.0 (+ (* (- 1.0 alpha-co) a-eff)
                                         (* alpha-co e))))
             aff (unschedule aff pair)]
         (swap! touched-count inc)
         (if (< a-new prune-threshold)
           (remove-edge aff pair)
           (let [version (inc (long (:version aff 0)))
                 old-active? (boolean (:active? existing))
                 old-pc-start (:promote-start existing)
                 old-ec-start (:evict-start existing)
                 raw-old (if existing (effective-a existing t) 0.0)
                 edge {:a a-new :last (long t) :active? old-active?
                       :promote-start old-pc-start :evict-start old-ec-start
                       :version version :scheduled []}
                 ;; evaluate hysteresis at post-update raw for event t
                 [edge aff]
                 (cond
                   old-active?
                   (if (<= a-new a-exit)
                     (let [s (or old-ec-start (long t))
                           cnt (inc (- (long t) s))]
                       (if (>= cnt membership-patience)
                         [(assoc edge :active? false :evict-start nil :promote-start nil
                                 :evicted-at t) 
                          (-> aff (record-event! :evictions {:pair pair :event t :kind :evict}))]
                         [(assoc edge :evict-start s :promote-start nil) aff]))
                     [(assoc edge :evict-start nil :promote-start nil) aff])
                   :else
                   (if (>= a-new a-enter)
                     (let [s (if (and old-pc-start (>= raw-old a-enter)) old-pc-start (long t))
                           cnt (inc (- (long t) s))]
                       (if (>= cnt membership-patience)
                         [(assoc edge :active? true :promote-start nil :evict-start nil
                                 :promoted-at t)
                          (-> aff (record-event! :promotions {:pair pair :event t :kind :promote}))]
                         [(assoc edge :promote-start s :evict-start nil) aff]))
                     [(assoc edge :promote-start nil :evict-start nil) aff]))
                 aff (-> aff
                         (assoc :version version)
                         (assoc-in [:edges pair] edge)
                         (update :adj add-adj pair))
                 [aff edge] (schedule-edge aff edge pair t)]
             (assoc-in aff [:edges pair] edge)))))
     aff
     pairs)]
    [aff' @touched-count]))

(defn active-edge-components
  "Connected components of active columns using active edges."
  [aff cols]
  (let [edges (:edges aff)
        adj (reduce (fn [m [[a b] e]]
                      (if (:active? e)
                        (-> m (update a (fnil conj []) b) (update b (fnil conj []) a))
                        m))
                    {} edges)
        comps (loop [pending (vec (sort-by pr-str (set cols))) out [] seen #{}]
                (if-let [c (first pending)]
                  (if (contains? seen c)
                    (recur (rest pending) out seen)
                    (let [comp (loop [stack [c] acc #{}]
                                 (if-let [x (peek stack)]
                                   (if (contains? acc x)
                                     (recur (pop stack) acc)
                                     (let [acc (conj acc x)
                                           nbrs (remove #(or (contains? acc %)
                                                             (contains? seen %))
                                                        (get adj x))]
                                       (recur (into (pop stack) nbrs) acc)))
                                   acc))]
                      (recur (rest pending) (conj out comp) (into seen comp))))
                  out))]
    (ids/sort-id-vectors (mapv #(ids/sorted-ids %) comps))))

(defn mean-active-affinity [aff component t]
  (let [cs (set component)
        pairs (for [i (range (count component)) j (range (inc i) (count component))]
                (canonical-pair (nth component i) (nth component j)))
        es (keep (fn [p]
                   (let [e (get-in aff [:edges p])]
                     (when (and e (:active? e)) (effective-a e t))))
                 pairs)]
    (if (seq es) (/ (reduce + es) (double (count es))) 0.0)))

(defn inter-region-affinity [aff A B t]
  (let [as (vec A) bs (vec B)
        denom (* (double (count as)) (double (count bs)))]
    (if (zero? denom)
      0.0
      (let [sum (reduce + 0.0
                        (for [a as b bs
                              :let [e (get-in aff [:edges (canonical-pair a b)])]
                              :when e]
                          (effective-a e t)))]
        (/ sum denom)))))

(defn unschedule-public [aff pair] (unschedule aff pair))
(defn remove-edge-public [aff pair] (remove-edge aff pair))
(defn prune-count [aff] (count (:edges aff)))
