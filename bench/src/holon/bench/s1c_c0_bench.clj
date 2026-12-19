(ns holon.bench.s1c-c0-bench
  "Frozen row 21b reference fixture, structural templates, scaling fixtures,
  checkpoint measurement, and C0 inert decision/arbiter timed operations."
  (:require [holon.region.state :as st]
            [holon.region.ids :as ids]
            [holon.region.lifecycle :as life]
            [holon.region.affinity :as aff]
            [holon.region.decision :as decision]
            [holon.region.belief :as belief]
            [holon.region.calibration :as cal]
            [holon.region.checkpoint :as checkpoint]
            [holon.region.schema :as schema]
            [holon.agent.arbiter :as arb]))

(set! *unchecked-math* true)

(defn col [i] (ids/col-id i))
(defn reg [i] (ids/region-id i))

(defn- cat-schema [K]
  {:type :categorical :K K :prior (vec (repeat K 1.0))
   :support-bins (mapv (fn [i] {:outcome i}) (range K))})
(defn- cnt-schema []
  {:type :count :K 1 :prior {:alpha 1.0 :beta 1.0}
   :support-bins [{:lo 0 :hi :inf}]})

(defn- cat-node [cid K counts]
  (let [n (belief/make-channel-node (assoc (cat-schema K) :channel-id cid))]
    (assoc n :counts (vec counts))))

(defn- count-node [cid sum exposure]
  (let [n (belief/make-channel-node (assoc (cnt-schema) :channel-id cid))]
    (assoc n :sum-counts sum :exposure exposure)))

(defn- cat-id [r] (keyword (str "ch-cat-" r)))
(defn- count-id [r] (keyword (str "ch-count-" r)))

(defn- ref-cat-node [r]
  (cat-node (cat-id r) 4 [(+ 1 r) 2 3 4]))

(defn- ref-count-node [r]
  (count-node (count-id r) (+ 1 (* 2 r)) (+ 1 r)))

(defn candidate-psi
  "Frozen 4 sparse feature indices in [0, W) for candidate m at event t."
  [m t M]
  (let [W (max 40 (* 4 M))]
    [(long m)
     (+ M (mod (dec t) M))
     (+ (* 2 M) (mod (+ m (mod t 4)) M))
     (+ (* 3 M) (mod (+ (* 3 m) (quot (dec t) M)) (- W (* 3 M))))]))

(defn candidate-features [t M]
  (into {} (for [m (range M)]
             [(keyword (str "m" m)) (candidate-psi m t M)])))

(defn candidate-reward [t chosen-idx]
  (* 0.5 (Math/sin (/ (+ (double t) (* 2.0 (double chosen-idx))) 13.0))))

(defn choose-idx [chosen]
  (parse-long (if (keyword? chosen) (subs (name chosen) 1) (subs (str chosen) 1))))

(defn make-arbiter [seed M]
  (let [fw (max 40 (* 4 M))
        a (arb/make-arbiter {:feature-width fw :prior-var 0.01 :sigma2 0.02
                             :forget 0.999 :explore :thompson :tau 1.0 :seed seed})]
    (reduce (fn [a m] (arb/add-candidate a (keyword (str "m" m))))
            a (range M))))

(defn- ring-position [i n]
  (life/normalize3 [(Math/cos (* 2.0 Math/PI (/ (double i) (double n))))
                    (Math/sin (* 2.0 Math/PI (/ (double i) (double n))))
                    0.1]))

(defn- edge-entry [a b w active?]
  (let [[x y] (aff/canonical-pair a b)]
    [x y {:a (double w) :active? active? :last 1}]))

(defn- complete-edges [members w active?]
  (vec (for [i (range (count members))
             j (range (inc i) (count members))]
         (edge-entry (nth members i) (nth members j) w active?))))

(defn- cross-edges [as bs w active?]
  (vec (for [a as b bs]
         (edge-entry a b w active?))))

(defn- reference-columns []
  (vec (for [i (range 64)]
         {:id (col i) :atom (keyword (str "f" i)) :slice [i]
          :position (ring-position i 64)})))

(defn- reference-edges []
  (vec (concat
        (mapcat (fn [r]
                  (complete-edges (mapv col (range (* 8 r) (+ 8 (* 8 r)))) 0.6 true))
                (range 8))
        (mapcat (fn [r]
                  (for [k (range 4)
                        :let [a (col (+ (* 8 r) k))
                              b (col (+ (* 8 (mod (inc r) 8)) (+ 4 k)))]]
                    (edge-entry a b 0.2 false)))
                (range 8)))))

(defn- reference-region [r members]
  {:id (reg r) :members members
   :channels {(cat-id r) (ref-cat-node r)
              (count-id r) (ref-count-node r)}})

(defn- reference-slots []
  (into {}
        (for [r (range 8)]
          [(reg r) {:meta r
                    :channels {(cat-id r) [(+ 8 (* 2 r))]
                               (count-id r) [(+ 9 (* 2 r))]}}])))

(defn reference-candidates []
  (into {}
        (for [m (range 8)]
          (let [v0 (Math/sin (* 2.0 Math/PI (/ m 8.0)))]
            [(keyword (str "m" m))
             (decision/make-head
              {:option-values [v0 (- v0)]
               :visits (+ 5 (* 2 m))})]))))

(defn reference-fixture
  "(seed601) 64 columns, 8 regions, 256 stored edges, 16 channels, 8 inert heads."
  ([] (reference-fixture 601))
  ([seed]
   (let [seed (long seed)
         regions (vec (for [r (range 8)]
                        (reference-region r (mapv col (range (* 8 r) (+ 8 (* 8 r)))))))
         s0 (st/make-state {:seed seed
                            :initial-columns (reference-columns)
                            :initial-edges (reference-edges)
                            :initial-regions regions
                            :initial-slots (reference-slots)})
         s0 (assoc s0 :candidates (reference-candidates))]
     {:state s0 :arbiter (make-arbiter seed 8) :columns 64 :regions 8
      :edges 256 :channels 16 :candidates 8 :seed seed})))

(defn- reference-outcomes [t r]
  {(cat-id r) (mod (+ t r) 4)
   (count-id r) (mod (+ t (* 2 r)) 10)})

(defn reference-event [t]
  (let [r (mod (dec t) 8)]
    {:observations (mapv (fn [k]
                           (let [i (+ (* 8 r) k)]
                             {:entity-id (col i) :features [i] :value 1.0}))
                         (range 8))
     :channels (into {} (mapcat (fn [rr] (reference-outcomes t rr)) (range 8)))
     :actions {:action (mod t 4) :efference (mod (inc t) 4)}}))

(defn timed-step
  "One reference singleton batch including commit and inert arbiter select/observe."
  [state arbiter t]
  (let [s1 (st/commit state (reference-event t))
        fs (candidate-features t 8)
        [a1 info] (arb/select arbiter fs)
        chosen (:chosen info)
        idx (choose-idx chosen)
        y (candidate-reward t idx)
        a2 (arb/observe a1 chosen (get fs chosen) y)]
    [s1 a2]))

;; --- timing helpers ---------------------------------------------------------

(defn quantile [sorted p]
  (nth sorted (cal/percentile-index p (count sorted))))

(defn- stats-from-times [times n]
  (let [sv (vec (sort (for [i (range n)] (aget ^doubles times i))))
        mean (/ (reduce + 0.0 sv) (double n))]
    {:n n
     :median-ms (double (quantile sv 0.5))
     :mean-ms mean
     :p99-ms (double (quantile sv 0.99))}))

(defn measure-ms [n f]
  (let [times (double-array n)]
    (dotimes [i n]
      (let [t0 (System/nanoTime)
            _ (f i)
            dt (/ (- (System/nanoTime) t0) 1.0e6)]
        (aset times i dt)))
    (stats-from-times times n)))

(defn- measure-seq-ms
  "Time n sequential steps; f receives [acc i] and returns the next acc, so
  evolving state/arbiter updates are carried across warmup and timed steps."
  [n init f]
  (let [times (double-array n)]
    (loop [i 0 acc init]
      (if (< i n)
        (let [t0 (System/nanoTime)
              acc' (f acc i)
              dt (/ (- (System/nanoTime) t0) 1.0e6)]
          (aset times i dt)
          (recur (inc i) acc'))
        {:acc acc :stats (stats-from-times times n)}))))

(defn- utf8-length [s]
  (alength (.getBytes (str s) "UTF-8")))

(defn singleton-benchmark
  ([] (singleton-benchmark 1000 2000))
  ([warmup timed]
   (let [{s0 :state a0 :arbiter} (reference-fixture 601)
         [s1 a1] (loop [i 0 s s0 a a0]
                   (if (< i warmup)
                     (let [t (inc i)
                           [s' a'] (timed-step s a t)]
                       (recur (inc i) s' a'))
                     [s a]))
         res (measure-seq-ms timed [s1 a1]
                             (fn [[s a] i]
                               (timed-step s a (+ 1 warmup i))))
         st (:stats res)
         pass? (and (<= (:median-ms st) 0.1) (<= (:p99-ms st) 0.5))]
     (assoc st :target-median-ms 0.1 :target-p99-ms 0.5 :pass? pass?))))

;; --- §5.3 structural epoch templates T0-T3 ----------------------------------

(defn template-channels
  "Frozen distinct-channel outcome map for template `kind` at event `t`
  (16 distinct channel IDs; reference t-formulas plus K2 extra channels)."
  [kind t]
  (case kind
    :death (into {} (mapcat (fn [r] (reference-outcomes t r)) (range 8)))
    :birth (merge (into {} (mapcat (fn [r] (reference-outcomes t r)) (range 7)))
                  {:ch-extra-a-0 (mod t 2)
                   :ch-extra-b-0 (mod t 2)})
    :merge (merge (into {} (mapcat (fn [r] (reference-outcomes t r)) (range 2 9)))
                  {:ch-extra (mod t 2)
                   :ch-shared (mod t 2)})
    :split (merge (into {} (mapcat (fn [r] (reference-outcomes t r)) (range 1 7)))
                  {:ch-a (mod t 2) :ch-b (mod t 2)
                   :ch-c (mod t 2) :ch-d (mod t 2)})))

(defn template-event [kind t]
  {:observations []
   :channels (template-channels kind t)
   :actions {:action (mod t 4) :efference (mod (inc t) 4)}})

(defn- t0-pre []
  (let [baseline (vec (for [r (range 8)]
                        (reference-region r (mapv col (range (* 8 r) (+ 8 (* 8 r)))))))
        extra {:id (reg 8) :members [] :channels {} :placement nil}
        slots (assoc (reference-slots) (reg 8) {:meta 24})]
    (st/make-state {:seed 601
                    :initial-columns (reference-columns)
                    :initial-edges (reference-edges)
                    :initial-regions (conj baseline extra)
                    :initial-slots slots})))

(defn- t1-pre []
  (let [cols64 (reference-columns)
        refs (vec (for [r (range 7)]
                    (if (= r 0)
                      {:id (reg 0) :members (mapv col (range 0 8))
                       :channels {:ch-cat-0 (ref-cat-node 0)
                                  :ch-count-0 (ref-count-node 0)
                                  :ch-extra-a-0 (cat-node :ch-extra-a-0 2 [1 1])
                                  :ch-extra-b-0 (cat-node :ch-extra-b-0 2 [1 1])}}
                      (reference-region r (mapv col (range (* 8 r) (+ 8 (* 8 r))))))))
        edges (vec (concat
                    (mapcat (fn [r]
                              (complete-edges (mapv col (range (* 8 r) (+ 8 (* 8 r)))) 0.6 true))
                            (range 7))
                    (complete-edges (mapv col (range 56 60)) 0.8 true)))
        slots (into {}
                    (concat
                     [[(reg 0) {:meta 0
                                :channels {:ch-cat-0 [7] :ch-count-0 [8]
                                           :ch-extra-a-0 [9] :ch-extra-b-0 [10]}}]]
                     (for [r (range 1 7)]
                       [(reg r) {:meta r
                                 :channels {(cat-id r) [(+ 9 (* 2 r))]
                                            (count-id r) [(+ 10 (* 2 r))]}}])))]
    (st/make-state {:seed 601
                    :initial-columns cols64
                    :initial-edges edges
                    :initial-regions refs
                    :initial-slots slots
                    :initial-birth-counters [{:columns (mapv col (range 56 60))
                                              :counter 49}]})))

(defn- t2-pre []
  (let [refs (vec (concat
                   [{:id (reg 0) :members (mapv col (range 0 4))
                     :channels {:ch-extra (cat-node :ch-extra 2 [1 1])
                                :ch-shared (cat-node :ch-shared 2 [2 1])}}
                    {:id (reg 1) :members (mapv col (range 4 8))
                     :channels {:ch-shared (cat-node :ch-shared 2 [1 3])}}]
                   (for [r (range 2 9)]
                     (reference-region r (mapv col (range (+ 8 (* 8 (- r 2)))
                                                          (+ 16 (* 8 (- r 2)))))))))
        r0-cols (mapv col (range 0 4))
        r1-cols (mapv col (range 4 8))
        edges (vec (concat
                    (complete-edges r0-cols 0.6 true)
                    (complete-edges r1-cols 0.6 true)
                    (mapcat (fn [r]
                              (complete-edges
                               (mapv col (range (+ 8 (* 8 (- r 2)))
                                                (+ 16 (* 8 (- r 2)))))
                               0.6 true))
                            (range 2 9))
                    (cross-edges r0-cols r1-cols 0.8 true)))
        slots (into {}
                    (concat
                     [[(reg 0) {:meta 0 :channels {:ch-extra [9] :ch-shared [10]}}]
                      [(reg 1) {:meta 1 :channels {:ch-shared [11]}}]]
                     (for [r (range 2 9)]
                       [(reg r) {:meta r
                                 :channels {(cat-id r) [(+ 8 (* 2 r))]
                                            (count-id r) [(+ 9 (* 2 r))]}}])))]
    (st/make-state {:seed 601
                    :initial-columns (reference-columns)
                    :initial-edges edges
                    :initial-regions refs
                    :initial-slots slots
                    :initial-merge-counters {[(reg 0) (reg 1)] 99}})))

(defn- t3-pre []
  (let [prov-a (set (mapv col (range 0 8)))
        prov-b (set (mapv col (range 8 16)))
        prov-all (set (mapv col (range 0 16)))
        r0 {:id (reg 0) :members (mapv col (range 0 16))
            :channels {:ch-a (cat-node :ch-a 2 [3 1])
                       :ch-b (cat-node :ch-b 2 [1 3])
                       :ch-c (cat-node :ch-c 2 [2 2])
                       :ch-d (cat-node :ch-d 2 [4 1])}
            :channel-provenance {:ch-a prov-a :ch-b prov-b
                                 :ch-c prov-all :ch-d prov-a}}
        refs (vec (concat [r0]
                          (for [r (range 1 7)]
                            (reference-region r (mapv col (range (+ 8 (* 8 r))
                                                                 (+ 16 (* 8 r))))))))
        comp0 (mapv col (range 0 8))
        comp1 (mapv col (range 8 16))
        edges (vec (concat
                    (complete-edges comp0 0.8 true)
                    (complete-edges comp1 0.8 true)
                    (cross-edges comp0 comp1 0.10 false)
                    (mapcat (fn [r]
                              (complete-edges
                               (mapv col (range (+ 8 (* 8 r)) (+ 16 (* 8 r))))
                               0.6 true))
                            (range 1 7))))
        slots (into {}
                    (concat
                     [[(reg 0) {:meta 0
                                :channels {:ch-a [7] :ch-b [8]
                                           :ch-c [9] :ch-d [10]}}]]
                     (for [r (range 1 7)]
                       [(reg r) {:meta r
                                 :channels {(cat-id r) [(+ 9 (* 2 r))]
                                            (count-id r) [(+ 10 (* 2 r))]}}])))]
    (st/make-state {:seed 601
                    :initial-columns (reference-columns)
                    :initial-edges edges
                    :initial-regions refs
                    :initial-slots slots
                    :initial-split-counters {(reg 0) 99}})))

(defn- build-template [kind]
  (assoc (case kind
           :death (t0-pre)
           :birth (t1-pre)
           :merge (t2-pre)
           :split (t3-pre)
           (throw (ex-info "unknown template kind" {:kind kind})))
         :candidates (reference-candidates)))

(def ^:private templates
  "Prebuilt immutable T0-T3 templates; setup happens once outside any timed loop."
  (delay {:death (build-template :death)
          :birth (build-template :birth)
          :merge (build-template :merge)
          :split (build-template :split)}))

(defn template-state
  "Immutable pre-state for T0 :death, T1 :birth, T2 :merge, T3 :split."
  [kind]
  (let [s (get @templates kind)]
    (when-not s
      (throw (ex-info "unknown template kind" {:kind kind})))
    s))

(defn epoch-template-commit [kind]
  (st/commit (template-state kind) (template-event kind 1)))

(defn- epoch-step
  "One complete template commit at event1 including staging, commit and
  arbiter select/observe on the frozen t=1 psi/reward formulas."
  [s0 a0 kind]
  (let [s1 (st/commit s0 (template-event kind 1))
        fs (candidate-features 1 8)
        [a1 info] (arb/select a0 fs)
        chosen (:chosen info)
        idx (choose-idx chosen)
        y (candidate-reward 1 idx)
        a2 (arb/observe a1 chosen (get fs chosen) y)]
    [s1 a2]))

(defn epoch-benchmark
  ([] (epoch-benchmark 200 1000))
  ([warmup timed]
   (let [kinds [:death :birth :merge :split]
         templates (mapv template-state kinds)
         arbs (mapv (fn [_] (make-arbiter 601 8)) kinds)
         run (fn [i]
               (let [k (mod i 4)]
                 (first (epoch-step (nth templates k) (nth arbs k) (nth kinds k)))))]
     (dotimes [i warmup] (run i))
     (let [res (measure-ms timed run)
           pass? (and (<= (:median-ms res) 0.5) (<= (:p99-ms res) 2.0))]
       (assoc res :target-median-ms 0.5 :target-p99-ms 2.0 :pass? pass?)))))

;; --- §5.2 scaling fixtures / cases ------------------------------------------

(defn scaling-fixture [R C M seed]
  (let [R (long R) C (long C) M (long M) seed (long seed)
        ncols (* 8 R)
        cols (vec (for [i (range ncols)]
                    {:id (col i) :atom (keyword (str "s" i)) :slice [i]
                     :position (ring-position i ncols)}))
        edges (vec (concat
                    (mapcat (fn [r]
                              (complete-edges (mapv col (range (* 8 r) (+ 8 (* 8 r))))
                                              0.6 true))
                            (range R))
                    (mapcat (fn [r]
                              (for [k (range 4)
                                    :let [a (col (+ (* 8 r) k))
                                          b (col (+ (* 8 (mod (inc r) R)) (+ 4 k)))]]
                                (edge-entry a b 0.2 false)))
                            (range R))))
        chan-by-region
        (reduce (fn [m c]
                  (let [r (mod c R)
                        cid (keyword (str "ch-" c))
                        node (if (even? c)
                               (cat-node cid 4 [(+ 1 (mod c 4)) 2 3 4])
                               (count-node cid (+ 1 (* 2 (mod c 8)))
                                           (+ 1 (mod c 8))))]
                    (assoc-in m [r cid] node)))
                {} (range C))
        regions (vec (for [r (range R)]
                       {:id (reg r)
                        :members (mapv col (range (* 8 r) (+ 8 (* 8 r))))
                        :channels (get chan-by-region r {})}))
        chan-order (sort-by (fn [[r cid]] [(pr-str (reg r)) (pr-str cid)])
                            (for [c (range C)]
                              [(mod c R) (keyword (str "ch-" c))]))
        slots (reduce (fn [m [i [r cid]]]
                        (assoc-in m [(reg r) :channels cid] [(+ R i)]))
                      (into {} (for [r (range R)]
                                 [(reg r) {:meta r :channels {}}]))
                      (map-indexed vector chan-order))
        s0 (st/make-state {:seed seed
                           :initial-columns cols
                           :initial-edges edges
                           :initial-regions regions
                           :initial-slots slots})
        cands (into {} (for [m (range M)]
                         (let [v0 (Math/sin (* 2.0 Math/PI (/ (double m) 8.0)))]
                           [(keyword (str "m" m))
                            (decision/make-head
                             {:option-values [v0 (- v0)]
                              :visits (+ 5 (* 2 (mod m 8)))})])))
        s0 (assoc s0 :candidates cands)]
    {:state s0 :arbiter (make-arbiter seed M)
     :R (long R) :C (long C) :M (long M) :seed seed
     :channels (long C) :edges (count edges) :slots (+ R C) :columns ncols
     :state-bytes (long (utf8-length (schema/canonical-edn s0)))}))

(defn scaling-active-regions
  "Active-region schedule for scaling fixtures (pre-reg Revision 3):
  R<=25 keeps the frozen single active region (t-1) mod R; for R>25 two
  deterministically offset regions {(t-1) mod R, (t-1+128) mod R} (deduped)
  keep every region/column revisited within 128 events < death patience 200."
  [R t]
  (let [R (long R)
        r (mod (dec (long t)) R)]
    (if (<= R 25)
      [r]
      (vec (distinct [r (mod (+ r 128) R)])))))

(defn scaling-event [R C t]
  (let [regions (scaling-active-regions R t)]
    {:observations (vec (for [r regions
                              k (range 8)
                              :let [i (+ (* 8 (long r)) k)]]
                          {:entity-id (col i) :features [i] :value 1.0}))
     :channels (into {} (for [c (range C)]
                          [(keyword (str "ch-" c))
                           (if (even? c)
                             (mod (+ t c) 4)
                             (mod (+ t (* 3 c)) 10))]))}))

(defn scaling-step [R C M state arbiter t]
  (let [s1 (st/commit state (scaling-event R C t))
        fs (candidate-features t M)
        [a1 info] (arb/select arbiter fs)
        chosen (:chosen info)
        idx (choose-idx chosen)
        y (candidate-reward t idx)
        a2 (arb/observe a1 chosen (get fs chosen) y)]
    [s1 a2]))

(defn- sparse-arbiter-state?
  "True when arbiter candidates use sparse per-feature posterior maps bounded
  by the feature width W (no dense W-vector copies or pair tables)."
  [arb M]
  (let [W (max 40 (* 4 M))]
    (and (= M (count (:active arb)))
         (empty? (:archived arb))
         (every? (fn [[_ st]]
                   (let [feat (:feat st)]
                     (and (map? feat)
                          (not (contains? st :mu))
                          (not (contains? st :var))
                          (<= (count feat) W)
                          (every? (fn [[f e]]
                                    (and (integer? f)
                                         (<= 0 (long f) (dec W))
                                         (vector? e)
                                         (= 3 (count e))
                                         (number? (nth e 0))
                                         (number? (nth e 1))
                                         (number? (nth e 2))))
                                  feat))))
                 (:active arb)))))

(defn- no-m2-tables?
  "Structural guard that state/arbiter storage has no quadratic pair tables:
  fixed two-option decision heads, sparse per-candidate diagonal posterior
  feature maps bounded by W, linear edge/slot/region/channel tables and no
  accumulated candidate/region pair counter tables."
  [state arb R C M]
  (let [R (long R) C (long C) M (long M)]
    (and (every? (fn [[_ h]] (= 2 (count (:option-values h))))
                 (:candidates state))
         (= M (count (:candidates state)))
         (sparse-arbiter-state? arb M)
         (empty? (:archived arb))
         (empty? (:birth-counters state))
         (empty? (:merge-counters state))
         (empty? (:split-counters state))
         (<= (count (:columns state)) (* 8 R))
         (<= (count (:regions state)) R)
         (<= (reduce + (map #(count (:channels %)) (vals (:regions state)))) C)
         (<= (count (:edges (:affinity state))) (* 32 R))
         (<= (count (:slots (:codespace state))) (+ R C)))))

(defn- max-affinity-degree [state]
  (reduce max 0 (map count (vals (:adj (:affinity state))))))

(defn- linear-memory?
  "Linear memory guard: canonical EDN bytes bounded per frozen linear unit
  (columns, stored edges, regions, channels, slots, candidates)."
  [state-bytes ncols edges R C slots M]
  (<= (long state-bytes)
      (* 4096 (+ (long ncols) (long edges) (long R) (long C)
                 (long slots) (long M)))))

(defn scaling-case [R C M seed]
  (let [{:keys [state arbiter state-bytes]} (scaling-fixture R C M seed)
        initial-bytes (long state-bytes)
        [s1 a1] (loop [i 0 s state a arbiter]
                  (if (< i 100)
                    (let [t (inc i)
                          [s' a'] (scaling-step R C M s a t)]
                      (recur (inc i) s' a'))
                    [s a]))
        res (measure-seq-ms 200 [s1 a1]
                            (fn [[s a] i]
                              (scaling-step R C M s a (+ 101 i))))
        final-state (first (:acc res))
        final-arb (second (:acc res))
        st (:stats res)
        state-bytes (long (utf8-length (schema/canonical-edn final-state)))
        R (long R) C (long C) M (long M)
        ncols (* 8 R)
        expected-edges (* 32 R)
        expected-slots (+ R C)
        arb-ok (and (= M (count (:active final-arb)))
                    (sparse-arbiter-state? final-arb M))
        max-deg (max (max-affinity-degree state)
                     (max-affinity-degree final-state))
        cap-ok (and (<= max-deg (long aff/degree-cap))
                    (= (count (:columns state)) ncols)
                    (= (count (:regions state)) R)
                    (= (count (:edges (:affinity state))) expected-edges)
                    (= (count (:slots (:codespace state))) expected-slots)
                    (= C (reduce + (map #(count (:channels %)) (vals (:regions state)))))
                    (= M (count (:candidates state)))
                    arb-ok)
        no-m2? (and (no-m2-tables? state arbiter R C M)
                    (no-m2-tables? final-state final-arb R C M))
        linear-ok (and (linear-memory? state-bytes ncols expected-edges R C
                                       expected-slots M)
                       (linear-memory? initial-bytes ncols expected-edges R C
                                       expected-slots M))
        final-state-ok (and (= (count (:columns final-state)) ncols)
                            (= (count (:regions final-state)) R)
                            (= (:region-map-epoch final-state 0) 0)
                            (= (:output-epoch final-state 0) 0))
        pass? (and final-state-ok cap-ok no-m2? linear-ok (pos? state-bytes)
                   (pos? (:p99-ms st)))]
    {:case (str "r" R "-c" C "-m" M)
     :seed (long seed) :regions R :channels C
     :candidates M
     :median-ms (:median-ms st) :mean-ms (:mean-ms st) :p99-ms (:p99-ms st)
     :state-bytes state-bytes
     :edge-count expected-edges
     :slot-count expected-slots
     :pass? (boolean pass?)}))

;; --- checkpoint benchmark ---------------------------------------------------

(defn checkpoint-benchmark
  ([] (checkpoint-benchmark 10 100))
  ([warmup timed]
   (let [{s0 :state} (reference-fixture 601)
         save (fn []
                (let [text (checkpoint/encode (checkpoint/checkpoint s0))]
                  (checkpoint/restore (checkpoint/decode text))))
         bytes (long (utf8-length (checkpoint/encode (checkpoint/checkpoint s0))))
         restored (save)
         exact? (= (checkpoint/encode (checkpoint/checkpoint s0))
                   (checkpoint/encode (checkpoint/checkpoint restored)))]
     (dotimes [_ warmup] (save))
     (let [res (measure-ms timed (fn [_] (save)))
           pass? (and exact? (<= (:median-ms res) 50.0)
                      (<= bytes 5000000))]
       {:bytes bytes
        :median-ms (:median-ms res)
        :p99-ms (:p99-ms res)
        :target-median-ms 50
        :target-max-bytes 5000000
        :pass? (boolean pass?)}))))

(defn run-perf []
  {:singleton (singleton-benchmark)
   :epoch (epoch-benchmark)
   :scaling (mapv (fn [[R C M seed]]
                    (scaling-case R C M seed))
                  [[8 16 8 800] [64 16 8 801] [256 16 8 802]
                   [8 64 8 803] [8 16 32 804] [256 64 32 805]])
   :checkpoint (checkpoint-benchmark)})
