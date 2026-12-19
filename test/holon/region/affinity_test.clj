(ns holon.region.affinity-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.affinity :as aff]
            [holon.region.state :as st]
            [holon.region.ids :as ids]
            [holon.region.checkpoint :as cp]
            [holon.bench.s1c-c0-fixtures :as fx]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-9))
(defn- edge-of [s] (aff/edge (:affinity s) (fx/col 0) (fx/col 1)))
(defn- due-entries-for [aff pair]
  (vec (for [[ev entries] (:due aff)
             e entries
             :when (= pair (:pair e))]
         (assoc e :due-key ev))))

(deftest row5b-column-window-boundary-exact
  (let [{:keys [at]} (fx/col-window-boundary)
        cols-at (fn [t] (set (keys (:columns (at t)))))
        pending-at (fn [t] (:pending (at t)))
        s1 (at 1) s20 (at 20) s21 (at 21) s22 (at 22)
        s40 (at 40) s41 (at 41) s219 (at 219) s220 (at 220)
        s221 (at 221) s222 (at 222) s260 (at 260)]
    (is (= {:a0 [1] :a1 [1] :a2 [1] :a3 [1] :a4 [1]} (:pending s1)))
    (is (empty? (cols-at 1)))
    (is (= #{:col:0 :col:1 :col:2} (cols-at 20)))
    (is (= :a0 (get-in s20 [:columns :col:0 :atom])))
    (is (= :a1 (get-in s20 [:columns :col:1 :atom])))
    (is (= :a3 (get-in s20 [:columns :col:2 :atom])))
    (is (every? #(= 20 (get-in s20 [:columns % :birth-event])) [:col:0 :col:1 :col:2]))
    (is (= {:a2 [21] :a4 [21]} (:pending s21)))
    (is (not (contains? (cols-at 21) :col:3)))
    (is (= #{:col:0 :col:1 :col:2 :col:3} (cols-at 22)))
    (is (= :a2 (get-in s22 [:columns :col:3 :atom])))
    (is (= 22 (get-in s22 [:columns :col:3 :birth-event])))
    (is (= {:a4 [21]} (pending-at 40)))
    (is (empty? (pending-at 41)))
    (is (= #{:col:0 :col:1 :col:2 :col:3} (cols-at 219)))
    (is (= #{:col:3} (cols-at 220)))
    (is (= #{:col:3} (cols-at 221)))
    (is (empty? (cols-at 222)))
    (is (empty? (cols-at 260)))
    (is (empty? (pending-at 260)))
    (is (= #{:col:0 :col:1 :col:2 :col:3}
           (get-in s222 [:ids :tombstones :columns])))
    (is (= 4 (get-in s222 [:ids :next-col])))
    (is (= :col:4 (first (ids/allocate-col (get-in s222 [:ids])))))
    (is (some #(and (= :death (:kind %)) (= :col:0 (get-in % [:from :column-id]))) (:ledger s220)))
    (is (some #(and (= :death (:kind %)) (= :col:3 (get-in % [:from :column-id]))) (:ledger s222)))))

(defn- check-col-property [seed]
  (let [event-list (vec (fx/col-property-events seed))
        states (vec (reductions st/commit (st/make-state {:seed seed}) event-list))
        atoms [:b0 :b1 :b2 :b3 :b4 :b5 :b6 :b7]
        obs-times (into {} (for [a atoms]
                             [a (vec (for [t (range 1 501)
                                           :let [ev (nth event-list (dec t))]
                                           :when (some #(= a (:entity-id %)) (:observations ev))]
                                       t))]))
        birth-time (into {}
                         (for [a atoms
                               :let [ts (get obs-times a)
                                     pairs (for [i (range (count ts))
                                                 j (range (inc i) (count ts))
                                                 :let [gap (- (nth ts j) (nth ts i))]
                                                 :when (<= gap 19)]
                                             (nth ts j))]]
                           [a (when (seq pairs) (apply min pairs))]))
        death-time (into {} (for [a atoms] [a (+ (last (get obs-times a)) 200)]))
        born (filter #(birth-time %) atoms)
        id-order (vec (sort-by (fn [a] [(birth-time a) (pr-str a)]) born))
        atom->cid (into {} (map-indexed (fn [i a] [a (ids/col-id i)]) id-order))
        cid->atom (into {} (map (fn [[a c]] [c a]) atom->cid))
        expected-at-t (fn [t]
                        (into {}
                              (for [a born
                                    :let [b (birth-time a) d (death-time a)]
                                    :when (and (<= b t) (< t d))]
                                [(atom->cid a) a])))]
    (is (= 500 (count event-list)))
    (is (apply distinct? (vals atom->cid)))
    (is (= (sort-by pr-str born) (sort-by pr-str (keys atom->cid))))
    (doseq [t (range 1 501)]
      (let [cur (nth states t)
            ev (nth event-list (dec t))
            obs-atoms (vec (distinct (map :entity-id (:observations ev))))
            window-lo (max 1 (- t 19))
            own-cur (into {} (for [[id c] (:columns cur)] [(:atom c) id]))
            exp-active (expected-at-t t)
            exp-born-now (set (for [a born :when (= t (birth-time a))] (atom->cid a)))
            exp-dead-now (set (for [a born :when (= t (death-time a))] (atom->cid a)))
            expected-pending (into {}
                                   (for [a atoms
                                         :when (not (contains? own-cur a))
                                         :let [ts (vec (filter #(and (>= % window-lo) (<= % t))
                                                               (get obs-times a)))]
                                         :when (seq ts)]
                                     [a ts]))]
        ;; active columns exactly expected birth..death midpoint
        (is (= (set (keys exp-active)) (set (keys (:columns cur))))
            (str "seed " seed " t " t " active columns"))
        (doseq [[cid a] exp-active]
          (let [c (get-in cur [:columns cid])
                last-obs (last (filter #(<= % t) (get obs-times a)))
                now-observed (contains? (set obs-atoms) a)]
            (is (= a (:atom c)))
            (is (= (birth-time a) (:birth-event c)))
            (is (= last-obs (:last-active-event c)))
            (is (= now-observed (:active? c)))))
        ;; births exact iff second observation in window, sorted atom order
        (doseq [cid exp-born-now]
          (is (not (contains? (set (keys (:columns (nth states (dec t))))) cid))
              (str "born not before seed " seed " t " t cid)))
        (doseq [cid exp-dead-now]
          (is (not (contains? (set (keys (:columns cur))) cid))
              (str "dead at exact last+200 seed " seed " t " t cid)))
        (doseq [a obs-atoms
                :when (= t (birth-time a))]
          (is (contains? (:columns cur) (atom->cid a)))
          (is (= a (get-in cur [:columns (atom->cid a) :atom]))))
        ;; pending equals unowned observations in trailing window
        (is (= expected-pending (:pending cur))
            (str "seed " seed " t " t " pending"))
        ;; IDs/tombstones monotone and never reused
        (let [born-count (count (filter #(<= (birth-time %) t) born))
              dead-ids (set (for [a born :when (<= (death-time a) t)] (atom->cid a)))]
          (is (= born-count (get-in cur [:ids :next-col])))
          (is (= dead-ids (get-in cur [:ids :tombstones :columns]))
              (str "tombstones seed " seed " t " t))
          (is (every? #(contains? (:columns cur) %) (keys exp-active)))
          (is (every? #(not (contains? (:columns cur) %)) dead-ids)))
        (is (= t (:observation-epoch cur) (:stream-event-index cur) (:last-event-index cur)))))
    (let [last (nth states 500)
          all-cols (vals atom->cid)]
      (is (= (count all-cols) (get-in last [:ids :next-col])))
      (is (= (set all-cols) (get-in last [:ids :tombstones :columns])))
      (is (empty? (:columns last)))
      (is (empty? (:pending last)))
      (is (apply distinct? all-cols)))
    states))

(deftest row5b-col-property-seeds-102-103-every-event
  (doseq [seed [102 103]]
    (let [states (check-col-property seed)
          final (last states)
          rerun (fx/run-col-property seed)]
      (is (= final rerun) (str "fixture final state seed " seed))
      (is (= (cp/encode (cp/checkpoint final))
             (cp/encode (cp/checkpoint (fx/run-col-property seed))))
          "same-seed rerun bit-identical")
      (is (= (cp/encode (cp/checkpoint final))
             (cp/encode (cp/checkpoint (last (check-col-property seed)))))
          "deterministic recomputation"))))

(deftest affinity-fixtures-seeds-201-205-exact
  (testing "seed201 aff-evict exact crossing, counter and eviction"
    (let [ev (fx/aff-evict)
          e68 (edge-of (:s68 ev))
          e69 (edge-of (:s69 ev))
          states (:states ev)]
      (is (approx= 0.100076644172 (aff/effective-a (edge-of (nth states 49)) 49)))
      (is (< (aff/effective-a (edge-of (nth states 49)) 49) 0.1001))
      (is (approx= 0.100076644172 (aff/effective-a (edge-of (nth states 49)) 49)))
      (is (> (aff/effective-a (edge-of (nth states 49)) 49) 0.10))
      (is (approx= 0.099976567528 (aff/effective-a (edge-of (nth states 50)) 50)))
      (is (<= (aff/effective-a (edge-of (nth states 50)) 50) 0.10))
      (is (= 50 (:evict-start e68)))
      (is (= 19 (:evict-counter (aff/effective-counters e68 68))))
      (is (:active? e68))
      (is (not (:active? e69)))
      (is (= 69 (:event (last (:evictions (:affinity (:s100 ev)))))))
      (is (= 1 (count (:evictions (:affinity (:s100 ev))))))
      (is (empty? (:promotions (:affinity (:s100 ev)))))
      (is (every? #(:active? (edge-of %)) (map #(nth states %) (range 0 69))))
      (is (every? #(not (:active? (edge-of %))) (map #(nth states %) (range 69 101))))
      (is (empty? (due-entries-for (:affinity (:s69 ev)) (aff/canonical-pair (fx/col 0) (fx/col 1)))))
      (is (= 2 (count (:columns (:s100 ev)))))
      (is (= {:columns #{} :regions #{}} (:tombstones (:ids (:s100 ev)))))))
  (testing "seed202 aff-promote exact values and completion event20"
    (let [pr (fx/aff-promote)
          states (:states pr)
          e19 (edge-of (:s19 pr))
          e20 (edge-of (:s20 pr))
          stored (edge-of (:s60 pr))]
      (is (approx= 0.300022089350 (aff/effective-a stored 155)))
      (is (approx= 0.299722067260 (aff/effective-a stored 156)))
      (is (not (:active? e19)))
      (is (= 1 (:promote-start e19)))
      (is (= 19 (:promote-counter (aff/effective-counters e19 19))))
      (is (:active? e20))
      (is (= 20 (:last-promote-counter e20)))
      (is (every? #(not (:active? (edge-of %))) (map #(nth states %) (range 0 20))))
      (is (every? #(:active? (edge-of %)) (map #(nth states %) (range 20 61))))
      (is (= [{:pair (aff/canonical-pair (fx/col 0) (fx/col 1)) :event 20 :kind :promote}]
             (:promotions (:affinity (:s60 pr)))))
      (is (empty? (:evictions (:affinity (:s60 pr)))))
      (is (= 2 (count (:columns (:s60 pr)))))))
  (testing "seed203 aff-promote-reset exact reset event8"
    (let [rr (fx/aff-promote-reset)
          e7 (edge-of (:s7 rr))
          e8 (edge-of (:s8 rr))]
      (is (approx= 0.300192523965 (aff/effective-a e7 7)))
      (is (approx= 0.299892331441 (aff/effective-a e8 8)))
      (is (= 7 (:promote-counter (aff/effective-counters e7 7))))
      (is (= 0 (:promote-counter (aff/effective-counters e8 8))))
      (is (not (:active? e7)))
      (is (not (:active? e8)))
      (is (not (:active? (edge-of (:s50 rr)))))
      (is (empty? (:promotions (:affinity (:s50 rr)))))
      (is (empty? (:evictions (:affinity (:s50 rr)))))))
  (testing "seed204 aff-reschedule touch, stale due ignored, analytic next crossing"
    (let [ar (fx/aff-reschedule)
          e55 (edge-of (:s55 ar))
          e100 (edge-of (:s100 ar))
          pair (aff/canonical-pair (fx/col 0) (fx/col 1))
          gs (loop [g (:affinity (:s100 ar)) t 101 acc [(:affinity (:s100 ar))]]
               (if (> t 253)
                 acc
                 (recur (aff/process-due-at g t) (inc t) (conj acc (aff/process-due-at g t)))))
          g-at (fn [t] (nth gs (- t 100)))]
      (is (approx= 0.099477683457 (aff/effective-a {:a 0.105 :last 1} 55)))
      (is (approx= 0.119503799284 (:a e55)))
      (is (= 55 (:last e55)))
      (is (:active? e55))
      (is (= 0 (:evict-counter (aff/effective-counters e55 55))))
      (is (:active? (edge-of (nth (:states ar) 69))))
      (is (empty? (:evictions (:affinity (nth (:states ar) 69)))))
      (is (empty? (:evictions (:affinity (:s100 ar)))))
      (is (empty? (:promotions (:affinity (:s100 ar)))))
      (is (approx= 0.100008892263 (aff/effective-a e100 233)))
      (is (approx= 0.099908883370 (aff/effective-a e100 234)))
      (is (:active? (aff/edge (g-at 233) (fx/col 0) (fx/col 1))))
      (is (:active? (aff/edge (g-at 234) (fx/col 0) (fx/col 1))))
      (is (= 234 (:evict-start (aff/edge (g-at 234) (fx/col 0) (fx/col 1)))))
      (is (= 1 (:evict-counter (aff/effective-counters (aff/edge (g-at 234) (fx/col 0) (fx/col 1)) 234))))
      (is (:active? (aff/edge (g-at 252) (fx/col 0) (fx/col 1))))
      (is (not (:active? (aff/edge (g-at 253) (fx/col 0) (fx/col 1)))))
      (is (= 253 (:event (last (:evictions (g-at 253))))))
      (is (= 1 (count (:evictions (g-at 253)))))
      (is (= [] (:evictions (g-at 252))))))
  (testing "seed205 aff-lifecycle-graph active graph and birth at69"
    (let [lg (fx/aff-lifecycle-graph)
          states (:states lg)
          s19 (nth states 19)
          s20 (:s20 lg)
          s68 (:s68 lg)
          s69 (:s69 lg)
          e19 (edge-of s19)
          e20 (edge-of s20)
          c4 (mapv fx/col (range 4))]
      (is (not (:active? e19)))
      (is (:active? e20))
      (is (= 6 (count (:promotions (:affinity s20)))))
      (is (every? #(and (= 20 (:event %)) (= :promote (:kind %))) (:promotions (:affinity s20))))
      (is (approx= 0.343409512203 (aff/mean-active-affinity (:affinity s20) c4 20)))
      (is (approx= 0.326980040824 (aff/mean-active-affinity (:affinity s69) c4 69)))
      (doseq [t (range 0 69)]
        (is (empty? (:regions (nth states t))) (str "no region before t " t)))
      (doseq [t (range 20 69)]
        (is (= (- t 19) (get (:birth-counters (nth states t)) (ids/sorted-ids c4)))
            (str "birth counter t " t)))
      (is (empty? (:regions s68)))
      (is (= #{:region:0} (set (keys (:regions s69)))))
      (is (= [:col:0 :col:1 :col:2 :col:3]
             (get-in s69 [:regions :region:0 :members])))
      (is (= 69 (get-in s69 [:regions :region:0 :birth-event])))
      (is (= 0 (get-in s69 [:regions :region:0 :meta-slot])))
      (is (= 1 (:region-map-epoch s69) (:output-epoch s69)))
      (is (= 4 (count (:columns (:s80 lg))))))))

(deftest bounded-pair-generation-evidence-and-pruning
  (testing "touch cap64 and priority order ring pairs"
    (let [active (mapv #(keyword (str "col:" %)) (range 30))
          sorted-active (vec (sort-by pr-str active))
          n (count sorted-active)
          ring (vec (distinct (for [d (range 1 n) i (range n)]
                                (aff/canonical-pair (nth sorted-active i)
                                                    (nth sorted-active (mod (+ i d) n))))))
          res (aff/candidate-pairs (aff/make-graph) active {})
          pairs (:pairs res)]
      (is (= 64 (count pairs)))
      (is (apply distinct? pairs))
      (is (every? (fn [p] (not= (first p) (second p))) pairs))
      (is (= (take 64 ring) pairs))))
  (testing "hint priority, weights and dedup max evidence"
    (let [c0 (fx/col 0) c1 (fx/col 1) c2 (fx/col 2)
          g (aff/init-graph [[c0 c1 {:a 0.5 :active? false :last 1}]])
          hints {:relations [[c2 c0]]
                 :affinity {[c1 c2] 0.7}}
          res (aff/candidate-pairs g [c0 c1 c2] hints)
          p02 (aff/canonical-pair c0 c2)
          p12 (aff/canonical-pair c1 c2)
          p01 (aff/canonical-pair c0 c1)]
      (is (= [p02 p12] (take 2 (:pairs res))))
      (is (= {p02 1.0 p12 0.7} (:hint-evidence res)))
      (is (some #{p01} (:pairs res)))
      (is (= 3 (count (:pairs res))))))
  (testing "evidence rule: one active endpoint e=0; both active e=1; explicit weights"
    (let [c0 (fx/col 0) c1 (fx/col 1)
          pair (aff/canonical-pair c0 c1)]
      ;; existing edge with only one active endpoint and no hint -> e=0.0
      (let [g (aff/init-graph [[c0 c1 {:a 0.8 :active? false :last 1}]])
            [g' touched] (aff/touch-pairs g [c0] {} 2)
            e (aff/edge g' c0 c1)]
        (is (= 1 touched))
        (is (approx= (* 0.95 0.8 (Math/pow 0.999 1)) (:a e)))
        (is (= 2 (:last e)))
        (is (not (:active? e))))
      ;; existing edge with both endpoints active -> e=1.0
      (let [g (aff/init-graph [[c0 c1 {:a 0.2 :active? false :last 1}]])
            [g' touched] (aff/touch-pairs g [c0 c1] {} 2)
            e (aff/edge g' c0 c1)]
        (is (= 1 touched))
        (is (approx= (+ (* 0.95 0.2 (Math/pow 0.999 1)) 0.05) (:a e))))
      ;; new ring pair co-activity -> e=1.0, a=.05
      (let [[g' touched] (aff/touch-pairs (aff/make-graph) [c0 c1] {} 1)
            e (aff/edge g' c0 c1)]
        (is (= 1 touched))
        (is (approx= 0.05 (:a e)))
        (is (= 1 (:last e)))
        (is (not (:active? e))))
      ;; explicit affinity hint weight with neither endpoint active
      (let [[g' _] (aff/touch-pairs (aff/make-graph) []
                                    {:affinity {[c0 c1] 0.5}} 3)
            e (aff/edge g' c0 c1)]
        (is (approx= 0.025 (:a e)))
        (is (= 3 (:last e))))
      ;; explicit hint weight 1.0
      (let [[g' _] (aff/touch-pairs (aff/make-graph) [] {:relations [[c0 c1]]} 3)
            e (aff/edge g' c0 c1)]
        (is (approx= 0.05 (:a e))))
      ;; group hint only among active columns and weight .5 when not both active
      (let [res (aff/candidate-pairs (aff/make-graph) [c0] {:groups [[c0 c1]]})]
        (is (empty? (:pairs res))))
      (let [res (aff/candidate-pairs (aff/make-graph) [c0 c1] {:groups [[c0 c1]]})]
        (is (= 0.5 (get (:hint-evidence res) pair))))
      (is (true? (contains? (set (:pairs (aff/candidate-pairs
                                          (aff/make-graph) [c0 c1] {}))) pair)))))
  (testing "prune threshold and lazy decay"
    (let [g (aff/init-graph [[(fx/col 0) (fx/col 1) {:a 0.004 :active? false :last 1}]])
          [g' touched] (aff/touch-pairs g [(fx/col 0)] {} 2)]
      (is (= 1 touched))
      (is (nil? (aff/edge g' (fx/col 0) (fx/col 1))))
      (is (empty? (:adj g')))
      (is (= 0 (aff/prune-count g'))))
    (let [e {:a 0.8 :last 1}]
      (is (approx= 0.8 (aff/effective-a e 1)))
      (is (approx= (* 0.8 (Math/pow 0.999 49)) (aff/effective-a e 50)))
      (is (> (aff/effective-a e 1) (aff/effective-a e 99)))
      (is (approx= (* 0.8 (Math/pow 0.999 99)) (aff/effective-a e 100))))))

(deftest scheduler-reset-cancellation-and-stale-version
  (let [c0 (fx/col 0) c1 (fx/col 1)
        pair (aff/canonical-pair c0 c1)]
    (testing "decay below enter resets promote without promotion"
      (let [g (aff/init-graph [[c0 c1 {:a 0.305 :active? false :last 1}]])
            g17 (aff/process-due-at g 17)
            g18 (aff/process-due-at g17 18)
            g20 (aff/process-due-at g18 20)]
        (is (approx= 0.300156429754 (aff/effective-a (aff/edge g17 c0 c1) 17)))
        (is (approx= 0.299856273324 (aff/effective-a (aff/edge g18 c0 c1) 18)))
        (is (not (:active? (aff/edge g18 c0 c1))))
        (is (nil? (:promote-start (aff/edge g18 c0 c1))))
        (is (not (:active? (aff/edge g20 c0 c1))))
        (is (empty? (:promotions g20)))))
    (testing "touch cancels stale scheduled due entry via version"
      (let [g (aff/init-graph [[c0 c1 {:a 0.305 :active? false :last 1}]])
            [g' _] (aff/touch-pairs g [c0] {} 2)
            g20 (aff/process-due-at g' 20)]
        (is (not (:active? (aff/edge g' c0 c1))))
        (is (nil? (:promote-start (aff/edge g' c0 c1))))
        (is (< (:a (aff/edge g' c0 c1)) 0.30))
        (is (empty? (due-entries-for (:affinity g') pair)))
        (is (not (:active? (aff/edge g20 c0 c1))))
        (is (empty? (:promotions g20)))))
    (testing "stale due version is discarded"
      (let [g (aff/init-graph [[c0 c1 {:a 0.35 :active? false :last 1}]])
            edge-version (long (:version (aff/edge g c0 c1)))
            g-stale (update-in (:edges g) [pair :version] inc)
            g2 (assoc g :edges g-stale)
            g20 (aff/process-due-at g2 20)]
        (is (pos? edge-version))
        (is (not (:active? (aff/edge g20 c0 c1))))
        (is (empty? (:promotions g20)))))
    (testing "reschedule cancels old eviction due at69"
      (let [ar (fx/aff-reschedule)
            e55 (edge-of (:s55 ar))
            entries (due-entries-for (:affinity (:s100 ar)) pair)]
        (is (= [] (:evictions (:affinity (:s55 ar)))))
        (is (= [] (filter #(= 69 (:due-key %)) entries)))
        (is (some #(and (= 234 (:due-key %)) (= :evict-cross (:kind %))) entries))
        (is (= 0 (:evict-counter (aff/effective-counters e55 55))))))))

(deftest low-weight-new-hint-prune-preserves-graph
  (let [c0 (fx/col 0) c1 (fx/col 1) c2 (fx/col 2)
        g0 (aff/init-graph [[c0 c1 {:a 0.5 :active? false :last 1}]])
        [g1 touched] (aff/touch-pairs g0 [] {:affinity {[c0 c2] 0.01}} 2)]
    (is (= 1 touched))
    (is (map? g1) "new low-weight pair must not wipe affinity graph")
    (is (= 1 (aff/prune-count g1)))
    (is (some? (aff/edge g1 c0 c1)))
    (is (nil? (aff/edge g1 c0 c2)))
    (testing "subsequent commit remains valid after pruned low-weight hint"
      (let [s0 (st/make-state {:seed 206
                               :initial-columns (fx/cols 3)
                               :initial-edges [[c0 c1 {:a 0.5 :active? false :last 1}]]})
            s1 (st/commit s0 {:hints {:affinity {[c0 c2] 0.01}}})]
        (is (map? (:affinity s1)))
        (is (some? (aff/edge (:affinity s1) c0 c1)))
        (is (nil? (aff/edge (:affinity s1) c0 c2)))
        (is (= 3 (count (:columns s1))))
        (is (= 1 (:observation-epoch s1) (:stream-event-index s1)))
        (is (= 0 (:output-epoch s1)))))))

(deftest candidate-cache-invalidates-on-edge-add-and-remove
  (let [c0 (fx/col 0) c1 (fx/col 1)
        pair (aff/canonical-pair c0 c1)]
    (testing "edge birth invalidates cached candidate pairs for same active set"
      (let [[g1 _] (aff/touch-pairs (aff/make-graph) [c0] {} 1)
            _ (is (empty? (:pairs (aff/candidate-pairs g1 [c0] {}))))
            [g2 _] (aff/touch-pairs g1 [c0 c1] {} 2)
            _ (is (some? (aff/edge g2 c0 c1)))
            [g3 touched] (aff/touch-pairs g2 [c0] {} 3)
            e (aff/edge g3 c0 c1)]
        (is (pos? touched))
        (is (= 3 (:last e)) "cached active set must touch newly born edge")
        (is (approx= (* 0.95 0.05 (Math/pow 0.999 1)) (:a e)))))
    (testing "remove-edge-public invalidates cached candidate pairs"
      (let [g0 (aff/init-graph [[c0 c1 {:a 0.5 :active? false :last 1}]])
            _ (is (seq (:pairs (aff/candidate-pairs g0 [c0] {}))))
            g1 (aff/remove-edge-public g0 pair)]
        (is (nil? (aff/edge g1 c0 c1)))
        (is (empty? (:adj g1)))
        (is (empty? (:pairs (aff/candidate-pairs g1 [c0] {}))))))))

(deftest degree-cap-enforced-with-tie-and-eviction-record
  (testing "new edge over cap evicts smallest effective edge, tie largest neighbor ID"
    (let [center (fx/col 0)
          neighbors (mapv #(keyword (str "col:" %)) (range 1 17))
          low-tie #{:col:3 :col:12}
          specs (mapv (fn [n]
                        [center n {:a (if (contains? low-tie n) 0.02 0.5)
                                   :active? false :last 1}])
                      neighbors)
          new-col :col:99
          g0 (aff/init-graph specs)
          _ (is (= 16 (count (get (:adj g0) center))))
          [g1 touched] (aff/touch-pairs g0 [] {:affinity {[center new-col] 1.0}} 1)
          evicted (aff/canonical-pair center :col:3)]
      (is (= 1 touched))
      (is (<= (count (get (:adj g1) center)) (long aff/degree-cap)))
      (is (some? (aff/edge g1 center new-col)) "new edge 0.05 beats 0.02 tie victims")
      (is (nil? (aff/edge g1 center :col:3))
          "tie between col:3 and col:12 evicts lexicographically largest col:3")
      (is (some? (aff/edge g1 center :col:12)))
      (is (nil? (get (:adj g1) :col:3)))
      (is (not (contains? (get (:adj g1) :col:3 #{}) center)))
      (is (= 16 (aff/prune-count g1)))
      (is (some #(and (= evicted (:pair %)) (= 1 (:event %)) (= :evict (:kind %)))
                (:evictions g1)))
      (is (empty? (due-entries-for g1 evicted)))))
  (testing "both endpoints over cap each evict a local smallest edge"
    (let [a (fx/col 0) b (fx/col 1)
          as (mapv #(keyword (str "col:a" %)) (range 16))
          bs (mapv #(keyword (str "col:b" %)) (range 16))
          specs (vec (concat
                      (map (fn [n] [a n {:a 0.02 :active? false :last 1}]) as)
                      (map (fn [n] [b n {:a 0.03 :active? false :last 1}]) bs)))
          g0 (aff/init-graph specs)
          [g1 _] (aff/touch-pairs g0 [] {:affinity {[a b] 1.0}} 1)]
      (is (<= (count (get (:adj g1) a)) (long aff/degree-cap)))
      (is (<= (count (get (:adj g1) b)) (long aff/degree-cap)))
      (is (some? (aff/edge g1 a b)))
      (is (= 2 (count (:evictions g1)))))))

(deftest commit-co-observation-prevents-boundary-eviction
  (let [c0 (fx/col 0) c1 (fx/col 1)
        s0 (st/make-state {:seed 201 :initial-columns (fx/two-cols)
                           :initial-edges {[c0 c1] {:a 0.105 :active? true :last 1}}})
        pair (aff/canonical-pair c0 c1)
        [s68 _] (loop [i 0 s s0]
                  (if (< i 68)
                    (let [s' (st/commit s {})] (recur (inc i) s'))
                    [s i]))
        s69-co (st/commit s68 {:observations [{:entity-id c0} {:entity-id c1}]})
        e-co (aff/edge (:affinity s69-co) c0 c1)]
    (testing "empty event 69 evicts as before"
      (let [s69 (st/commit s68 {})
            e69 (aff/edge (:affinity s69) c0 c1)]
        (is (not (:active? e69)))
        (is (= 1 (count (:evictions (:affinity s69)))))
        (is (= pair (:pair (first (:evictions (:affinity s69))))))))
    (testing "co-active event 69 keeps edge active and records no eviction"
      (is (:active? e-co))
      (is (= 69 (:last e-co)))
      (is (nil? (:evict-start e-co)))
      (is (empty? (:evictions (:affinity s69-co))))
      (is (every? #(> (long (:due-key %)) 69)
                  (due-entries-for (:affinity s69-co) pair))
          "cancelled/rescheduled due entries are future-only"))))


(deftest closed-form-first-k-boundary-fallback-parity
  (let [c0 (fx/col 0) c1 (fx/col 1)
        iterative-k (fn [a]
                      (loop [k 0 raw (double a)]
                        (if (<= raw 0.10) k (recur (inc k) (* raw 0.999)))))]
    (doseq [a [0.10000000000000002
               (* 0.10000000000000002 (Math/pow 0.999 -37))
               (* 0.10000000000000002 (Math/pow 0.999 -179))
               0.105 0.5 0.30000000000000004 0.1000000001]]
      (let [k (iterative-k a)
            due (+ 1 (long k))
            g (aff/init-graph [[c0 c1 {:a a :active? true :last 1}]])
            g-before (aff/process-due-at g (dec due))
            g-due (aff/process-due-at g-before due)]
        (is (> a 0.10))
        (is (nil? (:evict-start (aff/edge g-before c0 c1)))
            (str "no premature crossing for a=" a))
        (is (= due (:evict-start (aff/edge g-due c0 c1)))
            (str "closed-form boundary due=" due " for a=" a))))))


(deftest active-edge-components-adj-parity
  (let [cs (mapv fx/col (range 8))
        specs (concat
               (for [i (range 4) j (range (inc i) 4)]
                 [(cs i) (cs j) {:a 0.8 :active? true :last 1}])
               [[(cs 4) (cs 5) {:a 0.8 :active? false :last 1}]
                [(cs 5) (cs 6) {:a 0.8 :active? true :last 1}]])
        g (aff/init-graph (vec specs))
        comps-all (aff/active-edge-components g (subvec cs 0 7))
        comps-sub (aff/active-edge-components g (subvec cs 0 4))]
    (is (= #{#{(cs 0) (cs 1) (cs 2) (cs 3)} #{(cs 4)} #{(cs 5) (cs 6)}}
           (set (map set comps-all))))
    (is (= [#{(cs 0) (cs 1) (cs 2) (cs 3)}] (mapv set comps-sub)))
    (is (= [] (aff/active-edge-components g [])))))

(deftest uniform-touch-fallback-preserves-unmatched-due-entries
  (let [cs (mapv fx/col (range 4))
        specs (vec (for [i (range 4) j (range (inc i) 4)]
                     [(cs i) (cs j) {:a 0.6 :active? true :last 1}]))
        g0 (aff/init-graph specs)
        due-key (first (keys (:due g0)))
        extra {:pair (aff/canonical-pair (cs 0) (cs 2))
               :kind :synthetic-extra :version -7 :due due-key}
        g (update-in g0 [:due due-key] conj extra)
        [g' touched] (aff/touch-pairs g cs {} 2)
        entries (vec (for [[ev es] (:due g') e es :when (= ev due-key)] e))]
    (is (= 6 touched))
    (is (some #(= extra %) entries)
        "non-matching due entries at the same key survive the fallback filter")
    (is (every? #(= 2 (:last (aff/edge g' (first %) (second %)))) specs))))
