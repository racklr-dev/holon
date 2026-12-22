(ns holon.agent.metastable-test
  (:require [clojure.edn :as edn]
            [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.metastable :as m]))

(defn- group-edges
  "Build a symmetric weighted graph over groups of microstates: strong
  complete (including self) edges inside groups and weak edges between
  groups."
  [groups inner self-w weak]
  (let [pairs (fn [xs] (for [a xs b xs] [a b]))
        within (for [g groups
                     [a b] (pairs g)
                     :when (or (not= a b) (pos? (double self-w)))]
                 [a b (if (= a b) self-w inner)])
        between (for [g1 groups g2 groups
                      :when (neg? (compare (pr-str (first g1))
                                           (pr-str (first g2))))
                      a g1 b g2
                      [from to] [[a b] [b a]]]
                  [from to weak])]
    (vec (concat within between))))

(defn- edge-counts [edges]
  (reduce (fn [counts [from to weight]]
            (update counts from (fn [row] (update (or row {}) to (fnil + 0.0) weight))))
          {} edges))

(defn- two-room-evidence []
  {:edges (group-edges [[:a1 :a2] [:b1 :b2]] 20.0 20.0 1.0)})

(defn- three-cluster-evidence []
  {:edges (group-edges [[:a1 :a2] [:b1 :b2] [:c1 :c2]] 20.0 20.0 1.0)})

(defn- merged-cluster-evidence []
  {:edges (group-edges [[:a1 :a2] [:b1 :b2 :c1 :c2]] 20.0 20.0 1.0)})

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-9))

(defn- basin-of [partition micro]
  (get-in partition [:micro->basin micro]))

(defn- members-by-basin [partition]
  (into {} (for [[bid members] (:basin->micros partition)]
             [bid (set members)])))

(deftest partition-evidence-matches-hand-computed-dirichlet-bic
  (let [counts {:a {:b 2.0} :b {:a 2.0}}
        evidence (m/partition-evidence counts [#{:a} #{:b}]
                                       {:alpha 1.0 :beta 1.0 :structure-penalty 0.0})]
    (is (approx= (* -4.0 (Math/log 2.0))
                 (:log-marginal-likelihood evidence)))
    (is (approx= (* 2.0 (Math/log 4.0)) (:bic-penalty evidence)))
    (is (zero? (double (:log-prior-penalty evidence))))
    (is (approx= (+ (* -4.0 (Math/log 2.0)) (* -2.0 (Math/log 4.0)))
                 (:log-evidence evidence))))
  (let [zero (m/partition-evidence {} [#{:a}] {:structure-penalty 0.0})]
    (is (approx= (- (Math/log 2.0)) (:log-marginal-likelihood zero)))
    (is (zero? (double (:bic-penalty zero))))
    (is (approx= (- (Math/log 2.0)) (:log-evidence zero))))
  (is (thrown? Exception (m/partition-evidence {} [#{:a}] {:alpha 0.0}))))

(deftest candidate-posteriors-normalize-and-handle-empty-and-tied-inputs
  (let [counts (edge-counts (group-edges [[:a1 :a2] [:b1 :b2]] 20.0 20.0 0.0))
        compared (m/compare-partition-candidates
                  counts [[#{:a1 :a2 :b1 :b2}] [#{:a1 :a2} #{:b1 :b2}]]
                  {:alpha 1.0 :beta 1.0 :structure-penalty 0.0})]
    (is (= 2 (count compared)))
    (is (approx= 1.0 (reduce + 0.0 (map #(Math/exp (double (:log-posterior %)))
                                        compared))))
    (is (> (double (:log-posterior (second compared)))
           (double (:log-posterior (first compared))))))
  (is (= [] (m/compare-partition-candidates {} [] {})))
  (let [tied (m/compare-partition-candidates {} [[#{:a}] [#{:b}]] {})]
    (is (approx= (:log-posterior (first tied))
                 (:log-posterior (second tied))))
    (is (approx= (Math/log 0.5) (:log-posterior (first tied))))))

(deftest metastable-two-room-bottleneck-and-portals
  (let [opts {:min-edge-count 1.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 2 :min-timescale-separation 1.5
              :min-dwell-ratio 0.75 :max-boundary-flux 0.25 :likelihood-tau 1.0}
        p (m/discover-partition (two-room-evidence) opts)
        members (members-by-basin p)
        a-bid (basin-of p :a1)
        b-bid (basin-of p :b1)
        p2 (-> p
               (m/update-portals :a1 :a2)
               (m/update-portals :a1 :b1)
               (m/update-portals :a2 :b1)
               (m/update-portals :b2 :a1))
        probs (m/portal-probs p2 a-bid b-bid)]
    (is (= :partition (:status p)))
    (is (= 2 (:n-basins (:metrics p))))
    (is (= #{:a1 :a2} (get members a-bid)))
    (is (= #{:b1 :b2} (get members b-bid)))
    (is (= (set/union (get members a-bid) (get members b-bid))
           (set (:canonical-order p))))
    (is (contains? (get-in p [:adjacency a-bid]) b-bid))
    (is (contains? (get-in p [:adjacency b-bid]) a-bid))
    (is (> (double (get-in p [:metrics :internal-dwell-ratio])) 0.75))
    (is (< (double (get-in p [:metrics :boundary-flux])) 0.25))
    (is (> (double (get-in p [:metrics :log-evidence-gain])) 0.0)
        "block-model evidence gain over the flat null is positive")
    (is (> (double (get-in p [:metrics :bayes-factor])) 1.0))
    (is (> (double (get-in p [:metrics :modularity])) 0.3))
    (is (= 1 (long (get-in p2 [:portals [a-bid b-bid] :a1]))))
    (is (= 1 (long (get-in p2 [:portals [a-bid b-bid] :a2]))))
    (is (= 1 (long (get-in p2 [:portals [b-bid a-bid] :b2]))))
    (is (= {:a1 0.5 :a2 0.5} probs))
    (is (== 1.0 (reduce + 0.0 (vals probs))))
    (is (= p2 (edn/read-string (pr-str p2))))
    (is (= p2 (m/restore (m/snapshot p2))))))

(deftest metastable-three-clusters-nested-graph
  (let [opts {:min-edge-count 1.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 2 :min-timescale-separation 1.5
              :min-dwell-ratio 0.75 :max-boundary-flux 0.25}
        p (m/discover-partition (three-cluster-evidence) opts)
        members (members-by-basin p)]
    (is (= :partition (:status p)))
    (is (= 3 (:n-basins (:metrics p))))
    (is (= #{#{:a1 :a2} #{:b1 :b2} #{:c1 :c2}} (set (vals members))))
    (is (= 6 (:n-micro (:metrics p))))
    (is (> (double (get-in p [:metrics :log-evidence-gain])) 0.0))
    (is (>= (double (get-in p [:metrics :modularity])) 0.5))
    (is (= 1 (long (get-in p [:metrics :basin-diameter]))))
    (is (pos? (double (get-in p [:basins (basin-of p :a1) :confidence]))))))

(deftest metastable-flat-and-degenerate-graphs-do-not-partition
  (let [opts {:min-edge-count 1.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 2 :min-timescale-separation 1.5
              :min-dwell-ratio 0.75 :max-boundary-flux 0.25}
        complete {:states [:a :b :c :d]
                  :edges (for [a [:a :b :c :d] b [:a :b :c :d] :when (not= a b)]
                           [a b 1.0])}
        p-complete (m/discover-partition complete opts)
        single (m/discover-partition {:states [:s] :edges [[:s :s 5.0]]} opts)
        empty (m/discover-partition {:states [] :edges []} opts)
        isolated (m/discover-partition
                  {:states [:x :y]
                   :edges [[:x :y 0.0]]} opts)]
    (is (= :flat (:status p-complete)))
    (is (<= (:n-basins (:metrics p-complete)) 1))
    (is (not= :partition (:status single)))
    (is (= :no-partition (:status empty)))
    (is (not= :partition (:status isolated)))
    (is (= [:x :y] (:canonical-order isolated)))))

(deftest metastable-disconnected-and-noisy-edges
  (let [opts {:min-edge-count 2.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 1 :min-timescale-separation 1.5
              :min-dwell-ratio 0.6 :max-boundary-flux 0.4}
        ev {:states [:a1 :a2 :b1 :b2 :z]
            :edges (concat (group-edges [[:a1 :a2] [:b1 :b2]] 20.0 20.0 1.0)
                           [[:a1 :b1 0.5] [:b2 :a2 0.5]])}
        p (m/discover-partition ev opts)
        members (members-by-basin p)]
    (is (= :partition (:status p)))
    (is (= #{:a1 :a2 :b1 :b2 :z} (set (:canonical-order p))))
    (is (= #{:a1 :a2} (get members (basin-of p :a1))))
    (is (= #{:b1 :b2} (get members (basin-of p :b1))))
    (is (= #{:z} (get members (basin-of p :z))))
    (is (not= (basin-of p :a1) (basin-of p :b1)))
    (is (= p (edn/read-string (pr-str p))))))

(deftest metastable-consolidation-cadence-hysteresis-and-transfers
  (let [opts {:consolidation-interval 4 :min-evidence-observations 4
              :min-edge-count 1.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 2 :min-timescale-separation 1.5
              :min-dwell-ratio 0.75 :max-boundary-flux 0.25
              :partition-hysteresis {:cadences 2 :min-overlap 0.5}
              :max-basins 8}
        c0 (m/make-partitioner opts)
        c1 (reduce (fn [c _]
                     (m/observe-transition c :a1 :a2))
                   c0 (range 3))]
    (is (= 3 (long (:tick c1))))
    (is (nil? (:partition c1))
        "no partitioning before cadence/evidence threshold")
    (is (= 4 (long (:next-due-tick c1))))
    (testing "initial adoption and merge hysteresis with grounding registry"
      (let [c2 (m/consolidate c1 (three-cluster-evidence))
            p-old (:partition c2)
            c3 (m/consolidate c2 (merged-cluster-evidence))
            c4 (m/consolidate c3 (merged-cluster-evidence))
            p-new (:partition c4)
            reg2 (:registry c2)
            reg4 (:registry c4)
            tr (:last-transfer c4)]
        (is (= :partition (:status p-old)))
        (is (= 3 (count (:basin->micros p-old))))
        (is (= 3 (count (:active reg2))))
        (is (= (set (keys (:basin->micros p-old))) (set (:active reg2))))
        (is (= p-old (:partition c3))
            "first differing candidate is pending, not adopted")
        (is (= :pending (:status (:last-result c3))))
        (is (= p-new (:partition c4)))
        (is (= 2 (count (:basin->micros p-new))))
        (is (= reg2 (:registry-before c4))
            "pre-merge registry remains available to downstream evidence transfers")
        (is (= :merge (:kind tr)))
        (is (seq (:retired-ids tr)))
        (is (some? (:survivor-id tr)))
        (is (vector? (:new-ids tr)))
        (is (= (set (keys (:basin->micros p-new))) (set (:active reg4))))
        (is (every? #(contains? (:archived reg4) %) (:retired-ids tr)))
        (is (contains? tr :counts-transfer))
        (is (contains? tr :portal-transfer))
        (is (contains? tr :duration-transfer))
        (is (contains? tr :option-remap))
        (is (= p-new (:partition (m/restore (m/snapshot c4)))))
        (is (= c4 (edn/read-string (pr-str c4))))))
    (testing "candidate hysteresis resets on disagreeing cadence"
      (let [c2 (m/consolidate c1 (three-cluster-evidence))
            c3 (m/consolidate c2 (merged-cluster-evidence))
            c4 (m/consolidate c3 (two-room-evidence))
            c5 (m/consolidate c4 (merged-cluster-evidence))
            c6 (m/consolidate c5 (merged-cluster-evidence))]
        (is (= (:partition c2) (:partition c5))
            "unstable candidates do not thrash the partition")
        (is (= :pending (:status (:last-result c5))))
        (is (= 1 (long (:pending-count c5))))
        (is (= (:partition c6) (:pending-candidate c5))
            "stable repeated candidate is adopted after hysteresis")
        (is (= 2 (count (:basin->micros (:partition c6)))))
        (is (= :merge (:kind (:last-result c6))))))))


(deftest metastable-split-transfer-and-registry-bounds
  (let [opts {:consolidation-interval 4 :min-evidence-observations 4
              :min-edge-count 1.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 2 :min-timescale-separation 1.5
              :min-dwell-ratio 0.75 :max-boundary-flux 0.25
              :partition-hysteresis {:cadences 2 :min-overlap 0.5}
              :max-basins 8}
        c0 (m/make-partitioner opts)
        c1 (m/consolidate c0 (merged-cluster-evidence))
        p1 (:partition c1)
        p1a (m/update-portals p1 :a1 :b1)
        c1 (assoc c1 :partition p1a)
        c2 (m/consolidate c1 (three-cluster-evidence))
        c3 (m/consolidate c2 (three-cluster-evidence))
        p2 (:partition c3)
        tr (:last-transfer c3)
        reg (:registry c3)
        c-bound (m/consolidate (m/make-partitioner (assoc opts :max-basins 2))
                               (three-cluster-evidence))]
    (is (= 2 (count (:basin->micros p1))))
    (is (= p1a (:partition c2)) "split candidate waits for hysteresis")
    (is (= 3 (count (:basin->micros p2))))
    (is (= :split (:kind tr)))
    (is (seq (:new-ids tr)))
    (is (= (set (keys (:basin->micros p2))) (set (:active reg))))
    (is (every? #(contains? (:archived reg) %) (:retired-ids tr)))
    (is (contains? tr :counts-transfer))
    (is (contains? tr :portal-transfer))
    (is (contains? tr :duration-transfer))
    (is (contains? tr :option-remap))
    (is (contains? (:portals p2) [[:basin :a1] [:basin :b1]])
        "portal counts survive repartition remapping")
    (is (nil? (:partition c-bound)))
    (is (= :rejected (:status (:last-result c-bound))))
    (is (thrown? Exception
                 (m/restore (assoc (m/snapshot c3)
                                   :partition (assoc p2 :status :bad)))))
    (is (= c3 (m/restore (m/snapshot c3))))))


(deftest metastable-observe-transition-cadence-consolidates-accumulated-counts
  (let [opts {:consolidation-interval 4 :min-evidence-observations 4
              :min-edge-count 1.0 :min-clusters 2 :max-clusters 2
              :min-basin-size 1 :min-timescale-separation 1.2
              :min-dwell-ratio 0.4 :max-boundary-flux 0.65
              :partition-hysteresis {:cadences 1 :min-overlap 0.5}
              :max-basins 4}
        c0 (m/make-partitioner opts)
        c1 (reduce (fn [c [a b]] (m/observe-transition c a b))
                   c0 [[0 1] [1 0] [2 3] [3 2]])
        p (:partition c1)]
    (is (= 4 (long (:tick c1))))
    (is (= :partition (:status p))
        "cadence trigger partitions the partitioner's accumulated transition counts")
    (is (= 2 (count (:basin->micros p))))
    (is (= (get-in p [:metrics :n-micro]) 4))
    (is (= :accepted (get-in c1 [:last-result :status])))
    (is (= c1 (m/restore (m/snapshot c1))))))


(deftest metastable-portal-transfer-merges-counts-additively
  (let [opts {:consolidation-interval 4 :min-evidence-observations 4
              :min-edge-count 1.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 2 :min-timescale-separation 1.5
              :min-dwell-ratio 0.75 :max-boundary-flux 0.25
              :partition-hysteresis {:cadences 1 :min-overlap 0.5}
              :max-basins 8}
        c0 (m/make-partitioner opts)
        c1 (m/consolidate c0 (three-cluster-evidence))
        p1 (:partition c1)
        p1 (-> p1
               (m/update-portals :a1 :b1 2.0)
               (m/update-portals :a1 :c1 3.0)
               (m/update-portals :b1 :a1 4.0)
               (m/update-portals :c1 :a1 5.0))
        c2 (assoc c1 :partition p1)
        c3 (m/consolidate c2 (merged-cluster-evidence))
        c4 (m/consolidate c3 (merged-cluster-evidence))
        p2 (:partition c4)
        a (basin-of p2 :a1)
        merged (basin-of p2 :b1)
        same (basin-of p2 :c1)
        back (m/portal-probs p2 merged a)
        fwd (m/portal-probs p2 a merged)]
    (is (= :merge (:kind (:last-transfer c4))))
    (is (= merged same) "old B and C merge into one basin")
    (is (= 5.0 (get-in p2 [:portals [a merged] :a1])))
    (is (= 4.0 (get-in p2 [:portals [merged a] :b1])))
    (is (= 5.0 (get-in p2 [:portals [merged a] :c1]))
        "distinct exit micro keys are preserved")
    (is (= {:a1 1.0} fwd))
    (is (< (Math/abs (- (/ 4.0 9.0) (double (get back :b1)))) 1.0e-9))
    (is (< (Math/abs (- (/ 5.0 9.0) (double (get back :c1)))) 1.0e-9))
    (is (== 1.0 (reduce + 0.0 (vals back))))
    (is (= c4 (m/restore (m/snapshot c4))))
    (is (= c4 (edn/read-string (pr-str c4))))))

(deftest metastable-disconnected-weak-components-have-positive-gap
  (let [opts {:min-edge-count 1.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 2 :min-timescale-separation 1.5
              :min-dwell-ratio 0.75 :max-boundary-flux 0.25
              :likelihood-tau 1.0}
        ev {:states [:a1 :a2 :b1 :b2]
            :edges (group-edges [[:a1 :a2] [:b1 :b2]] 20.0 20.0 0.0)}
        p (m/discover-partition ev opts)
        members (members-by-basin p)
        m (:metrics p)]
    (is (= :partition (:status p)))
    (is (= 2 (:n-basins m)))
    (is (pos? (double (:log-evidence-gain m)))
        "block-model comparison supports separating disconnected rooms")
    (is (>= (double (:modularity m)) 0.5))
    (is (> (double (:bayes-factor m)) 1.0))
    (is (= #{:a1 :a2} (get members (basin-of p :a1))))
    (is (= #{:b1 :b2} (get members (basin-of p :b1))))
    (is (= p (edn/read-string (pr-str p))))
    (is (= p (m/restore (m/snapshot p))))))

(deftest metastable-registry-supports-many-cumulative-repartitions
  (let [opts {:consolidation-interval 4 :min-evidence-observations 4
              :min-edge-count 1.0 :min-clusters 2 :max-clusters 4
              :min-basin-size 2 :min-timescale-separation 1.5
              :min-dwell-ratio 0.75 :max-boundary-flux 0.25
              :partition-hysteresis {:cadences 1 :min-overlap 0.5}
              :max-basins 3}
        cycle (fn [c]
                (let [c1 (m/consolidate c (three-cluster-evidence))
                      c2 (m/consolidate c1 (merged-cluster-evidence))]
                  (if (= :accepted (get-in c2 [:last-result :status]))
                    c2
                    c2)))
        c0 (m/make-partitioner opts)
        c1 (m/consolidate c0 (three-cluster-evidence))
        c2 (m/consolidate c1 (merged-cluster-evidence))
        c3 (m/consolidate c2 (three-cluster-evidence))
        c4 (m/consolidate c3 (merged-cluster-evidence))
        c5 (m/consolidate c4 (three-cluster-evidence))
        c6 (m/consolidate c5 (merged-cluster-evidence))
        final (reduce (fn [c _] (cycle c)) c0 (range 4))
        reg (:registry final)]
    (doseq [c [c1 c2 c3 c4 c5 c6 final]]
      (is (= :partition (:status (:partition c)))
          (str "unexpected status " (:last-result c))))
    (is (> (long (:next-index reg)) 3)
        "cumulative basin IDs exceed max-basins over repartitions")
    (is (<= (count (:active reg)) 3)
        "active basin count remains bounded by max-basins")
    (is (= final (m/restore (m/snapshot final))))
    (testing "explicit hard bound rejects with clear registry-capacity reason"
      (let [hard (m/make-partitioner (assoc opts :max-basin-ids 2))
            res (m/consolidate hard (three-cluster-evidence))]
        (is (nil? (:partition res)))
        (is (= :rejected (get-in res [:last-result :status])))
        (is (= :registry-capacity (get-in res [:last-result :reason])))))))
