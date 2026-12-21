(ns holon.architecture-eow17-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.agenda :as agenda]
            [holon.agent.metastable-consolidation :as mc]
            [holon.agent.policy :as policy]
            [holon.lattice.model :as lat]
            [holon.rng :as rng]))

(defn- approx= [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- e17-partition [basin->micros adjacency]
  (let [b2m (into {} (for [[b ms] basin->micros]
                       [b (vec (sort-by pr-str ms))]))
        m2b (into {} (for [[b ms] b2m m ms] [m b]))
        basins (into {} (for [[b ms] b2m]
                          [b {:id b :members ms :size (count ms)
                              :confidence 1.0}]))
        ids (sort-by pr-str (keys b2m))]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m :basins basins
     :adjacency (into {} (for [b ids] [b (set (get adjacency b #{}))]))
     :portals {}
     :metrics {:n-micro (count m2b) :n-basins (count b2m)
               :micro-diameter (max 0 (dec (count m2b)))
               :basin-diameter (max 0 (dec (count b2m)))
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition
     :canonical-order (vec (sort-by pr-str (keys m2b)))}))

(deftest transfer-descriptors-use-containment-overlap-for-splits
  (let [opts {:partition-hysteresis {:min-overlap 0.5}}
        O [:basin :o]
        A [:basin :a] B [:basin :b] C [:basin :c]
        old3 (e17-partition {O [:a :b :c]} {O #{}})
        new3 (e17-partition {A [:a] B [:b] C [:c]}
                            {A #{B} B #{A C} C #{B}})
        tr3 (mc/transfer-descriptors old3 new3 opts)
        old5 (e17-partition {O [:a :b :c :d :e]} {O #{}})
        AB [:basin :ab] CDE [:basin :cde]
        new2 (e17-partition {AB [:a :b] CDE [:c :d :e]}
                            {AB #{CDE} CDE #{AB}})
        tr2 (mc/transfer-descriptors old5 new2 opts)]
    (is (= [:split] (mapv :kind tr3))
        "clean 3-way split is one split, not birth events")
    (is (= #{A B C} (set (get-in (first tr3) [:counts-transfer O])))
        "all three children route from the old basin")
    (is (= [:split] (mapv :kind tr2))
        "asymmetric 2-way split is one split, not a birth")
    (is (= #{AB CDE} (set (get-in (first tr2) [:counts-transfer O])))
        "both asymmetric children remain routed" )))

(deftest policy-current-increment-uses-unclipped-importance-ratio
  (let [logits [4.0 0.0 0.0]
        mk (fn [] (let [pol (policy/make-policy
                             [{:id :a :actions 3}] 1
                             {:eta 0.5 :lambda 0.8 :gamma 0.95
                              :tau 1.0 :epsilon 0.5
                              :step-normalize? false})
                         w ^doubles (get-in pol [:groups 0 :weights])]
                    (dotimes [a 3] (aset w a (double (nth logits a))))
                    pol))
        phi (long-array [0])
        seed (loop [s 1]
               (let [[_ info] (policy/act! (mk) phi (rng/make-rng s))]
                 (if (= [0] (:actions info)) s (recur (inc s)))))
        pol (mk)
        w0 (vec ^doubles (get-in pol [:groups 0 :weights]))
        [p1 info] (policy/act! pol phi (rng/make-rng seed))
        probs (vec (first (:probs info)))
        pi0 (double (nth probs 0))
        b0 (+ (* 0.5 pi0) (/ 0.5 3.0))
        rho (/ pi0 b0)
        p2 (policy/update! p1 1.0)
        w2 ^doubles (get-in p2 [:groups 0 :weights])]
    (is (> rho 1.0))
    (is (= [0] (:actions info)))
    (doseq [a (range 3)]
      (let [grad (- (if (= a 0) 1.0 0.0) (double (nth probs a)))
            expected (* 0.5 rho grad)]
        (is (approx= expected (- (aget w2 a) (double (nth w0 a))) 1.0e-9)
            (str "action " a " increment uses unclipped pi/b"))))))

(deftest agenda-prunes-expired-cooldowns
  (let [a0 (agenda/make-agenda {:hysteresis 0.0 :cooldown 2 :floor 0.01
                                :decay-rate 0.0 :ttl 100})
        a1 (agenda/update-agenda a0 {:a {:drive 0.8} :b {:drive 0.4}})
        a2 (agenda/resolve-concern a1 :a {:ok true})
        a3 (agenda/update-agenda a2 {:a {:drive 0.9} :b {:drive 0.4}})
        a4 (agenda/update-agenda a3 {:a {:drive 0.9} :b {:drive 0.4}})
        a5 (agenda/update-agenda a4 {:a {:drive 0.9} :b {:drive 0.4}})]
    (is (= 3 (get-in a2 [:cooldowns :a])))
    (is (contains? (:cooldowns a4) :a)
        "cooldown remains present through its final cooling tick")
    (is (not (contains? (:cooldowns a5) :a))
        "expired cooldown is pruned on the next agenda tick")))

(defn- e17-obs [v] (double-array [(double v)]))

(deftest perceptual-lam-ch-sums-only-active-children
  (let [struct {:nodes [{:id "p" :level 1 :children ["c1" "c2"]}
                        {:id "c1" :level 0}
                        {:id "c2" :level 0}]}
        cfg {:channels 1
             :decays [0.5 0.93]
             :forget 0.98
             :level-discount 0.95
             :prior-weight 1.0
             :share {:mu 0.5
                     :self-same 0.1 :self-cross 0.01
                     :parent-same 0.2 :parent-cross 0.002
                     :neighbor-same 0.4 :neighbor-cross 0.001}
             :scale-split [0.85 0.15]
             :max-branching 0.95
             :max-growth 3.0
             :alpha-l1 0.0
             :prior-normalize :total
             :disp-update :adaptive-rate
             :disp-rate 0.2
             :forecast-mode :per-channel
             :cusum-enabled false}
        seed-model (reduce
                    (fn [m t]
                      (lat/observe! m t {"p" (e17-obs 5.0)
                                         "c1" (e17-obs 5.0)
                                         "c2" (e17-obs 5.0)}
                                    {:active ["p" "c1" "c2"]}))
                    (lat/create struct cfg) (range 3))
        rates (lat/predict-rates seed-model nil)
        c1-rate (aget ^doubles (get rates "c1") 0)
        c2-rate (aget ^doubles (get rates "c2") 0)
        p-node (lat/node seed-model "p")
        kappa0 (aget ^doubles (:kappa p-node) 0)
        mp (lat/observe! seed-model 3
                         {"p" (e17-obs 2.0) "c1" (e17-obs 2.0)}
                         {:active ["p" "c1"]
                          :observation-mode :perceptual})
        lam-ch (aget ^doubles (:lam-ch (lat/node mp "p")) 0)
        all-children (* kappa0 (+ c1-rate c2-rate))
        active-only (* kappa0 c1-rate)]
    (is (> c2-rate 0.0))
    (is (approx= active-only lam-ch 1.0e-8)
        "perceptual lam-ch matches only the active child observation sum")
    (is (not (approx= all-children lam-ch 1.0e-3)))))
