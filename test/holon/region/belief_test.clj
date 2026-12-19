(ns holon.region.belief-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.belief :as b]
            [holon.region.calibration :as cal]
            [holon.lattice.ledger :as ledger]))

(defn- sch [id type K] {:channel-id id :type type :K K :prior (if (= type :count) {:alpha 1.0 :beta 1.0} (vec (repeat K 1.0)))
                       :support-bins (mapv (fn [i] {:lo i :hi (inc i)}) (range K))})

(deftest channel-types-and-combine
  (let [g (b/update-node (b/make-channel-node (assoc (sch :c :count 1) :support-bins [{:lo 0 :hi :inf}])) 3)
        gm (b/update-node g 2)]
    (is (not (nil? (b/predictive g))))
    (is (> (:variance (b/predictive g)) (:variance (b/predictive gm))))
    (is (= 5.0 (:sum-counts gm))) (is (= 2.0 (:exposure gm))))
  (let [x (b/make-channel-node (sch :p :binary 2))
        x1 (b/update-node x 1)
        x2 (b/update-node (b/make-channel-node (sch :p :binary 2)) 0)
        [comb st] (b/combine-nodes x1 x2)]
    (is (= :combined st)) (is (= 1 (:successes comb))) (is (= 1 (:failures comb))))
  (let [a (b/make-channel-node (sch :k :categorical 4))
        c (b/make-channel-node (sch :k :categorical 5))
        [comb st] (b/combine-nodes a c)]
    (is (nil? comb)) (is (= :incompatible st)))
  (testing "forecast ledger hook"
    (let [node (b/make-channel-node (sch :p :binary 2))
          [n l id] (b/issue-forecast node 0.5 nil)
          [n2 l2] (b/resolve-forecast n l id 1)]
      (is (= id (:forecast-ledger-id n)))
      (is (nil? (:forecast-ledger-id n2)))
      (is (= 1 (count (ledger/resolved l2))))))
  (testing "lazy attach same map"
    (is (contains? (b/lazy-attach {} (sch :new :binary 2)) :new))))
