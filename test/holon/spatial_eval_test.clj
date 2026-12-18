(ns holon.spatial-eval-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.spatial :as spatial]
            [holon.spatial.eval :as ev]))

(deftest held-out-edges-excluded-from-temporal-and-all-hint-affinities
  (let [ids [:a :b :c :d :e]
        held #{[:a :b]}
        hints {:relations [{:a :a :b :b :weight 1.0 :kind :call}
                           {:a :b :b :c :weight 1.0 :kind :call}]
               :groups {:g [:a :b :c]}
               :hierarchy {:root [:a :b] :b [:c]}
               :coordinates {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0]}}
        steps [[:a :b] [:b :c] [:a :c]]
        data (ev/eval-training-data ids {:hints hints :temporal-steps steps}
                                    held)
        srcs (:sources data)]
    (testing "held-out pair absent from temporal affinity"
      (is (= 0.0 (double (spatial/affinity-value (:temporal srcs) 0 1)))))
    (testing "held-out pair absent from every hint affinity used for layout"
      (doseq [k [:relations :groups :hierarchy]]
        (is (= 0.0 (double (spatial/affinity-value (get srcs k) 0 1)))
            (str "held-out pair leaked into " k)))
      (is (= 0.0 (double (spatial/affinity-value (:combined-sources data) 0 1)))
          "held-out pair absent from combined affinity"))
    (testing "non-held-out edges retained"
      (is (pos? (double (spatial/affinity-value (:relations srcs) 1 2))))
      (is (pos? (double (spatial/affinity-value (:temporal srcs) 1 2)))))
    (testing "random and scrambled controls use the same exclusion"
      (let [rand (ev/eval-layout ids {:hints hints :temporal-steps steps} held
                                 :random {})
            scr (ev/eval-layout ids {:hints hints :temporal-steps steps} held
                                :scrambled {})
            check (ev/control-exclusion-check ids hints steps held)]
        (is (true? (:random-same-exclusion? check)))
        (is (true? (:scrambled-same-exclusion? check)))
        (is (some? (spatial/layout-address rand :a)))
        (is (some? (spatial/layout-address scr :a)))))))
