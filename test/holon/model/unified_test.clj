(ns holon.model.unified-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.controller :as ctl]
            [holon.lattice.model :as lat]
            [holon.memory.gla :as gla]
            [holon.model.unified :as unified]))

(defn- lattice-cfg []
  {:channels 1 :decays [0.5 0.93] :forget 0.995 :level-discount 0.95 :prior-weight 6.0
   :share {:mu 0.8 :self-same 0.6 :self-cross 0.01 :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.08 :neighbor-cross 0.001}
   :scale-split [0.6 0.4] :max-branching 0.95})

(deftest unified-stream-wires-prediction-scopes-and-routing
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        gla-model (reduce (fn [m _]
                            (reduce (fn [m s]
                                      (:model (gla/train-step! m s {:lr 0.05})))
                                    m seqs))
                          (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
                          (range 300))
        u0 (unified/make-unified
            {:hybrid-opts {:vocab 6 :seed 61 :gla gla-model
                           :controller (ctl/make-controller
                                        {:max-experts 1 :uncertainty-weight 0.0 :cost-weight 0.0})}
             :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
             :lattice-cfg (lattice-cfg)})
        {:keys [unified stats]} (unified/run u0 seqs 12)
        model (get-in unified [:runtime :model])
        sc (get-in unified [:runtime :scope])
        rates (lat/predict-rates model)]
    (testing "token prediction learns while the controller runs one expert per token"
      (is (= 1.0 (:mean-active stats)) (str "mean active " (:mean-active stats)))
      (is (> (:accuracy stats) 0.85) (str "accuracy " (:accuracy stats))))
    (testing "scopes are discovered and lattice nodes created for them at runtime"
      (is (= 6 (:fine-scopes stats)))
      (is (>= (:coarse-scopes stats) 1))
      (is (= (+ (:coarse-scopes stats) (:fine-scopes stats)) (:nodes stats)))
      (is (= (set (map :id (:nodes model))) (set (keys rates)))))
    (testing "surprise observations reach the fine scope nodes and feed parents"
      (let [fine (filter #(= 0 (:level %)) (:nodes model))
            coarse (filter #(= 1 (:level %)) (:nodes model))]
        (is (every? #(pos? (aget ^doubles (:ybar % 0) 0)) fine))
        (is (every? #(pos? (aget ^doubles (:ybar % 0) 0)) coarse))
        (is (every? #(seq (:children %)) coarse)))
      (is (seq (lat/emergent-features model))))))
