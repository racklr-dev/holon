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
      (is (>= (:fine-scopes stats) 6) "six symbols plus any surprise-growth scope")
      (is (<= (:fine-scopes stats) 7))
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

(deftest unified-wires-routing-forecasts-emergent-features-calibration-and-growth
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]]
        controller (ctl/make-controller {:max-experts 1 :uncertainty-weight 0.0 :cost-weight 0.0
                                         :max-sweeps 3 :sweep-threshold 0.1
                                         :surprise-threshold 0.0 :growth-streak 1 :growth-budget 1})
        u0 (unified/make-unified
            {:hybrid-opts {:vocab 6 :seed 61 :controller controller}
             :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
             :lattice-cfg {:channels 2 :decays [0.5 0.93] :forget 0.98 :level-discount 0.95
                           :prior-weight 0.02
                           :share {:mu 0.5 :self-same 0.1 :self-cross 0.01
                                   :parent-same 0.2 :parent-cross 0.002
                                   :neighbor-same 0.4 :neighbor-cross 0.001}
                           :scale-split [0.85 0.15] :max-branching 0.95}})
        {:keys [unified stats]} (unified/run u0 seqs 6)
        u (unified/reset-sequence unified)
        [u info] (unified/step! u 0 true)
        model (get-in (unified/step! u 1 true) [0 :runtime :model])]
    (testing "controller growth policy allocates fresh scopes on persistent surprise"
      (is (= 1 (:growths stats)))
      (is (= 1 (:controller-growths stats)))
      (is (= (:nodes stats) (+ (:coarse-scopes stats) (:fine-scopes stats))))
      (is (every? #(seq (:children %)) (filter #(= 1 (:level %)) (:nodes model)))))
    (testing "routing, forecasts, emergent features and sweeps run in the loop"
      (is (seq (:lattice-active info)))
      (is (<= 1 (:lattice-sweeps info) 3))
      (is (> (:mean-sweeps stats) 1.0))
      (is (map? (:forecast info)))
      (is (contains? (:forecast info) (first (:lattice-active info))))
      (is (map? (:emergent info)))
      (is (pos? (long (:forecast-n stats))))
      (is (number? (:forecast-coverage stats)))
      (is (<= 0.0 (:forecast-coverage stats) 1.0)))
    (testing "calibration, ledger and burst metrics are wired into observations"
      (is (= (* 6 2 12) (:ledger-n stats)))
      (is (number? (:ledger-brier stats)))
      (is (pos? (:calibrator-a stats)))
      (is (<= 1 (:mean-lattice-active stats) 2))
      (is (some #(pos? (aget ^doubles (:ybar %) 1)) (:nodes model))
          "channel 1 receives TM burst-rate observations when channels >= 2")
      (is (number? (:burst-rate (second (unified/step! u 2 true))))))))
