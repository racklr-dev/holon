(ns holon.controller-csr4-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.controller :as ctl]
            [holon.experts.blend :as blend]
            [holon.memory.gla :as gla]
            [holon.model.hybrid :as hybrid]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest shared-top1-validation-and-symmetric-default
  (let [cands [{:id 1 :weight 0.2 :uncertainty 0.0 :cost 0.0}
               {:id 2 :weight 0.9 :uncertainty 0.0 :cost 0.0}
               {:id 3 :weight 0.5 :uncertainty 0.0 :cost 0.0}]
        c (ctl/make-controller {:max-experts 1 :uncertainty-weight 0.0
                                :cost-weight 0.0})
        res (ctl/select-experts c cands nil)]
    (is (= :symmetric (or (:routing-mode c) :symmetric)))
    (is (= #{:selected :utilities} (set (keys res)))
        "default symmetric result shape is unchanged")
    (is (= [2] (:selected res)))
    (is (thrown? Exception (ctl/make-controller {:routing-mode :bad})))
    (is (thrown? Exception (ctl/make-controller {:routing-mode :shared-top2})))))

(deftest shared-top1-cold-start-tie-breaking-and-promotion
  (let [ctrl (ctl/make-controller {:routing-mode :shared-top1
                                   :max-experts 1
                                   :uncertainty-weight 0.0
                                   :cost-weight 0.0})]
    (testing "cold start keeps the shared expert plus one top-1 specialist"
      (let [r (ctl/select-experts
               ctrl [{:id 2 :weight 0.0} {:id 0 :weight 0.0}
                     {:id 1 :weight 0.0}] nil)]
        (is (= [0 1] (:selected r)))
        (is (= 0 (:shared r)))
        (is (= 1 (:specialist r)))
        (is (= 2 (:active-count r)))
        (is (= :shared-top1 (:routing-mode r)))
        (is (= (set (range 3)) (set (keys (:utilities r)))))))
    (testing "tie-breaking is deterministic and independent of input order"
      (let [a (ctl/select-experts
               ctrl [{:id 2 :weight 0.3} {:id 0 :weight 0.0}
                     {:id 1 :weight 0.3}] nil)
            b (ctl/select-experts
               ctrl [{:id 1 :weight 0.3} {:id 2 :weight 0.3}
                     {:id 0 :weight 0.0}] nil)]
        (is (= [0 1] (:selected a)))
        (is (= (:selected a) (:selected b)))
        (is (= 1 (:specialist a)))))
    (testing "best routed specialist is promoted"
      (let [r2 (ctl/select-experts
                ctrl [{:id 1 :weight 0.4} {:id 0 :weight 0.1}
                      {:id 2 :weight 0.8}] nil)
            r1 (ctl/select-experts
                ctrl [{:id 1 :weight 0.9} {:id 0 :weight 0.1}
                      {:id 2 :weight 0.2}] nil)]
        (is (= [0 2] (:selected r2)))
        (is (= 2 (:specialist r2)))
        (is (= [0 1] (:selected r1)))
        (is (= 1 (:specialist r1)))))
    (testing "shared slot is forced active even when its utility is lower"
      (let [c2 (ctl/make-controller {:routing-mode :shared-top1
                                     :shared-id 2
                                     :uncertainty-weight 0.0
                                     :cost-weight 0.0})
            r (ctl/select-experts
               c2 [{:id 2 :weight -10.0} {:id 0 :weight 0.2}
                   {:id 1 :weight 0.8}] nil)]
        (is (= 2 (:shared r)))
        (is (= [2 1] (:selected r)))
        (is (= 1 (:specialist r)))))
    (testing "explicit shared? marker designates the shared expert"
      (let [r (ctl/select-experts
               ctrl [{:id 4 :weight 0.0 :shared? true} {:id 1 :weight 0.0}
                     {:id 2 :weight 0.0}] nil)]
        (is (= 4 (:shared r)))
        (is (= [4 1] (:selected r)))))
    (testing "min-utility can suppress the specialist but not the shared expert"
      (let [c3 (ctl/make-controller {:routing-mode :shared-top1 :min-utility 10.0
                                     :uncertainty-weight 0.0 :cost-weight 0.0})
            r (ctl/select-experts c3 [{:id 0 :weight 0.0}
                                      {:id 1 :weight 5.0}] nil)]
        (is (= [0] (:selected r)))
        (is (= 0 (:shared r)))
        (is (nil? (:specialist r)))))
    (testing "unavailable shared slot is skipped and a specialist still runs"
      (let [r (ctl/select-experts
               ctrl [{:id 0 :weight 10.0 :shared? true :available? false}
                     {:id 1 :weight 0.1} {:id 2 :weight 0.5}] nil)]
        (is (nil? (:shared r)))
        (is (= 2 (:specialist r)))
        (is (= [2] (:selected r)))))))

(deftest shared-top1-hybrid-routing-metrics-and-pool-evidence
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]]
        ctrl (ctl/make-controller {:routing-mode :shared-top1
                                   :uncertainty-weight 0.0
                                   :cost-weight 0.0})
        gla-model (reduce (fn [m _]
                            (reduce (fn [m s]
                                      (:model (gla/train-step! m s {:lr 0.05})))
                                    m seqs))
                          (gla/init-model {:vocab 6 :d-in 8 :d-k 4 :d-v 4
                                           :seed 5 :conv-kernel 2})
                          (range 15))
        h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :gla gla-model
                                :controller ctrl})
        [h1 info] (hybrid/step-token h0 nil [] 0 false)
        selected (:selected info)]
    (testing "hybrid exposes deterministic active-expert metrics"
      (is (= :shared-top1 (:routing-mode info)))
      (is (= 0 (:shared-expert info)))
      (is (contains? (set selected) 0))
      (is (contains? #{1 2} (:specialist info)))
      (is (= 2 (:active-count info)))
      (is (= 2 (count selected))))
    (testing "pool evidence updates all experts, including unselected ones"
      (let [unselected (first (remove (set selected) (range 3)))
            before (vec ^doubles (:log-weights (:pool h1)))
            [h2 info2] (hybrid/step-token h1 0 [0] 1 true)
            after (vec ^doubles (:log-weights (:pool h2)))
            losses [(:tm-loss info2) (:delta-loss info2) (:gla-loss info2)]
            raw (mapv (fn [i] (+ (* 0.995 (double (nth before i)))
                                 (- (double (nth losses i)))))
                      (range 3))
            mx (reduce max raw)
            z (reduce + (map #(Math/exp (- (double %) mx)) raw))
            expected (mapv (fn [v] (+ (- (double v) mx) (Math/log z))) raw)]
        (is (some? unselected))
        (is (not= before after) "pool log-weights change after learning")
        (doseq [i (range 3)]
          (is (approx= (nth after i) (nth expected i))
              (str "expert " i " log-weight update mismatch")))))))

(deftest shared-top1-hybrid-sequence-prediction
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        ctrl (ctl/make-controller {:routing-mode :shared-top1
                                   :uncertainty-weight 0.0
                                   :cost-weight 0.0})
        h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :controller ctrl})
        h (hybrid/train h0 seqs 25)
        ev (hybrid/evaluate h seqs)]
    (is (= 2.0 (:mean-active ev))
        "TM shared + delta top-1 specialist both run every step")
    (is (= 1.0 (:mean-shared-active ev)))
    (is (= 1.0 (:mean-specialist-active ev)))
    (is (< (:hybrid-loss ev) (:delta-loss ev)))
    (is (> (:accuracy ev) 0.85))))

(deftest shared-top1-three-expert-hybrid-sequence-smoke
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]]
        ctrl (ctl/make-controller {:routing-mode :shared-top1
                                   :uncertainty-weight 0.0
                                   :cost-weight 0.0})
        gla-model (gla/init-model {:vocab 6 :d-in 8 :d-k 4 :d-v 4
                                   :seed 5 :conv-kernel 2})
        h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :gla gla-model
                                :controller ctrl})
        h (reduce (fn [hh _]
                    (reduce (fn [hh s] (first (hybrid/run-sequence hh s true)))
                            hh seqs))
                  h0 (range 3))
        ev (hybrid/evaluate h seqs)]
    (is (<= 1.0 (:mean-active ev) 2.0))
    (is (= 1.0 (:mean-shared-active ev)))
    (is (<= 0.0 (:mean-specialist-active ev) 1.0))
    (is (Double/isFinite (double (:hybrid-loss ev))))))
