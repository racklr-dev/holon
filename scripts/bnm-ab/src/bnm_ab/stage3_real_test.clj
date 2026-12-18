(ns bnm-ab.stage3-real-test
  (:require [bnm-ab.stage3-real :as s3]
            [clojure.test :as t :refer [deftest is testing]]
            [holon.lattice.model :as lat]))

(defn- period-totals [n err cp cv c84]
  {:n n :err-model err :err-median err :err-persist err :err-clim err
   :crps-model cp :crps-hist cp :coverage80 cv
   :pit [c84 (- 1.0 c84) 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]})

(deftest pooled-totals-weight-by-rows-not-periods
  (let [results [{:period 1 :totals {[:k :c] (period-totals 1 0.0 0.0 0.0 1.0)}}
                 {:period 2 :totals {[:k :c] (period-totals 9 1.0 1.0 1.0 0.0)}}]
        pt (s3/pooled-totals results)
        t (get pt [:k :c])
        m (s3/split-metrics results nil)]
    (is (= 10 (:n t)))
    (is (< (Math/abs (- 0.9 (:err-model t))) 1e-12))
    (is (< (Math/abs (- 0.9 (:crps-model t))) 1e-12))
    (is (< (Math/abs (- 0.9 (:coverage80 t))) 1e-12))
    (is (< (Math/abs (- 0.1 (nth (:pit t) 0))) 1e-12))
    (is (< (Math/abs (- 0.9 (nth (:pit t) 1))) 1e-12))
    (is (< (Math/abs (- 0.9 (:err-model m))) 1e-12))
    (is (< (Math/abs (- 0.1 (nth (:pit m) 0))) 1e-12))
    (is (= 10 (:rows m)))))

(def ^:private test-eval-options
  {:channels [:c0] :escalation-channels [:c0] :scored-kinds #{:k}
   :kind-order [:k] :outcome-exclude-levels #{}
   :level-names {0 :k} :levels #{:k}})

(defn- pending-forecast [period horizon]
  {:period period :horizon horizon :sims 2 :ids ["a"] :kinds {"a" :k}
   :channels [:c0]
   :samples {"a" [(double-array [1.0 2.0])]}
   :calibration {} :spread {} :spread-mode :coverage
   :eval-options test-eval-options})

(defn- close-ctx [pending observed-bins]
  (let [model (lat/create {:nodes [{:id "a" :level 0 :kind :k}]} {:channels 1})]
    {:pending pending
     :actual {"a" (double-array [2.0])}
     :hist {"a" [(double-array [1.0])]}
     :clim {}
     :state {:model model :calibration {} :spread {} :spread-mode :coverage
             :eval-options test-eval-options :track {}}
     :dev-w (java.io.StringWriter.) :conf-w (java.io.StringWriter.)
     :results [] :kept-dev [] :kept-conf [] :diag-dev {} :diag-conf {}
     :hold-scored? false :observed-bins observed-bins :always-history? false}))

(deftest stream-ending-on-a-period-boundary-scores-the-final-period
  (let [pend (pending-forecast "20240125" 2)
        closed (s3/close-period (close-ctx pend 2))]
    (is (true? (:complete? closed)))
    (is (some? (:r closed)))
    (is (= 1 (count (:results closed))))
    (is (= "20240125" (:period (:r closed))))
    (is (nil? (:incomplete-entry closed)))))

(deftest stream-ending-mid-period-flags-incomplete-without-scoring
  (let [pend (pending-forecast "20261022" 2)
        closed (s3/close-period (close-ctx pend 1))]
    (is (false? (:complete? closed)))
    (is (nil? (:r closed)))
    (is (empty? (:results closed)))
    (is (= {:period "20261022" :observed-bins 1 :horizon 2}
           (:incomplete-entry closed)))))

(defn -main [& _]
  (let [{:keys [fail error]} (t/run-tests 'bnm-ab.stage3-real-test)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
