(ns holon.region.calibration-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.calibration :as cal]
            [holon.bench.s1c-c0-calibration :as bench-cal]))

(deftest metrics-and-cold-start
  (is (< (Math/abs (- (cal/ece10 [0.0 1.0] [0 1]) 0.0)) 1e-12))
  (is (= [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]
         (vec (cal/pit-bin-masses []))))
  (is (= 0.5 (cal/beta-predict [0 0] 50)))
  (is (= 1.0 (cal/precision-norm [1.0 0.0] 2)))
  (is (= 0.0 (cal/precision-norm [0.5 0.5] 2)))
  (let [cal0 (cal/make-predicted-calibrator)]
    (is (:abstain? (cal/predicted-predict cal0 {:context 0 :p-raw 0.2})))
    (let [c1 (reduce (fn [c y] (cal/predicted-update c {:context 0 :p-raw 0.2} y))
                     cal0 (repeat 50 1))]
      (is (:calibrated? (cal/predicted-predict c1 {:context 0 :p-raw 0.2})))
      (is (> (:p (cal/predicted-predict c1 {:context 0 :p-raw 0.2})) 0.5))))
  (testing "anomaly adaptive minimum and canonical fields"
    (let [a (cal/make-anomaly-calibrator)]
      (is (:abstain? (cal/anomaly-predict a 0.0)))
      (let [a2 (reduce (fn [st _] (cal/anomaly-observe st 0.0)) a (range 100))
            p (cal/anomaly-predict a2 0.0)]
        (is (:calibrated? p))
        (is (< (Math/abs (- (double (:anomaly-score p)) (- (double (:anomaly-log-likelihood p))))) 1e-12))
        (is (= (/ 101.0 102.0) (:p-tail p))))))
  (testing "readout abstain then active/backoff"
    (let [r (cal/make-readout-calibrator {:K 3})]
      (is (:abstain? (cal/readout-predict r {:context 0 :raw [0.6 0.2 0.2]}))))))

(deftest frozen-calibration-generators
  (let [all (bench-cal/all-calibration)
        pred (:predicted all) burst (:burst all) anom (:anomaly all)
        read (:readout all) intv (:interval all) cus (:cusum all)]
    (doseq [row (:rows pred)]
      (is (<= (double (:ece row)) 0.05))
      (is (> (double (:dlog-raw row)) 0.0))
      (is (> (double (:dlog-context row)) 0.0))
      (is (= 600 (:availability-misses row))))
    (is (< (Math/abs (- 0.015905380862790038 (:ece (first (:rows pred))))) 1e-9))
    (is (pos? (:lower (:log-marginal (:bootstrap pred)))))
    (doseq [row (:rows burst)]
      (is (<= (double (:ece row)) 0.05))
      (is (= 0 (:abstentions row))))
    (is (pos? (:lower (:log-bootstrap burst))))
    (doseq [row (:rows anom)]
      (is (= 100 (:abstentions row)))
      (is (= 99900 (:n-null row)))
      (doseq [[a f] (:fpr row)]
        (is (<= (Math/abs (- (double f) (double a))) 0.02)))
      (is (>= (double (:detection row)) 0.80)))
    (doseq [row (:rows read)]
      (is (<= (double (:ece-flat row)) 0.05))
      (is (<= (double (:ece-top row)) 0.05))
      (is (= 100 (:abstentions row)))
      (doseq [[c v] (:coverage row)]
        (is (<= (Math/abs (- (double v) (double c))) 0.05))))
    (is (pos? (:lower (:uniform-bootstrap read))))
    (doseq [row (:rows intv)]
      (doseq [[c v] (:coverage row)]
        (is (<= (Math/abs (- (double v) (double c))) 0.05)))
      (doseq [m (:pit-bins row)]
        (is (<= 0.05 (double m) 0.15)))
      (is (< (Math/abs (- 0.543794419327 (:precision-norm row))) 1e-9)))
    (doseq [row (:rows cus)]
      (is (= 2504 (:first-alarm row)))
      (is (= 4 (:delay row)))
      (is (= 0 (:false-alarms row))))))
