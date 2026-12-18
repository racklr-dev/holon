(ns doom.spatial-e4-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.spatial-e4 :as e4]
            [doom.spatial-tracker :as st]))

(defn- approx? [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest label-bearing-and-calibration-validation
  (testing "label bearing conversion uses fixed 45 degree half-FOV"
    (is (approx? -39.375 (e4/label-bearing-deg {:x 0 :w 20} 160)))
    (is (approx? 0.0 (e4/label-bearing-deg {:x 70 :w 20} 160)))
    (is (approx? 39.375 (e4/label-bearing-deg {:x 140 :w 20} 160))))
  (testing "calibration fit uses first 6 decisions, held-out validation uses last 6"
    (let [obs (vec (concat (for [i (range 6)]
                             {:turn (if (even? i) :left :right)
                              :delta-bearing-deg (if (even? i) -5.0 5.0)
                              :tics 4})
                           (for [i (range 6)]
                             {:turn (if (even? i) :left :right)
                              :delta-bearing-deg (if (even? i) -5.0 5.0)
                              :tics 4})))
          r (e4/turn-rate-validation obs)]
      (is (true? (:ok r)))
      (is (= 6 (:n-fit r)))
      (is (= 6 (:n-validation r)))
      (is (approx? 1.25 (:turn-rate r)))
      (is (approx? 0.0 (:validation-mae-deg r)))
      (is (approx? 0.0 (:validation-median-deg r)))))
  (testing "insufficient fit observations fail without substituting prior"
    (let [obs (vec (concat (repeat 3 nil)
                           (for [i (range 3)]
                             {:turn :left :delta-bearing-deg -5.0 :tics 4})
                           (for [i (range 6)]
                             {:turn :right :delta-bearing-deg 5.0 :tics 4})))
          r (e4/turn-rate-validation obs)]
      (is (false? (:ok r)))
      (is (nil? (:turn-rate r)))
      (is (= 3 (:n-fit r))))))

(deftest path-integration-error-and-identity-persistence
  (testing "predicted post-turn bearing error in degrees"
    (let [obs [{:turn :left :tics 4 :pre-bearing-deg 10.0
                :post-bearing-deg 15.0 :distance-match? true}
               {:turn :right :tics 4 :pre-bearing-deg 10.0
                :post-bearing-deg 5.0 :distance-match? true}
               {:turn :left :tics 4 :pre-bearing-deg 10.0
                :post-bearing-deg 14.0 :distance-match? false}]
          r (e4/path-integration-error-stats 1.25 obs)]
      (is (= 3 (:n r)))
      (is (approx? (/ 1.0 3.0) (:mean-error-deg r)))
      (is (approx? 0.0 (:median-error-deg r)))
      (is (approx? (/ 2.0 3.0) (:distance-match-rate r)))))
  (testing "synthetic occlusion/reappearance stress fixture persists identities"
    (let [r (e4/identity-persistence-stress 1.25)]
      (is (= 8 (:n r)))
      (is (= 8 (:persisted r)))
      (is (approx? 1.0 (:rate r))))
  (testing "off-path tracker check is bit-identical"
    (is (true? (e4/off-path-bit-identity-check))))))
