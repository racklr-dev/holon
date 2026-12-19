(ns holon.region.decision-test
  (:require [clojure.test :refer [deftest is]]
            [holon.region.decision :as d]
            [holon.region.schema :as schema]))

(deftest inert-head-update-and-transfer
  (let [h (d/make-head {:option-values [1.0 0.0] :visits 0})
        h1 (d/inert-advance h 5)
        h2 (d/inert-advance h1 10)]
    (is (= [1.0 0.0] (:option-values h2)))
    (is (= 2 (:visits h2)))
    (is (= 10 (:last-event h2)))
    (is (pos? (:confidence h2))))
  (let [a (d/make-head {:option-values [1.0 0.0] :visits 10})
        b (d/make-head {:option-values [0.0 1.0] :visits 30})
        [m st] (d/combine-heads a b)]
    (is (= :combined st))
    (is (= [0.25 0.75] (:option-values m)))
    (is (= 40 (:visits m))))
  (let [bad (d/make-head {:schema (assoc schema/decision-schema :feature-width 41)})
        [m st] (d/combine-heads (d/make-head {}) bad)]
    (is (nil? m)) (is (= :incompatible st))))
