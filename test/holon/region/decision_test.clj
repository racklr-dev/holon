(ns holon.region.decision-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.decision :as d]
            [holon.region.schema :as schema]
            [holon.region.state :as st]
            [holon.region.checkpoint :as cp]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-12))

(deftest inert-head-exact-formula-and-boundary
  (let [h (d/make-head {:option-values [1.0 0.0] :visits 0})
        h1 (d/inert-advance h 5)
        h2 (d/inert-advance h1 10)]
    (is (= schema/decision-schema (:schema h)))
    (is (= (schema/digest schema/decision-schema) (:schema-hash h)))
    (is (= [1.0 0.0] (:option-values h2)))
    (is (= h1 (d/inert-advance h 5)))
    (is (= 1 (:visits h1)))
    (is (= 2 (:visits h2)))
    (is (= 5 (:last-event h1)))
    (is (= 10 (:last-event h2)))
    (is (approx= 0.25 (:confidence h1)))
    (is (approx= (/ 1.0 3.0) (:confidence h2)))
    (is (approx= (* (/ 1.0 2.0) (/ 2.0 3.0)) (:confidence h2)))
    (is (false? (:archived? h2)))
    (testing "make-head confidence formula uses visits"
      (let [h0 (d/make-head {:option-values [1.0 0.0] :visits 10})]
        (is (approx= (* 0.5 (/ 10.0 11.0)) (:confidence h0)))
        (is (= 10 (:visits h0)))
        (is (= 0 (:last-event h0)))))
    (testing "margin uses absolute difference"
      (let [hneg (d/make-head {:option-values [-1.0 0.0] :visits 0})
            h1n (d/inert-advance hneg 3)]
        (is (approx= 0.25 (:confidence h1n)))))
    (testing "equal values give zero confidence, no learning fields"
      (let [heq (d/make-head {:option-values [0.5 0.5] :visits 4})
            hn (d/inert-advance heq 9)]
        (is (approx= 0.0 (:confidence heq)))
        (is (approx= 0.0 (:confidence hn)))
        (is (= [0.5 0.5] (:option-values hn)))
        (is (every? #(not (contains? hn %))
                    [:proposals :efe :evc :policy :proposal-values :efe-terms]))))))

(deftest combine-heads-transfer-formulas-and-schema-guards
  (let [a (d/make-head {:option-values [1.0 0.0] :visits 10})
        b (d/make-head {:option-values [0.0 1.0] :visits 30})
        [m st] (d/combine-heads a b)]
    (is (= :combined st))
    (is (approx= 0.25 (first (:option-values m))))
    (is (approx= 0.75 (second (:option-values m))))
    (is (= 40 (:visits m)))
    (is (approx= (/ (+ (* 10.0 (:confidence a))
                       (* 30.0 (:confidence b)))
                    40.0)
                 (:confidence m)))
    (is (approx= (/ 5.0 11.0) (:confidence a)))
    (is (approx= (/ 15.0 31.0) (:confidence b)))
    (is (= (:schema a) (:schema m))))
  (testing "zero effective visits keeps survivor"
    (let [a (d/make-head {:option-values [0.2 0.8] :visits 0})
          b (d/make-head {:option-values [0.7 0.3] :visits 0})
          [m st] (d/combine-heads a b)]
      (is (= :combined st))
      (is (= [0.2 0.8] (:option-values m)))
      (is (= 0 (:visits m)))))
  (testing "schema mismatch and digest+collision guard"
    (let [base (d/make-head {:option-values [1.0 0.0] :visits 5})
          bad (d/make-head {:option-values [0.0 1.0] :visits 7
                            :schema (assoc schema/decision-schema :feature-width 41)})
          [m st] (d/combine-heads base bad)]
      (is (nil? m))
      (is (= :incompatible st))
      (is (false? (d/compatible? base bad)))
      (testing "equal digest but different canonical schema is incompatible"
        (with-redefs [schema/digest (constantly "deadbeef")]
          (is (= "deadbeef" (schema/digest (:schema bad))))
          (is (false? (d/compatible? base bad)))
          (is (= [nil :incompatible] (d/combine-heads base bad))))))))

(deftest archive-and-checkpoint-value
  (let [h (d/inert-advance (d/make-head {:option-values [1.0 0.0] :visits 10}) 12)
        a (d/archive-head h)]
    (is (true? (:archived? a)))
    (is (= (:option-values h) (:option-values a)))
    (is (= (:visits h) (:visits a)))
    (is (= (:confidence h) (:confidence a)))
    (is (= (:last-event h) (:last-event a)))
    (is (= (:schema h) (:schema a)))
    (is (false? (:archived? h)))
    (is (= a (d/checkpoint-value a)))
    (is (= h (d/checkpoint-value h)))
    (is (= (dissoc h :archived?) (dissoc a :archived?)))
    (testing "state checkpoint preserves inert and archived decision state"
      (let [s0 (st/make-state {:seed 33
                               :initial-columns [{:id :col:0 :atom :a}]
                               :initial-regions
                               [{:id :region:0 :members [:col:0]
                                 :decision-head a}]})
            s1 (st/commit s0 {})
            r (cp/roundtrip s1)]
        (is (= a (get-in s1 [:regions :region:0 :decision-head])))
        (is (= (get-in s1 [:regions :region:0 :decision-head])
               (get-in r [:regions :region:0 :decision-head])))
        (is (= (cp/encode (cp/checkpoint s1))
               (cp/encode (cp/checkpoint r))))))))

(deftest state-candidate-inert-updates-and-archived-skip
  (let [m0 (d/make-head {:option-values [1.0 0.0] :visits 2})
        m1 (d/archive-head (d/make-head {:option-values [0.0 1.0] :visits 7}))
        s0 (assoc (st/make-state {:seed 34}) :candidates {:m0 m0 :m1 m1})
        s1 (st/commit s0 {})
        s2 (st/commit s1 {})
        c0 (get-in s2 [:candidates :m0])
        c1 (get-in s2 [:candidates :m1])]
    (is (= 4 (:visits c0)))
    (is (= 2 (:last-event c0)))
    (is (= [1.0 0.0] (:option-values c0)))
    (is (approx= (* 0.5 (/ 4.0 5.0)) (:confidence c0)))
    (is (= m1 c1) "archived candidates are not advanced")
    (is (true? (:archived? c1)))
    (is (= (cp/encode (cp/checkpoint s2))
           (cp/encode (cp/checkpoint (cp/roundtrip s2)))))
    (testing "state commit never introduces C1 learning/proposal fields"
      (is (not-any? #(contains? c0 %)
                    [:proposals :efe :evc :policy :option-updates :proposal-values])))))

(deftest online-option-value-update-from-evidence
  (let [h (d/make-head {:option-values [1.0 0.0] :visits 0})
        h1 (d/observe-values h [0.6 0.4] 5 0.5)
        h2 (d/observe-values h1 [0.6 0.4] 6 0.5)
        arch (d/archive-head h)
        arch2 (d/observe-values arch [0.6 0.4] 9 0.5)]
    (is (approx= 0.8 (first (:option-values h1))))
    (is (approx= 0.2 (second (:option-values h1))))
    (is (= 1 (:visits h1)))
    (is (= 5 (:last-event h1)))
    (is (false? (:archived? h1)))
    (is (= schema/decision-schema (:schema h1)))
    (is (approx= (* (/ 0.6 1.6) (/ 1.0 2.0)) (:confidence h1)))
    (is (approx= 0.7 (first (:option-values h2))))
    (is (= 2 (:visits h2)))
    (is (= 6 (:last-event h2)))
    (is (> (:confidence h2) (:confidence h1)))
    (is (= arch arch2) "archived heads are not updated")
    (is (= [1.0 0.0] (:option-values h)) "input head is immutable")
    (is (thrown? Exception (d/observe-values h [0.5] 1 0.5)))
    (is (thrown? Exception (d/observe-values h [0.5 0.5] 1 1.5)))))
