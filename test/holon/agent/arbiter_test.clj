(ns holon.agent.arbiter-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arb]
            [holon.rng :as rng]))

(defn- approx?
  ([a b] (approx? a b 1e-12))
  ([a b tol] (< (Math/abs (- (double a) (double b))) (double tol))))

(defn- vec-approx? [xs ys]
  (and (= (count xs) (count ys))
       (every? true? (map #(approx? %1 %2) xs ys))))

(deftest arbiter-defaults-validation-and-construction
  (testing "defaults and initial prior state"
    (let [a (arb/add-candidate (arb/make-arbiter {:feature-width 4 :seed 11}) 0)
          st (arb/candidate-state a 0)]
      (is (= 4 (:feature-width a)))
      (is (= 0.01 (:prior-var a)))
      (is (= 0.02 (:sigma2 a)))
      (is (= 0.999 (:forget a)))
      (is (= :thompson (:explore a)))
      (is (= 1.0 (:tau a)))
      (is (= [0.0 0.0 0.0 0.0] (:mu st)))
      (is (vec-approx? (:var st) [0.01 0.01 0.01 0.01]))
      (is (true? (:active? st)))))
  (testing "invalid options rejected"
    (is (thrown? Exception (arb/make-arbiter {:feature-width 0})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :prior-var -0.1})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :sigma2 0.0})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :forget 0.0})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :forget 1.1})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :explore :other})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :tau -1.0})))))

(deftest select-math-greedy-tie-and-thompson-determinism
  (testing "greedy scores, variance/precision outputs, lowest-id tie"
    (let [a (-> (arb/make-arbiter {:feature-width 4 :prior-var 0.04
                                   :sigma2 0.02 :explore :greedy})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          [a1 info] (arb/select a {0 [0 1] 1 [1 2]})]
      (is (= 0 (:chosen info)))
      (is (= {0 0.0 1 0.0} (:means info)))
      (is (every? true? (map #(approx? %1 %2) [(get (:vars info) 0) (get (:vars info) 1)] [0.08 0.08])))
      (is (approx? (get-in info [:sds 0]) (Math/sqrt 0.08)))
      (is (approx? (get-in info [:precisions 0]) (/ 1.0 (+ 0.08 1e-12))))
      (is (= {0 0.0 1 0.0} (:scores info)))
      (is (= a a1) "greedy select does not update state or RNG")
      (let [[_ info-k] (arb/select (-> a
                                      (arb/observe 1 [0] 1.0)
                                      (arb/observe 0 [0] 1.0))
                                  {0 [0] 1 [0]})]
        (is (= 0 (:chosen info-k)) "equal observed means tie lowest id"))))
  (testing "Thompson scores use Box-Muller RNG and deterministic seed"
    (let [opts {:feature-width 3 :prior-var 0.04 :sigma2 0.02
                :explore :thompson :tau 1.0 :seed 123}
          a (-> (arb/make-arbiter opts)
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          [a1 i1] (arb/select a {0 [0] 1 [1]})
          [a2 i2] (arb/select a1 {0 [0] 1 [1]})
          [a3 i3] (arb/select
                   (-> (arb/make-arbiter opts)
                       (arb/add-candidate 0)
                       (arb/add-candidate 1))
                   {0 [0] 1 [1]})]
      (is (= (:chosen i1) (:chosen i3)))
      (is (= (:scores i1) (:scores i3)))
      (is (= i1 i3) "same seed same scores/chosen")
      (is (not= (:scores i1) (:scores i2)) "RNG advances across selects")
      (is (not= (rng/state (:rng a1)) (rng/state (:rng a))))
      (doseq [[id m] (:means i1)
              :let [pv (get-in i1 [:vars id])
                    sc (get-in i1 [:scores id])
                    sd (Math/sqrt (max pv 1e-12))]]
        (is (<= (Math/abs (- sc m)) (+ (* 1.0 sd 8.0) 1e-9))))))
  (testing "zero prior variance is deterministic for zero tau and single candidate"
    (let [a (-> (arb/make-arbiter {:feature-width 2 :prior-var 0.0
                                   :tau 0.0 :seed 1 :explore :thompson})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          [_ info] (arb/select a {0 [0] 1 [1]})
          b (-> (arb/make-arbiter {:feature-width 2 :prior-var 0.0
                                   :explore :thompson :seed 99})
                (arb/add-candidate 7))]
      (is (= 0 (:chosen info)))
      (is (= {0 0.0 1 0.0} (:sds info)))
      (is (= 7 (:chosen (second (arb/select b {7 [0]})))))))
  (testing "Thompson exploration visits equal candidates both ways"
    (let [a (-> (arb/make-arbiter {:feature-width 2 :prior-var 0.01
                                   :explore :thompson :tau 1.0 :seed 42})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          counts (loop [i 0 aa a c0 0 c1 0]
                   (if (< i 400)
                     (let [[aa' info] (arb/select aa {0 [0] 1 [1]})]
                       (recur (inc i) aa'
                              (if (= 0 (:chosen info)) (inc c0) c0)
                              (if (= 1 (:chosen info)) (inc c1) c1)))
                     [c0 c1]))]
      (is (every? #(and (> (long %) 100) (< (long %) 300)) counts))
      (is (= 400 (reduce + counts))))))

(deftest observe-math-inflation-and-errors
  (testing "exact Bayesian linear observation update"
    (let [a (-> (arb/make-arbiter {:feature-width 3 :prior-var 0.04
                                   :sigma2 0.02 :forget 1.0})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          a1 (arb/observe a 0 [0 2] 1.0)
          st0 (arb/candidate-state a1 0)
          st1 (arb/candidate-state a1 1)]
      (is (vec-approx? (:mu st0) [0.4 0.0 0.4]))
      (is (vec-approx? (:var st0) [0.024 0.04 0.024]))
      (is (vec-approx? (:mu st1) [0.0 0.0 0.0]))
      (is (vec-approx? (:var st1) [0.04 0.04 0.04]))
      (let [a2 (arb/observe a1 0 [1] -0.5)
            st2 (arb/candidate-state a2 0)
            ;; v=0.04, denom=.06, err=-.5 -> mu=-.333333..., v=.04-.0016/.06
            exp-mu (/ (* 0.04 -0.5) 0.06)
            exp-v (- 0.04 (/ 0.0016 0.06))]
        (is (approx? (nth (:mu st2) 1) exp-mu))
        (is (approx? (nth (:var st2) 1) exp-v))
        (is (approx? (nth (:mu st2) 0) 0.4) "inactive feature mean unchanged")
        (is (approx? (nth (:var st2) 0) 0.024) "inactive feature var unchanged when forget=1"))))
  (testing "forget returns variances toward prior for all active candidates"
    (let [a (-> (arb/make-arbiter {:feature-width 3 :prior-var 0.04
                                   :sigma2 0.02 :forget 0.5})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          a1 (arb/observe a 0 [0 2] 1.0)
          st (arb/candidate-state a1 0)
          other (arb/candidate-state a1 1)
          infl 0.04
          denom (+ 0.02 infl infl)
          exp-mu (/ infl denom)
          exp-v (- infl (/ (* infl infl) denom))]
      (is (approx? (nth (:mu st) 0) exp-mu))
      (is (approx? (nth (:var st) 0) exp-v))
      (is (approx? (nth (:var st) 1) 0.04) "inactive feature returns to prior variance")
      (is (vec-approx? (:var other) [0.04 0.04 0.04])))
    (let [a (-> (arb/make-arbiter {:feature-width 3 :prior-var 0.01
                                   :sigma2 0.02 :forget 0.999})
                (arb/add-candidate 0))
          a1 (arb/observe a 0 [0] 0.0)
          st (arb/candidate-state a1 0)]
      (is (approx? (nth (:var st) 1) 0.01)
          "unobserved feature variance is bounded by prior variance")))
  (testing "long runs keep sparse feature variances bounded and finite"
    (let [prior 0.01
          a0 (-> (arb/make-arbiter {:feature-width 2 :prior-var prior
                                    :sigma2 0.02 :forget 0.999
                                    :explore :greedy})
                 (arb/add-candidate 0))
          a (loop [a a0 i 0]
              (if (< i 10000)
                (recur (arb/observe a 0 [0] (if (even? i) 1.0 -1.0)) (inc i))
                a))
          st (arb/candidate-state a 0)
          [_ info] (arb/select a {0 [0 1]})]
      (doseq [v (:var st)]
        (is (>= (double v) 0.0))
        (is (<= (double v) (+ prior 1e-12)))
        (is (not (or (Double/isNaN (double v)) (Double/isInfinite (double v))))))
      (is (every? #(and (>= (double %) 0.0)
                        (not (Double/isNaN (double %)))
                        (not (Double/isInfinite (double %))))
                  (vals (:sds info))))
      (is (= 0 (:chosen info)))))
  (testing "unobserved active candidate uncertainty grows toward prior"
    (let [prior 0.04
          a0 (-> (arb/make-arbiter {:feature-width 2 :prior-var prior
                                    :sigma2 0.02 :forget 0.5
                                    :explore :greedy})
                 (arb/add-candidate 0)
                 (arb/add-candidate 1))
          a1 (arb/observe a0 1 [0] 0.0)
          st1 (arb/candidate-state a1 1)
          v1 (double (nth (:var st1) 0))
          a2 (arb/observe a1 0 [0] 0.0)
          st2 (arb/candidate-state a2 1)
          v2 (double (nth (:var st2) 0))
          a3 (loop [a a2 i 0]
               (if (< i 20)
                 (recur (arb/observe a 0 [0] 0.0) (inc i))
                 a))
          v3 (double (nth (:var (arb/candidate-state a3 1)) 0))]
      (is (< v1 prior))
      (is (> v2 v1) "unobserved candidate variance grows when forget < 1")
      (is (<= v2 prior))
      (is (> v3 v2))
      (is (<= v3 prior))
      (is (approx? v3 prior 1e-3))))
  (testing "variance update cannot cancel negative and sds stay non-NaN"
    (let [a (-> (arb/make-arbiter {:feature-width 3 :prior-var 1e12
                                   :sigma2 1e-3 :forget 1.0
                                   :explore :thompson :seed 7})
                (arb/add-candidate 0)
                (arb/observe 0 [0 1 2] 1e6))
          st (arb/candidate-state a 0)
          [_ info] (arb/select a {0 [0 1 2]})]
      (doseq [v (:var st)]
        (is (>= (double v) 0.0))
        (is (not (or (Double/isNaN (double v))
                     (Double/isInfinite (double v))))))
      (doseq [sd (vals (:sds info))]
        (is (>= (double sd) 0.0))
        (is (not (or (Double/isNaN (double sd))
                     (Double/isInfinite (double sd))))))))
  (testing "invalid observations and feature specs error"
    (let [a (-> (arb/make-arbiter {:feature-width 3})
                (arb/add-candidate 0))]
      (is (thrown? Exception (arb/observe a 99 [0] 1.0)))
      (is (thrown? Exception (arb/observe a 0 [3] 1.0)))
      (is (thrown? Exception (arb/observe a 0 [0 0] 1.0)))
      (is (thrown? Exception (arb/select a {})))
      (is (thrown? Exception (arb/select a {0 [0 5]}))))))

(deftest dynamic-candidates-identity-retention-drop-and-no-fixed-k
  (let [a0 (arb/make-arbiter {:feature-width 3 :prior-var 0.04
                              :sigma2 0.02 :forget 1.0 :explore :greedy})
        a1 (reduce arb/add-candidate a0 [0 1 2 3 4 5])]
    (is (= [0 1 2 3 4 5] (arb/active-candidates a1)))
    (is (= 6 (count (get-in (arb/select a1 {0 [0] 1 [1] 2 [2]
                                             3 [0] 4 [1] 5 [2]})
                             [1 :means]))))
    (testing "active duplicate add errors and unknown retire errors"
      (is (thrown? Exception (arb/add-candidate a1 2)))
      (is (thrown? Exception (arb/retire-candidate a1 99))))
    (testing "retire archives exact state and re-add restores it"
      (let [a2 (arb/observe a1 2 [0] 1.0)
            st-before (arb/candidate-state a2 2)
            a3 (arb/retire-candidate a2 2)
            a4 (arb/add-candidate a3 2)]
        (is (= [0 1 3 4 5] (arb/active-candidates a3)))
        (is (= [2] (arb/archived-candidates a3)))
        (is (false? (:active? (arb/candidate-state a3 2))))
        (is (= st-before (arb/candidate-state a4 2)))
        (is (= (arb/candidate-state a2 2) (arb/candidate-state a4 2)))
        (is (= (arb/candidate-state (arb/observe a2 2 [1] 0.5) 2)
               (arb/candidate-state (arb/observe a4 2 [1] 0.5) 2)))))
    (testing "drop discards state and fresh add resets to prior"
      (let [a2 (arb/observe a1 3 [0] 1.0)
            a3 (arb/retire-candidate a2 3 {:drop? true})
            a4 (arb/add-candidate a3 3)
            st (arb/candidate-state a4 3)]
        (is (= [] (arb/archived-candidates a3)))
        (is (= [0.0 0.0 0.0] (:mu st)))
        (is (vec-approx? (:var st) [0.04 0.04 0.04]))
        (is (= [0 1 2 3 4 5] (arb/active-candidates a4)))))
    (testing "keyword ids sort deterministically and tie lowest"
      (let [ak (-> (arb/make-arbiter {:feature-width 2 :prior-var 0.04
                                      :explore :greedy})
                   (arb/add-candidate :b)
                   (arb/add-candidate :a))]
        (is (= [:a :b] (arb/active-candidates ak)))
        (is (= :a (:chosen (second (arb/select ak {:a [0] :b [0]})))))))))
