(ns holon.agent.credit-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.credit :as c]))

(deftest compose-mixes-sources-and-scales
  (let [cr (c/make-credit {:w-drive 2.0 :w-env 1.0 :w-feedback -0.5
                           :scale-rate 0.25 :scale-floor 1.0})
        [cr1 r1] (c/compose cr {:drive-reduction 0.5 :env-reward 1.0 :feedback 2.0})]
    (is (< (Math/abs (- r1 1.0)) 1e-12))
    (let [[_ r2] (c/compose cr {:feedback 4.0})]
      (is (< (Math/abs (- r2 -2.0)) 1e-12)))
    (is (pos? (:scale cr1))))
  (let [cr (c/make-credit {:scale-rate 0.25 :scale-floor 1.0})]
    (loop [i 0 cr cr max-scaled 0.0]
      (if (< i 200)
        (let [[cr' s] (c/compose cr {:env-reward 100.0})]
          (is (< (Math/abs s) 5.0))
          (recur (inc i) cr' (max max-scaled (Math/abs s))))
        (do
          (is (< max-scaled 5.0))
          (let [[_ s] (c/compose cr {:env-reward 100.0})]
            (is (< (Math/abs (- (Math/abs s) 1.0)) 0.05))))))))

(deftest reward-centering-zeroes-constant-task-reward
  (let [mk #(c/make-credit {:reward-centering {:clip 3.0}
                            :scale-rate 0.05 :scale-floor 1.0})
        run (fn [xs]
              (let [[_ out] (reduce (fn [[cr out] x]
                                      (let [[cr' r] (c/compose cr {:env-reward x})]
                                        [cr' (conj out (double r))]))
                                    [(mk) []] xs)]
                out))
        approx (fn [a b] (< (Math/abs (- (double a) (double b))) 1e-9))]
    (testing "constant reward is driven to zero after warm start"
      (let [out (run [4.0 4.0 4.0 4.0 4.0])]
        (is (every? #(approx % 0.0) out)))
      (let [out (run [-4.0 -4.0 -4.0 -4.0])]
        (is (every? #(approx % 0.0) out))))
    (testing "spike after constant reward: centered sequence values"
      (let [out1 (run [4.0 4.0 4.0 4.0 -96.0 4.0 4.0])
            out2 (run [-4.0 -4.0 -4.0 103.0 -4.0 -4.0])
            close? (fn [a b] (< (Math/abs (- (double a) (double b))) 0.002))]
        (is (close? (nth out1 4) -20.0) (str out1))
        (is (close? (nth out1 5) 0.03) (str out1))
        (is (close? (nth out2 3) 20.0) (str out2))
        (is (close? (nth out2 4) -0.028) (str out2))))))
