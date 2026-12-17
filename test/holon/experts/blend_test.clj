(ns holon.experts.blend-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.experts.blend :as blend]))

(defn- one-hot [k c]
  (let [p (double-array k)] (aset p c 1.0) p))

(defn- uniform [k]
  (let [p (double-array k) u (/ 1.0 k)] (dotimes [i k] (aset p i u)) p))

(deftest weights-start-uniform-and-normalize
  (let [pool (blend/make-pool 3)
        w (blend/weights pool)]
    (is (every? #(< (Math/abs (- (/ 1.0 3.0) %)) 1e-12) (vec w)))
    (is (< (Math/abs (- 1.0 (reduce + (vec w)))) 1e-12))))

(deftest good-expert-wins-and-noise-costs-little
  (let [k 4
        pool (blend/make-pool 3 {:temper 1.0})
        rng (java.util.Random. 5)
        outcomes (vec (repeatedly 200 #(mod (.nextInt rng) k)))
        expert-probs (fn [y]
                       [(one-hot k y)                         ; good
                        (uniform k)                           ; uninformative
                        (one-hot k (mod (inc y) k))])         ; confidently wrong
        score (fn [probs y] (blend/log-score probs y))]
    (let [scores
          (reduce (fn [acc y]
                    (let [ps (expert-probs y)
                          mix (blend/observe! pool ps y)]
                      (-> acc
                          (update :pool + (Math/log (aget mix y)))
                          (update :good + (score (first ps) y)))))
                  {:pool 0.0 :good 0.0} outcomes)
          n (count outcomes)
          w (blend/weights pool)
          pool-avg (/ (:pool scores) n)
          good-avg (/ (:good scores) n)]
      (is (> (aget w 0) 0.99) (str "good weight " (aget w 0)))
      (is (< (aget w 1) 0.01) (str "uniform noise weight " (aget w 1)))
      (is (< (aget w 2) 0.01) (str "wrong expert weight " (aget w 2)))
      (testing "the pool's average log score is within 0.02 nats of the good expert"
        (is (< (Math/abs (- pool-avg good-avg)) 0.02)
            (str "pool " pool-avg " good " good-avg))))))

(deftest discount-adapts-when-the-best-expert-changes
  (let [k 3
        pool (blend/make-pool 2 {:discount 0.9 :temper 0.5})
        outcomes (vec (concat (repeat 100 0) (repeat 100 1)))]
    (doseq [y outcomes]
      (let [ps [(one-hot k 0) (one-hot k 1)]]
        (blend/observe! pool ps y)))
    (let [w (blend/weights pool)]
      (is (> (aget w 1) 0.9) (str "weight on the new best expert " (aget w 1))))))

(deftest pool-mixture-is-a-distribution
  (let [pool (blend/make-pool 2)
        mix (blend/pool-probs pool [(double-array [0.2 0.8]) (double-array [0.5 0.5])])]
    (is (< (Math/abs (- 1.0 (reduce + (vec mix)))) 1e-12))
    (is (< (Math/abs (- 0.35 (aget mix 0))) 1e-12))))

(deftest native-pool-matches-reference-values
  (let [pool (blend/make-pool 3 {:discount 0.9 :temper 0.5})
        exps (mapv (fn [i]
                     (let [a (double-array 7)]
                       (dotimes [c 7] (aset a c (+ 0.05 (* 0.11 (+ c i)))))
                       a))
                   (range 3))
        w0 (blend/weights pool)
        mix0 (blend/pool-probs pool exps)
        mix1 (blend/observe! pool exps 2)
        mix-expected [0.15999999999999998 0.26999999999999996 0.38 0.49
                      0.6000000000000001 0.71 0.8200000000000001]]
    (is (every? #(< (Math/abs (- (/ 1.0 3.0) (double %))) 1e-15) (vec w0)))
    (doseq [[e a] (map vector mix-expected (vec mix0))]
      (is (< (Math/abs (- (double e) (double a))) 1e-15)))
    (doseq [[e a] (map vector mix-expected (vec mix1))]
      (is (< (Math/abs (- (double e) (double a))) 1e-15)))))

(deftest observe-and-weights-match-finite-reference-values
  (let [pool (blend/make-pool 3 {:discount 0.9 :temper 0.5})
        exps (mapv (fn [i]
                     (let [a (double-array 7)]
                       (dotimes [c 7] (aset a c (+ 0.05 (* 0.11 (+ c i)))))
                       a))
                   (range 3))]
    (blend/weights pool)
    (blend/pool-probs pool exps)
    (blend/observe! pool exps 2)
    (let [lw (vec (:log-weights pool))
          w (vec (blend/weights pool))
          lw-exp [-1.2622868027859517 -1.0914121559249232 -0.9642950867328028]
          w-exp [0.2830061067963719 0.335742038674177 0.38125185452945104]]
      (doseq [[e a] (map vector lw-exp lw)]
        (is (< (Math/abs (- (double e) (double a))) 1e-15)))
      (doseq [[e a] (map vector w-exp w)]
        (is (< (Math/abs (- (double e) (double a))) 1e-15))))))

(deftest non-finite-inputs-match-reference-propagation
  (let [exps [(double-array [0.2 0.3 0.5])
              (double-array [0.1 0.2 0.7])
              (double-array [0.3 0.3 0.4])]]
    (testing "NaN or +Inf log-weights poison every weight and yield a zero mixture"
      (doseq [bad [Double/NaN Double/POSITIVE_INFINITY]]
        (let [pool (blend/make-pool 3 {:initial-log-weights (double-array [0.0 bad 1.0])})
              w (blend/weights pool)
              mix (blend/pool-probs pool exps)]
          (is (every? #(not= % %) (vec w)))
          (is (every? #(zero? (double %)) (vec mix))))))
    (testing "-Inf log-weight becomes a zero weight and is skipped"
      (let [pool (blend/make-pool 3 {:initial-log-weights (double-array [0.0 Double/NEGATIVE_INFINITY 1.0])})
            w (blend/weights pool)
            mix (blend/pool-probs pool exps)]
        (is (< (Math/abs (- 0.2689414213699951 (aget w 0))) 1e-15))
        (is (zero? (aget w 1)))
        (is (< (Math/abs (- 0.7310585786300049 (aget w 2))) 1e-15))
        (is (< (Math/abs (- 0.2731058578630005 (aget mix 0))) 1e-15))
        (is (< (Math/abs (- 0.3 (aget mix 1))) 1e-15))
        (is (< (Math/abs (- 0.4268941421369995 (aget mix 2))) 1e-15))))
    (testing "NaN expert probability propagates through the mixture"
      (let [pool (blend/make-pool 3)
            ps [(double-array [0.2 Double/NaN 0.5])
                (double-array [0.1 0.2 0.7])
                (double-array [0.3 0.3 0.4])]
            mix (blend/pool-probs pool ps)]
        (is (< (Math/abs (- 0.2 (aget mix 0))) 1e-15))
        (is (not= (aget mix 1) (aget mix 1)))
        (is (< (Math/abs (- 0.5333333333333333 (aget mix 2))) 1e-15))))
    (testing "NaN outcome probability poisons the log-weights"
      (let [pool (blend/make-pool 3 {:discount 0.9 :temper 0.5})
            ps [(double-array [0.2 Double/NaN 0.5])
                (double-array [0.1 0.2 0.7])
                (double-array [0.3 0.3 0.4])]
            mix (blend/observe! pool ps 1)]
        (is (not= (aget mix 1) (aget mix 1)))
        (is (every? #(not= % %) (vec (:log-weights pool))))))
    (testing "+Inf outcome probability poisons the log-weights"
      (let [pool (blend/make-pool 3 {:discount 0.9 :temper 0.5})
            ps [(double-array [Double/POSITIVE_INFINITY 0.3 0.5])
                (double-array [0.1 0.2 0.7])
                (double-array [0.3 0.3 0.4])]
            mix (blend/observe! pool ps 0)]
        (is (= Double/POSITIVE_INFINITY (aget mix 0)))
        (is (every? #(not= % %) (vec (:log-weights pool))))))))
