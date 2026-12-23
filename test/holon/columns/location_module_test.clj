(ns holon.columns.location-module-test
  "The movement test follows testPathIntegration in htmresearch's
  tests/regions/location_region_test.py (Numenta, AGPL-3.0), with its module
  scales and orientations."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.location-module :as lm]
            [holon.rng :as rng]))

(def ^:private input-size 400)

(defn- modules [seed]
  (let [r (rng/make-rng seed)]
    (vec (for [i (range 5) k (range 2)]
           (let [angle (* (/ Math/PI 180.0) 15.0 (rng/next-double! r))]
             (lm/make-module
              (merge (lm/rat-module-params 8)
                     {:scale (* 10.0 (Math/pow (Math/sqrt 2.0) i))
                      :orientation (if (zero? k) angle (- angle))
                      :anchor-input-size input-size
                      :activation-threshold 8 :learning-threshold 8
                      :initial-permanence 1.0 :sample-size 10
                      :seed (+ seed (* 10 i) k)})))))))

(defn- place [ms] (mapv lm/activate-random-location ms))
(defn- move [ms d] (mapv #(lm/movement-compute % d) ms))
(defn- sense [ms input learn?] (mapv #(lm/sensory-compute % input input learn?) ms))
(defn- code [ms] (mapv #(vec (:active-cells %)) ms))
(defn- pattern [i] (vec (range (* i 10) (* (inc i) 10))))

(deftest path-integration
  (let [start (place (modules 1))
        away (move start [0 10])]
    (is (every? seq (code start)) "every position activates some cells")
    (is (not= (code start) (code away)))
    (testing "back in two steps"
      (is (= (code start) (code (-> away (move [0 -5]) (move [0 -5]))))))
    (testing "a different route to the same position"
      (is (= (code (-> start (move [3 4]) (move [7 -9])))
             (code (-> start (move [10 0]) (move [0 -5]))))))))

(deftest firing-falls-off-with-the-distance-on-the-tiled-plane
  (let [m (first (place (modules 3)))
        [[bi bj]] (:bump-phases m)
        n (long (:cells-per-axis m))
        rates (lm/cell-excitations m)
        nearest (fn [cell]
                  (let [ci (/ (+ 0.5 (quot cell n)) n) cj (/ (+ 0.5 (rem cell n)) n)]
                    (reduce min
                            (for [ti (range -3 4) tj (range -3 4)]
                              (let [p (+ ti (- ci bi)) q (+ tj (- cj bj))
                                    x (+ p (* 0.5 q)) y (* (Math/sqrt 0.75) q)]
                                (Math/sqrt (+ (* x x) (* y y))))))))]
    (is (every? (fn [cell]
                  (< (Math/abs (- (aget rates cell)
                                  (lm/gaussian lm/rat-bump-sigma (nearest cell))))
                     1.0e-9))
                (range (* n n))))
    (is (= [(apply max rates)] (map #(aget rates %) (:learning-cells m))))))

(deftest a-learned-input-brings-back-its-position
  (let [home (place (modules 5))
        learned (-> home (sense (pattern 0) true)
                    (move [12 5]) (sense (pattern 1) true))
        there (code learned)
        lost (mapv lm/reset learned)
        found (sense lost (pattern 1) false)
        near? (fn [a b] (every? true? (map #(<= (/ (count %2) 2) (count (filter (set %1) %2))) a b)))]
    (is (every? empty? (code lost)))
    (is (near? (code found) there) "sensing it again activates the same cells")
    (is (near? (code (move found [-12 -5])) (code home))
        "and from there the way home is known without having taken it")
    (is (every? empty? (code (sense lost (pattern 7) false)))
        "an unknown input supports no position")))

(deftest an-ambiguous-input-keeps-every-possible-position
  (let [learned (-> (place (modules 7)) (sense (pattern 0) true)
                    (move [9 4]) (sense (pattern 1) true)
                    (move [6 -13]) (sense (pattern 0) true))
        unsure (sense (mapv lm/reset learned) (pattern 0) false)
        shifted (move unsure [9 4])]
    (is (some #(= 2 (count (:bump-phases %))) unsure)
        "two positions can only share a phase in some of the modules")
    (is (= (map #(count (:bump-phases %)) unsure)
           (map #(count (:bump-phases %)) shifted))
        "moving shifts every possibility")
    (is (every? (fn [[both one]]
                  (some (set one) both))
                (map vector (code shifted)
                     (code (sense (mapv lm/reset learned) (pattern 1) false))))
        "one of them is the place the second input was learned at")))

(deftest together-modules-tell-apart-more-positions-than-they-have-cells
  (let [ms (mapv #(assoc % :bump-phases [[0.0 0.0]]) (subvec (modules 9) 0 6))
        places (for [x (range 40) y (range 40)] [(* 1.7 x) (* 1.7 y)])
        nearest (fn [d] (mapv #(vec (:learning-cells (lm/movement-compute % d))) ms))
        cells (reduce + (map lm/number-of-cells ms))]
    (is (= 1600 (count (distinct (map nearest places)))))
    (is (< cells 1600))))
