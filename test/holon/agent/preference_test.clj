(ns holon.agent.preference-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.preference :as pref]))

(defn- approx [a b] (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest expected-utility-equals-brute-force
  (let [q [0.2 0.5 0.3]
        c [0.0 0.5 -1.0]
        lse (Math/log (reduce + (map #(Math/exp %) c)))
        lps (mapv #(- % lse) c)
        brute (reduce + (map (fn [p lp] (* p lp)) q lps))]
    (is (approx (pref/expected-utility q c) brute))
    (is (approx (* 2.0 (pref/expected-utility q c)) (pref/expected-utility-over-time [q q] c)))
    (is (approx (pref/expected-utility-over-time [q q] [c c]) (* 2.0 brute))))
  (let [c [1.0 1.0 1.0]]
    (is (approx (pref/expected-utility [0.2 0.5 0.3] c) (- (Math/log 3.0))))))

(deftest info-gain-certain-vs-uncertain
  (let [A [[1.0 0.0] [0.0 1.0]]]
    (is (approx (pref/info-gain A [1.0 0.0]) 0.0))
    (is (approx (pref/info-gain A [0.0 1.0]) 0.0))
    (is (approx (pref/info-gain A [0.5 0.5]) (Math/log 2.0)))
    (is (pos? (pref/info-gain A [0.8 0.2]))))
  (let [uninformative [[0.5 0.5] [0.5 0.5]]]
    (is (approx (pref/info-gain uninformative [0.5 0.5]) 0.0)))
  (let [A [[0.9 0.1] [0.1 0.9]]]
    (is (pos? (pref/info-gain A [0.7 0.3])))
    (is (approx (pref/info-gain A [1.0 0.0]) 0.0))))
