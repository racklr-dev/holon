(ns holon.agent.credit-test
  (:require [clojure.test :refer [deftest is]]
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
