(ns holon.bench.sensory-test
  (:require [clojure.test :refer [deftest is]]
            [holon.bench.sensory :as bench]))

(deftest synthetic-sensory-benchmark-smoke
  (let [r (bench/run {:visual-frames 4 :audio-frames 8 :network-windows 10})]
    (is (= 4 (get-in r [:visual :frames])))
    (is (= 19200 (long (get-in r [:visual :pixels-per-frame]))))
    (is (= 8 (get-in r [:audio :frames])))
    (is (= 10 (get-in r [:network :windows])))
    (is (every? #(and (number? (double (:ms %))) (pos? (double (:ms %))))
                (vals r)))))
