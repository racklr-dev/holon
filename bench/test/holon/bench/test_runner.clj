(ns holon.bench.test-runner
  (:require [clojure.test :as t]
            [holon.bench.lm-test]))

(def test-namespaces
  '[holon.bench.lm-test])

(defn -main [& _]
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
