(ns holon.slow-test-runner
  (:require [clojure.test :as t]
            [holon.memory.gla-test]
            [holon.memory.gla-csr1-test]
            [holon.memory.gla-csr2-test]
            [holon.memory.gla-csr3-test]))

(def test-namespaces
  '[holon.memory.gla-test
    holon.memory.gla-csr1-test
    holon.memory.gla-csr2-test
    holon.memory.gla-csr3-test])

(defn -main [& _]
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
