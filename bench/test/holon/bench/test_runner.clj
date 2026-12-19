(ns holon.bench.test-runner
  (:require [clojure.test :as t]
            [holon.bench.lm-test]
            [holon.bench.spatial-eval-test]
            [holon.bench.spatial-e6-test]
            [holon.bench.arbiter-a1-test]
            [holon.bench.s1c-c0-test]))

(def test-namespaces
  '[holon.bench.lm-test
    holon.bench.spatial-eval-test
    holon.bench.spatial-e6-test
    holon.bench.arbiter-a1-test
    holon.bench.s1c-c0-test])

(def ^:private deferred-parked-timing-vars
  '[[holon.bench.spatial-e6-test e6-runner-ordering-and-latency-stress-row]])

(defn- defer-parked-timing!
  "CI-only: skip wall-clock timing assertion var in parked S1b-2 bench file
  (user-deferred 3sh.27) until that branch lands; local/default runs execute
  it and parked files stay untouched."
  []
  (when (= "1" (System/getenv "HOLON_CI_DEFER_PARKED_TIMING"))
    (doseq [[ns-sym var-sym] deferred-parked-timing-vars]
      (println (str "CI deferred parked timing var (3sh.27/S1b-2): "
                    ns-sym "/" var-sym))
      (ns-unmap ns-sym var-sym))))

(defn -main [& _]
  (defer-parked-timing!)
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
