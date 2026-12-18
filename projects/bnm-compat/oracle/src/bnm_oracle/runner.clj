(ns bnm-oracle.runner
  "Oracle artifact generator run on a bnm-only classpath (no compat src), so
  bnm.core resolves to the real bayesian-news-model library. Writes the
  committed EDN artifacts the compat tests compare against."
  (:require [bnm-oracle.snapshot :as snapshot]
            [bnm-scenario.interp :as interp]
            [bnm-scenario.slice :as slice]
            [bnm-scenario.synthetic :as synthetic]
            [bnm.store :as store]))

(defn -main [& args]
  (let [mode (first args)
        out (second args)
        out2 (nth args 2 nil)]
    (case mode
      "synthetic"
      (let [artifact (interp/run synthetic/scenario (store/memory-store))]
        (interp/write-artifact! out artifact)
        (println "wrote" out "steps" (count (:steps artifact))))
      "slice"
      (let [artifact (interp/run (slice/scenario) (store/memory-store))]
        (interp/write-artifact! out artifact)
        (println "wrote" out "steps" (count (:steps artifact))))
      "snapshot"
      (snapshot/run! out out2)
      (throw (ex-info "unknown oracle mode" {:mode mode})))))
