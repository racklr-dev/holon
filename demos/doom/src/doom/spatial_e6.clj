(ns doom.spatial-e6
  "S1b E6 runner: writes results/spatial-s1b artifacts. Benchmark harness
  lives in bench (holon.bench.spatial-e6); engine defaults untouched.

  S1b-2 adds a `preflight` command that runs the pre-registered frozen-deficit
  stop-rule harness check before any E6 rerun and stops before recovery
  scoring/reporting."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.bench.spatial-e6 :as e6]))

(def default-out-dir "results/spatial-s1b")
(def default-s1b2-out-dir "results/spatial-s1b2")

(defn- wjsonl! [p rows]
  (io/make-parents p)
  (spit p (str (str/join "\n"
                         (map (fn [r]
                                (json/write-str
                                 (into {} (for [[k v] r]
                                            [(name k)
                                             (if (= :family k) (name v) v)]))))
                              rows))
               "\n")))

(defn- write-edn! [p v]
  (io/make-parents p)
  (spit p (pr-str v)))

(defn run-full! [out-dir]
  (let [t0 (System/nanoTime)
        res (e6/run-e6 {})
        wall (/ (double (- (System/nanoTime) t0)) 1e6)
        summary (assoc (:summary res)
                       :wall-ms wall
                       :all-gates (:all-gates res)
                       :adopt? (:adopt? res)
                       :adopted-arms (:adopted-arms res)
                       :datasets (:datasets res))]
    (write-edn! (str out-dir "/e6.edn") res)
    (write-edn! (str out-dir "/e6-criteria.edn") (:gates res))
    (write-edn! (str out-dir "/e6-summary.edn") summary)
    (write-edn! (str out-dir "/e6-latency.edn") (:latency (:summary res)))
    (write-edn! (str out-dir "/e6-preflight.edn") (:preflight (:summary res)))
    (wjsonl! (str out-dir "/e6-trials.jsonl") (:rows res))
    (println "E6 rows" (count (:rows res)) "wall ms" wall)
    (println "E6 gates" (pr-str (:gates res)))
    (println "E6 adopt?" (:adopt? res) "adopted arms" (:adopted-arms res))
    (flush)
    (System/exit 0)))

(defn run-preflight! [out-dir]
  (let [t0 (System/nanoTime)
        entries (vec (for [fam e6/graph-families seed e6/seeds]
                       (e6/frozen-deficit-entry seed fam)))
        res (e6/frozen-deficit-check entries)
        artifact (assoc res
                        :experiment "E6-S1b2-preflight"
                        :families (vec e6/graph-families)
                        :seeds e6/seeds
                        :harness-stop-rule "batch-end - frozen-layout end-of-stream post-change AUC >= 0.08 on every graph family/seed"
                        :full-e6-run-started? false
                        :recovery-scored? false
                        :recovery-reported? false
                        :wall-ms (/ (double (- (System/nanoTime) t0)) 1e6))
        path (str out-dir "/e6-preflight.edn")]
    (write-edn! path artifact)
    (println "E6 S1b-2 preflight" (if (:pass? res) "PASS" "FAIL")
             "failures" (count (:failures res)) "artifact" path)
    (doseq [e (:entries res)]
      (println (name (:family e)) (:seed e)
               "batch-end" (format "%.4f" (:batch-end-auc e))
               "frozen" (format "%.4f" (:frozen-layout-auc e))
               "deficit" (format "%.4f" (:deficit e))
               (if (:passed? e) "pass" "FAIL")))
    (flush)
    (System/exit (if (:pass? res) 0 1))))

(defn -main [& args]
  (let [cmd (or (first args) "run")
        out-dir (or (second args)
                    (if (= cmd "preflight") default-s1b2-out-dir default-out-dir))]
    (case cmd
      "preflight" (run-preflight! out-dir)
      "run" (run-full! out-dir)
      (do (println "usage: doom.spatial-e6 [run|preflight] [out-dir]")
          (System/exit 2)))))
