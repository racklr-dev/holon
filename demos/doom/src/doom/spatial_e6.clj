(ns doom.spatial-e6
  "S1b E6 runner: writes results/spatial-s1b artifacts. Benchmark harness
  lives in bench (holon.bench.spatial-e6); engine defaults untouched."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.bench.spatial-e6 :as e6]))

(def out-dir "results/spatial-s1b")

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

(defn -main [& _]
  (let [t0 (System/nanoTime)
        res (e6/run-e6 {})
        wall (/ (double (- (System/nanoTime) t0)) 1e6)
        summary (assoc (:summary res)
                       :wall-ms wall
                       :all-gates (:all-gates res)
                       :adopt? (:adopt? res)
                       :datasets (:datasets res))]
    (write-edn! (str out-dir "/e6.edn") res)
    (write-edn! (str out-dir "/e6-criteria.edn") (:gates res))
    (write-edn! (str out-dir "/e6-summary.edn") summary)
    (write-edn! (str out-dir "/e6-latency.edn") (:latency (:summary res)))
    (wjsonl! (str out-dir "/e6-trials.jsonl") (:rows res))
    (println "E6 rows" (count (:rows res)) "wall ms" wall)
    (println "E6 gates" (pr-str (:gates res)))
    (println "E6 adopt?" (:adopt? res))
    (flush)
    (System/exit 0)))
