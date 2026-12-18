(ns doom.spatial-eval
  "S1 E1/E2 corrected-harness runner. Artifacts under results/spatial-s1.
  Supports e2-only rerun while preserving E1 artifacts. E3-E5 are not run
  until valid E1/E2 are reviewed."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.bench.spatial-eval :as se]))

(def out-dir "results/spatial-s1")

(defn- wjsonl! [p rows]
  (io/make-parents p)
  (spit p (str (str/join "\n" (map json/write-str rows)) "\n")))

(defn- write-edn! [p v]
  (io/make-parents p)
  (spit p (pr-str v)))

(defn- decide [e1ok e2ok]
  (cond
    (not e1ok)
    "E1 failed: investigate layout learning; do not run E3-E5"
    (not e2ok)
    "E1 passed, E2 failed: investigate where-block/readout integration; do not run E3-E5"
    :else
    "E1 passed and E2 layout validation passed gates; proceed to E3/E4/E5 under amended pre-registrations"))

(defn- e2-summary [e2]
  {:e2-arm-spatial-mrr-mean (:arm-spatial-mrr-mean e2)
   :e2-arm-spatial-hit3-mean (:arm-spatial-hit3-mean e2)
   :e2-arm-spatial-hit5-mean (:arm-spatial-hit5-mean e2)
   :e2-arm-spatial-matched-mrr-mean (:arm-spatial-matched-mrr-mean e2)
   :e2-arm-hop-first-mrr-mean (:arm-hop-first-mrr-mean e2)
   :e2-arm-hop-first-matched-mrr-mean (:arm-hop-first-matched-mrr-mean e2)
   :e2-arm-seen-count-zero-shot-mean (:arm-zero-shot-mean e2)
   :e2-arm-seen-mean (:arm-seen-mean e2)
   :e2-seen-edge-regression (:seen-edge-regression e2)
   :e2-contrasts (:contrasts e2)
   :e2-gates (:gates e2)
   :e2-all-gates (:all-gates e2)
   :e2-datasets (:datasets e2)
   :e2-exclusion-all-ok
   (every? true? (map :exclusion-ok (:datasets e2)))})

(defn- print-e2 [e2]
  (println "E2 arm spatial MRR mean" (:arm-spatial-mrr-mean e2))
  (println "E2 arm spatial hit@3 mean" (:arm-spatial-hit3-mean e2))
  (println "E2 arm spatial hit@5 mean" (:arm-spatial-hit5-mean e2))
  (println "E2 arm spatial matched MRR mean" (:arm-spatial-matched-mrr-mean e2))
  (println "E2 arm hop-first MRR diagnostic" (:arm-hop-first-mrr-mean e2))
  (println "E2 arm hop-first matched MRR diagnostic" (:arm-hop-first-matched-mrr-mean e2))
  (println "E2 arm seen-count zero-shot mean" (:arm-zero-shot-mean e2))
  (println "E2 arm seen mean" (:arm-seen-mean e2))
  (println "E2 gate contrasts" (:contrasts e2))
  (println "E2 gates" (:gates e2) "seen regression" (:seen-edge-regression e2)))

(defn- fixture-file [name]
  (let [f (first (filter #(.exists (io/file %))
                         [(io/file "../../bench/fixtures" name)
                          (io/file "bench/fixtures" name)
                          (io/file "demos/doom/../../bench/fixtures" name)
                          (io/file "../../test/fixtures" name)
                          (io/file "test/fixtures" name)]))]
    (when-not f (throw (ex-info "fixture not found" {:name name})))
    f))

(defn -main [& args]
  (io/make-parents (str out-dir "/summary.edn"))
  (if (= "e3-only" (first args))
    (let [sources (edn/read-string
                   (slurp (fixture-file "holon_567f563_src_holon.edn")))
          t0 (System/nanoTime)
          res (se/run-e3 sources {})
          wall (/ (double (- (System/nanoTime) t0)) 1e6)
          summary (assoc res :e3-wall-ms wall)]
      (write-edn! (str out-dir "/e3.edn") res)
      (wjsonl! (str out-dir "/e3-trials.jsonl") (:rows res))
      (write-edn! (str out-dir "/e3-summary.edn") summary)
      (println "E3 rows" (count (:rows res))
               "oracle" (:oracle res)
               "no-info" (:no-info res)
               "ceiling-ok" (:ceiling-ok res)
               "no-info-ok" (:no-info-ok res))
      (println "E3 wall ms" wall)
      (flush)
      (System/exit 0))
  (if (= "e2-only" (first args))
    (let [prev (edn/read-string (slurp (str out-dir "/e12-summary.edn")))
          t0 (System/nanoTime)
          e2 (se/run-e2 {})
          t1 (System/nanoTime)
          e2-wall (/ (double (- t1 t0)) 1e6)
          max-table (reduce max 0 (concat (map :max-runtime-table-bytes
                                               (:e1-datasets prev))
                                          (map :max-runtime-table-bytes
                                               (:e2-datasets e2))))
          summary (merge prev
                         (e2-summary e2)
                         {:e2-wall-ms e2-wall
                          :total-wall-ms (+ (double (:e1-wall-ms prev 0.0))
                                            e2-wall)
                          :max-runtime-table-bytes max-table
                          :decision (decide (:e1-all-gates prev)
                                            (:all-gates e2))})]
      (write-edn! (str out-dir "/e2.edn") e2)
      (wjsonl! (str out-dir "/e2-trials.jsonl") (:rows e2))
      (write-edn! (str out-dir "/e12-summary.edn") summary)
      (print-e2 e2)
      (println "E1 kept from prior artifacts:" (:e1-arm-mean-auc prev)
               (:e1-gates prev))
      (println "Decision:" (:decision summary))
      (flush)
      (System/exit 0))
    (let [t0 (System/nanoTime)
          e1 (se/run-e1 out-dir {})
          t1 (System/nanoTime)
          e2 (se/run-e2 {})
          t2 (System/nanoTime)
          summary
          (merge
           {:experiment "S1 corrected E1/E2"
            :e1-wall-ms (/ (double (- t1 t0)) 1e6)
            :e2-wall-ms (/ (double (- t2 t1)) 1e6)
            :total-wall-ms (/ (double (- t2 t0)) 1e6)
            :e1-datasets (:datasets e1)
            :e1-arm-mean-auc (:arm-mean-auc e1)
            :e1-contrasts (:contrasts e1)
            :e1-gates (:gates e1)
            :e1-all-gates (:all-gates e1)
            :max-runtime-table-bytes
            (reduce max 0 (concat (map :max-runtime-table-bytes (:datasets e1))
                                  (map :max-runtime-table-bytes (:datasets e2))))
            :decision (decide (:all-gates e1) (:all-gates e2))}
           (e2-summary e2))]
      (write-edn! (str out-dir "/e1.edn") e1)
      (wjsonl! (str out-dir "/e1-trials.jsonl") (:rows e1))
      (write-edn! (str out-dir "/e2.edn") e2)
      (wjsonl! (str out-dir "/e2-trials.jsonl") (:rows e2))
      (write-edn! (str out-dir "/e12-summary.edn") summary)
      (println "E1 arm mean AUC" (:arm-mean-auc e1))
      (println "E1 gates" (:gates e1))
      (print-e2 e2)
      (println "Decision:" (:decision summary))
      (flush)
      (System/exit 0)))))
