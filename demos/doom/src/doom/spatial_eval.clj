(ns doom.spatial-eval
  "S1 E1/E2 corrected-harness runner. Artifacts under results/spatial-s1.
  E3-E5 are not run until valid E1/E2 are reviewed."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.spatial.eval :as se]))

(def out-dir "results/spatial-s1")

(defn- wjsonl! [p rows]
  (io/make-parents p)
  (spit p (str (str/join "\n" (map json/write-str rows)) "\n")))

(defn- write-edn! [p v]
  (io/make-parents p)
  (spit p (pr-str v)))

(defn -main [& _]
  (io/make-parents (str out-dir "/summary.edn"))
  (let [t0 (System/nanoTime)
        e1 (se/run-e1 out-dir {})
        t1 (System/nanoTime)
        e2 (se/run-e2 {})
        t2 (System/nanoTime)
        decide (fn [e1ok e2ok]
                 (cond
                   (not e1ok)
                   "E1 failed: investigate layout learning; do not run E3-E5"
                   (not e2ok)
                   "E1 passed, E2 failed: investigate where-block/readout integration; do not run E3-E5"
                   :else
                   "E1 and E2 passed gates; review before running E3-E5"))
        summary
        {:experiment "S1 corrected E1/E2"
         :e1-wall-ms (/ (double (- t1 t0)) 1e6)
         :e2-wall-ms (/ (double (- t2 t1)) 1e6)
         :total-wall-ms (/ (double (- t2 t0)) 1e6)
         :e1-datasets (:datasets e1)
         :e2-datasets (:datasets e2)
         :e1-arm-mean-auc (:arm-mean-auc e1)
         :e1-contrasts (:contrasts e1)
         :e1-gates (:gates e1)
         :e1-all-gates (:all-gates e1)
         :e2-arm-spatial-top1-mean (:arm-spatial-top1-mean e2)
         :e2-arm-spatial-mrr-mean (:arm-spatial-mrr-mean e2)
         :e2-arm-seen-count-zero-shot-mean (:arm-zero-shot-mean e2)
         :e2-arm-seen-mean (:arm-seen-mean e2)
         :e2-seen-edge-regression (:seen-edge-regression e2)
         :e2-contrasts (:contrasts e2)
         :e2-gates (:gates e2)
         :e2-all-gates (:all-gates e2)
         :e2-exclusion-all-ok
         (every? true? (map :exclusion-ok (:datasets e2)))
         :max-runtime-table-bytes
         (reduce max 0 (concat (map :max-runtime-table-bytes (:datasets e1))
                               (map :max-runtime-table-bytes (:datasets e2))))
         :decision (decide (:all-gates e1) (:all-gates e2))}]
    (write-edn! (str out-dir "/e1.edn") e1)
    (wjsonl! (str out-dir "/e1-trials.jsonl") (:rows e1))
    (write-edn! (str out-dir "/e2.edn") e2)
    (wjsonl! (str out-dir "/e2-trials.jsonl") (:rows e2))
    (write-edn! (str out-dir "/e12-summary.edn") summary)
    (println "E1 arm mean AUC" (:arm-mean-auc e1))
    (println "E1 gates" (:gates e1))
    (println "E2 arm spatial top1 mean" (:arm-spatial-top1-mean e2))
    (println "E2 arm spatial MRR mean" (:arm-spatial-mrr-mean e2))
    (println "E2 arm seen-count zero-shot mean" (:arm-zero-shot-mean e2))
    (println "E2 arm seen mean" (:arm-seen-mean e2))
    (println "E2 gate contrast" (:contrasts e2))
    (println "E2 gates" (:gates e2) "seen regression" (:seen-edge-regression e2))
    (println "Decision:" (:decision summary))
    (flush)
    (System/exit 0)))
