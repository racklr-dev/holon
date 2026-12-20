(ns doom.hierarchy-eval-common
  "Shared constants and small helpers for the hierarchy Doom evaluation."
  (:require [clojure.java.io :as io]
            [doom.hierarchy :as hier]
            [doom.shared-util :as shared]))

(def arm hier/arm)
(def seeds [1 2 3 4 5])
(def scenarios [:basic :health_gathering :defend_the_center])
(def episodes 60)
(def block-size 12)
(def out-dir "results/hierarchy")
(def frozen-path "results/effectiveness-v5/summary.edn")

(defn write-edn! [path x]
  (io/make-parents path)
  (spit path (str (pr-str x) "\n")))

(defn add-maps [a b]
  (merge-with + (or a {}) (or b {})))

(defn mean-of [sum n]
  (if (pos? (long n)) (/ (double sum) (double n)) 0.0))

(defn fractions [m total]
  (into {} (for [[k v] m] [k (mean-of v total)])))

(defn sum-path [xs path]
  (reduce + 0.0 (map #(get-in % path 0.0) xs)))

(defn int-sum-path [xs path]
  (long (reduce + 0 (map #(get-in % path 0) xs))))


(defn write-eval-artifacts!
  "Write the common EDN/JSONL/report artifact set for a Doom evaluation."
  [out-dir {:keys [summary diagnostics protocol provenance rows report]}]
  (write-edn! (str out-dir "/summary.edn") summary)
  (write-edn! (str out-dir "/diagnostics.edn") diagnostics)
  (write-edn! (str out-dir "/protocol.edn") protocol)
  (write-edn! (str out-dir "/provenance.edn") provenance)
  (shared/write-jsonl! (str out-dir "/episodes.jsonl") rows)
  (io/make-parents (str out-dir "/report.md"))
  (spit (str out-dir "/report.md") report))
