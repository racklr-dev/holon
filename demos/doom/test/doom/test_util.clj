(ns doom.test-util
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]))

(defn fixture-file [name]
  (let [cands [(io/file "fixtures" name)
               (io/file "demos/doom/fixtures" name)
               (io/file "../../fixtures" name)]
        f (first (filter #(.exists ^java.io.File %) cands))]
    (when-not f
      (throw (ex-info "fixture not found" {:name name})))
    f))

(defn fixture-states [name]
  (->> (str/split-lines (slurp (fixture-file name)))
       (remove str/blank?)
       (mapv #(json/read-str % :key-fn keyword))))
