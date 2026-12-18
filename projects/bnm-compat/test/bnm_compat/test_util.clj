(ns bnm-compat.test-util
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]))

(defn project-root []
  (let [r (io/resource "bnm_compat/test_runner.clj")]
    (if (and r (= "file" (.getProtocol ^java.net.URL r)))
      (-> (io/file (java.net.URI. (str r)))
          .getParentFile .getParentFile .getParentFile str)
      (System/getProperty "user.dir"))))

(defn path
  "Absolute path under the project root."
  [& parts]
  (apply io/file (project-root) parts))

(defn fixture [name] (path "fixtures" name))
(defn results [name] (path "results" name))

(defn read-edn [p] (edn/read-string (slurp p)))

(defn file-bytes
  "Content of a file as a byte vector (used to prove read-only fixtures are
  never rewritten)."
  [p]
  (vec (java.nio.file.Files/readAllBytes
        (.toPath (io/file p)))))

(defn remove-files! [& paths]
  (doseq [p paths]
    (io/delete-file p true)))
