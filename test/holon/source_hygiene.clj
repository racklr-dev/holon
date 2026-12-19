(ns holon.source-hygiene
  "Shared repository hygiene scanner: no duplicate top-level definitions in
  one file. Forward `declare`s and `defmethod` dispatch entries are allowed;
  parked S1b-2 files are excluded until that branch lands. Used by both the
  default test guard (holon.source-hygiene-test) and the opt-in quality gate
  (holon.quality)."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]))

(def definition-heads
  '#{def defn defn- defmacro defonce deftest defmulti defprotocol defrecord
     deftype defstruct})

(def scan-roots
  ["src" "bench/src" "bench/test" "bench/scripts" "test" "demos" "projects"
   "scripts" "quality"])

(def parked-s1b2-files
  #{"bench/src/holon/bench/spatial_e6.clj"
    "bench/test/holon/bench/spatial_e6_test.clj"
    "demos/doom/src/doom/spatial_e6.clj"
    "src/holon/spatial/online.clj"
    "test/holon/spatial_online_test.clj"})

(defn form-def-name [form]
  (when (and (seq? form) (contains? definition-heads (first form)))
    (let [nm (second form)]
      (when (symbol? nm) (str nm)))))

(defn duplicate-defs-in-reader [r]
  (loop [seen {}]
    (let [form (read {:eof ::eof :read-cond :allow} r)]
      (if (= form ::eof)
        (->> seen
             (keep (fn [[nm n]] (when (> (long n) 1) nm)))
             sort
             vec)
        (let [nm (form-def-name form)]
          (recur (if nm (update seen nm (fnil inc 0)) seen)))))))

(defn duplicate-defs-in-string
  "Sorted names defined more than once at top level in `text`."
  [text]
  (with-open [r (java.io.PushbackReader. (java.io.StringReader. text))]
    (duplicate-defs-in-reader r)))

(defn duplicate-defs-in-file
  "Sorted duplicate top-level definition names in file `f`."
  [f]
  ;; Rewrite auto-resolved keywords so the reader can parse every file
  ;; without loading its namespace/aliases; only definition names matter.
  (let [text (-> (slurp f) (str/replace "::" ":"))]
    (duplicate-defs-in-string text)))

(defn clj-files [root]
  (let [f (io/file root)]
    (if (.exists f)
      (->> (file-seq f)
           (filter #(and (.isFile ^java.io.File %)
                         (str/ends-with? (.getName ^java.io.File %) ".clj")))
           (remove (fn [^java.io.File file]
                     (contains? parked-s1b2-files
                                (str/replace (.getPath file) #"^\./" "")))))
      [])))

(defn repo-duplicates
  "Vector of [path duplicate-names] for all scanned repo roots, sorted by path.
  Empty when every file has at most one top-level definition per name."
  []
  (->> scan-roots
       (mapcat clj-files)
       (sort-by (fn [^java.io.File f] (.getPath f)))
       (keep (fn [^java.io.File f]
               (let [dups (duplicate-defs-in-file f)]
                 (when (seq dups)
                   [(.getPath f) dups]))))
       vec))
