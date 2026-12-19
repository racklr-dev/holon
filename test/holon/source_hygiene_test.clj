(ns holon.source-hygiene-test
  "Repository hygiene guard: no duplicate top-level definitions in one file.
  Forward `declare`s and `defmethod` dispatch entries are allowed; parked
  S1b-2 files are excluded until that branch lands."
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.java.io :as io]
            [clojure.string :as str]))

(def ^:private definition-heads
  '#{def defn defn- defmacro defonce deftest defmulti defprotocol defrecord
     deftype defstruct})

(def ^:private scan-roots
  ["src" "bench/src" "bench/test" "bench/scripts" "test" "demos" "projects"
   "scripts" "quality"])

(def ^:private parked-s1b2-files
  #{"bench/src/holon/bench/spatial_e6.clj"
    "bench/test/holon/bench/spatial_e6_test.clj"
    "demos/doom/src/doom/spatial_e6.clj"
    "src/holon/spatial/online.clj"
    "test/holon/spatial_online_test.clj"})

(defn- form-def-name [form]
  (when (and (seq? form) (contains? definition-heads (first form)))
    (let [nm (second form)]
      (when (symbol? nm) (str nm)))))

(defn- duplicate-defs-in-reader [r]
  (loop [seen {}]
    (let [form (read {:eof ::eof :read-cond :allow} r)]
      (if (= form ::eof)
        (->> seen
             (keep (fn [[nm n]] (when (> (long n) 1) nm)))
             sort
             vec)
        (let [nm (form-def-name form)]
          (recur (if nm (update seen nm (fnil inc 0)) seen)))))))

(defn- duplicate-defs-in-file [f]
  ;; Rewrite auto-resolved keywords so the reader can parse every file
  ;; without loading its namespace/aliases; only definition names matter.
  (let [text (-> (slurp f) (str/replace "::" ":"))]
    (with-open [r (java.io.PushbackReader. (java.io.StringReader. text))]
      (duplicate-defs-in-reader r))))

(defn- duplicate-defs-in-string [text]
  (with-open [r (java.io.PushbackReader. (java.io.StringReader. text))]
    (duplicate-defs-in-reader r)))

(defn- clj-files [root]
  (let [f (io/file root)]
    (if (.exists f)
      (->> (file-seq f)
           (filter #(and (.isFile ^java.io.File %)
                         (str/ends-with? (.getName ^java.io.File %) ".clj")))
           (remove (fn [^java.io.File file]
                     (contains? parked-s1b2-files
                                (str/replace (.getPath file) #"^\./" "")))))
      [])))

(defn- repo-duplicates []
  (->> scan-roots
       (mapcat clj-files)
       (sort-by (fn [^java.io.File f] (.getPath f)))
       (keep (fn [^java.io.File f]
               (let [dups (duplicate-defs-in-file f)]
                 (when (seq dups)
                   [(.getPath f) dups]))))
       vec))

(deftest no-duplicate-top-level-definitions
  (let [dups (repo-duplicates)]
    (is (empty? dups)
        (str "duplicate top-level definitions: " (pr-str dups)))))

(deftest duplicate-definition-guard-synthetic-fixtures
  (testing "duplicate defn/def/defmacro/defonce/deftest names are detected"
    (is (= ["foo"] (duplicate-defs-in-string
                    "(defn foo [] 1) (defn- foo [] 2)")))
    (is (= ["bar"] (duplicate-defs-in-string
                    "(def bar 1) (defonce bar 2)")))
    (is (= ["baz"] (duplicate-defs-in-string
                    "(defmacro baz [] 1) (defmacro baz [] 2)")))
    (is (= ["t"] (duplicate-defs-in-string
                  "(deftest t (is true)) (deftest t (is true))"))))
  (testing "metadata and docstrings do not hide a duplicate name"
    (is (= ["qux"] (duplicate-defs-in-string
                    "(defn ^:private qux [] 1) (defn qux \"doc\" [] 2)"))))
  (testing "declare and defmethod are not definitions"
    (is (empty? (duplicate-defs-in-string
                 "(declare foo) (defn foo [] 1)")))
    (is (empty? (duplicate-defs-in-string
                 "(defmethod foo :a [x] x) (defmethod foo :b [x] x)"))))
  (testing "distinct names are clean"
    (is (empty? (duplicate-defs-in-string
                 "(def a 1) (defn b [] 2) (defmacro c [] 3)")))))
