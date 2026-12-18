(ns holon.layout-test
  "Layout invariant: everything under src/holon is the general engine only.
  No source file may require a namespace without a file under src/holon, and
  no source file may mention benchmark, bnm or doom namespaces."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is]]))

(defn- ns->src-path [ns-sym]
  (let [s (str ns-sym)
        path (-> s
                 (str/replace "." "/")
                 (str/replace "-" "_"))]
    (str "src/" path ".clj")))

(defn- ns-form [file]
  (with-open [r (java.io.PushbackReader. (io/reader file))]
    (read {:eof nil} r)))

(defn- required-ns-syms [form]
  (let [clauses (drop-while #(not (and (sequential? %) (= :require (first %)))) form)]
    (when-let [req (first clauses)]
      (keep (fn [spec]
              (cond
                (symbol? spec) spec
                (and (or (vector? spec) (seq? spec)) (symbol? (first spec)))
                (first spec)
                :else nil))
            (rest req)))))

(defn layout-violations
  "All layout violations under `root` (repo root string)."
  [root]
  (let [src-root (io/file root "src" "holon")
        files (->> (file-seq src-root)
                   (filter #(and (.isFile ^java.io.File %)
                                 (str/ends-with? (.getName ^java.io.File %) ".clj")))
                   (sort-by #(.getPath ^java.io.File %)))
        violations (atom [])]
    (doseq [^java.io.File f files]
      (let [rel (subs (.getPath f) (inc (count root)))
            text (slurp f)
            form (try (ns-form f) (catch Exception _ nil))]
        (doseq [sym (when form (required-ns-syms form))
                    :when (str/starts-with? (str sym) "holon.")]
          (let [p (ns->src-path sym)]
            (when-not (.exists (io/file root p))
              (swap! violations conj {:file rel :require sym :path p :kind :missing-src-ns}))))
        (when-let [m (re-find #"(?i)holon\.bench|\bbnm\b|\bdoom\b" text)]
          (swap! violations conj {:file rel :match m :kind :forbidden-mention}))))
    @violations))

(deftest src-is-engine-only
  (is (empty? (layout-violations ".")))
  (let [tmp (str (System/getProperty "java.io.tmpdir") "/holon-layout-test-" (System/nanoTime))
        f (io/file tmp "src/holon/bad.clj")]
    (.mkdirs (.getParentFile f))
    (spit f "(ns holon.bad\n  \"mentions holon.bench and bnm and doom\"\n  (:require [holon.bench.perf :as p] [holon.missing] [clojure.string :as s]))\n")
    (try
      (let [vs (layout-violations tmp)
            kinds (set (map :kind vs))]
        (is (contains? kinds :forbidden-mention))
        (is (contains? kinds :missing-src-ns))
        (is (>= (count vs) 2)))
      (finally
        (doseq [file (reverse (file-seq (io/file tmp)))]
          (.delete ^java.io.File file))))))
