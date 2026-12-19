(ns holon.source-hygiene-test
  "Repository hygiene guard: no duplicate top-level definitions in one file.
  Forward `declare`s and `defmethod` dispatch entries are allowed; parked
  S1b-2 files are excluded until that branch lands."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.source-hygiene :as hygiene]))

(defn- duplicate-defs-in-string [text]
  (hygiene/duplicate-defs-in-string text))

(deftest no-duplicate-top-level-definitions
  (let [dups (hygiene/repo-duplicates)]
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
