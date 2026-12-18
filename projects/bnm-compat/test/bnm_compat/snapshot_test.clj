(ns bnm-compat.snapshot-test
  (:require [bnm-compat.adapter :as adapter]
            [bnm-compat.compare :as cmp]
            [bnm-compat.outlook :as outlook]
            [bnm-compat.sqlite-fixture :as fx]
            [bnm-compat.store :as store]
            [bnm-compat.test-util :as tu]
            [bnm-scenario.interp :as interp]
            [bnm.core :as bnm]
            [bnm.store :as bstore]
            [clojure.test :refer [deftest is testing]]))

(defn- copy-store!
  "Copy the bnm file-store parts and rows into a fixture SQLite store via
  bnm.store/write!, as newsroom's seed! does."
  [from to]
  (let [parts (into {} (keep (fn [p]
                               (when-some [v (bstore/read-part from p)]
                                 [p v])))
                      [:header :volumes :pending :track])
        rows (bstore/read-nodes from nil)]
    (bstore/write! to parts rows [])
    {:parts parts :rows rows}))

(defn- forecast-samples [w opts]
  (let [fc (outlook/run-forecast w (assoc opts :samples? true))]
    (into {}
          (for [id (keys fc)
                :let [sm (get-in fc [id :samples])]]
            [id (into {}
                      (for [c (range (count adapter/channels))
                            :let [ch (nth adapter/channels c)
                                  ^doubles arr (nth sm c)]]
                        [ch (vec (for [k (range (alength arr))]
                                   (aget arr k)))]))]))))

(defn- assert-samples [expected actual tol]
  (let [d (cmp/diff expected actual tol)]
    (is (empty? d)
        (str "sample diffs: " (pr-str (vec (take 6 d)))))
    (is (< (cmp/max-number-diff expected actual) tol))
    (is (= (set (keys expected)) (set (keys actual))))
    (doseq [id (keys expected)]
      (is (= (set (keys (get expected id)))
             (set (keys (get actual id))))))))

(defn- assert-deep-snapshot [expected w]
  (let [d (cmp/diff expected (interp/model-snapshot w) 1e-12)]
    (is (empty? d)
        (str "deep snapshot diffs: " (pr-str (vec (take 8 d)))))))

(deftest legacy-snapshot-load-parity
  (let [fixture (tu/fixture "synthetic-seed.bnm")
        expected (tu/read-edn (tu/fixture "synthetic-seed-expected.edn"))
        hash0 (tu/file-bytes fixture)
        fs (bstore/file-store fixture)
        w (bnm/load fs)]
    (is (some? w))
    (is (= (:snapshot-bin expected) (:bin w)))
    (is (true? (get-in w [:saved :legacy?]))
        "legacy load is marked for first-save rewrite")
    (assert-deep-snapshot (:snapshot expected) w)
    (testing "forecast samples are sample-level exact for the same horizon/sims/seed"
      (assert-samples (:forecast-samples expected)
                      (forecast-samples w (:forecast-opts expected))
                      1e-12))
    (testing "outlook rows, record and drivers match bnm.core"
      (is (empty? (cmp/diff (:outlook expected)
                            (bnm/outlook w (:outlook-opts expected))
                            1e-9)))
      (is (empty? (cmp/diff (:record expected) (bnm/record w) 1e-9)))
      (doseq [[id ch n] (:driver-queries expected)]
        (is (empty? (cmp/diff (get-in expected [:drivers [id ch n]])
                              (bnm/drivers fs id ch :n n)
                              1e-9)))))
    (testing "continuation after legacy load matches bnm.core"
      (let [cont (interp/run {:name "snapshot-continuation"
                              :ops (:continuation-ops expected)}
                             fs)
            d (cmp/diff (:continuation expected) cont 1e-9)]
        (is (empty? d)
            (str "continuation diffs: " (pr-str (vec (take 8 d)))))))
    (is (= hash0 (tu/file-bytes fixture))
        "the bnm fixture file is never written")))

(deftest legacy-sqlite-import-save-what-changed-and-drivers-subsets
  (let [fixture (tu/fixture "synthetic-seed.bnm")
        expected (tu/read-edn (tu/fixture "synthetic-seed-expected.edn"))
        hash0 (tu/file-bytes fixture)
        fs (bstore/file-store fixture)
        db (fx/open ":memory:")
        s (fx/store db)]
    (try
      (copy-store! fs s)
      (testing "drivers reads only target and source rows from a legacy snapshot"
        (fx/clear-log! db)
        (let [[id ch n] (first (:driver-queries expected))
              rows (bnm/drivers s id ch :n n)
              calls (fx/read-nodes-calls db)]
          (is (empty? (cmp/diff (get-in expected [:drivers [id ch n]]) rows 1e-9)))
          (is (seq calls))
          (is (every? #(some? (:ids %)) calls) "no full-table read")
          (is (< (reduce + (map (comp count :ids) calls))
                 (count (get-in expected [:snapshot :structure :nodes])))
              "fewer node rows read than the whole model")
          (is (empty? (fx/writes db)) "drivers never writes")))
      (testing "transparent legacy load then saves rewrite compat and then only pending"
        (fx/clear-log! db)
        (let [w (bnm/load s)]
          (is (true? (get-in w [:saved :legacy?])))
          (let [w2 (bnm/save! s w)
                writes (fx/writes db)]
            (is (= 1 (count writes)))
            (is (= [:header :pending :track :volumes] (:parts (first writes))))
            (is (= (mapv :id (get-in expected [:snapshot :structure :nodes]))
                   (:rows (first writes))))
            (is (= [] (:deleted (first writes))))
            (is (= store/compat-format (:format (bstore/read-part s :header))))
            (is (nil? (get-in w2 [:saved :legacy?])))
            (fx/clear-log! db)
            (let [w3 (bnm/save! s w2)
                  writes2 (fx/writes db)]
              (is (= 1 (count writes2)))
              (is (= [:pending] (:parts (first writes2)))
                  "nothing changed: only pending part written, no rows/track")
              (is (= [] (:rows (first writes2))))
              (is (= [] (:deleted (first writes2))))
              (testing "compat reload preserves deep model and outlook"
                (let [back (bnm/load s)]
                  (assert-deep-snapshot (:snapshot expected) back)
                  (is (empty? (cmp/diff (:outlook expected)
                                        (bnm/outlook back (:outlook-opts expected))
                                        1e-9)))))))))
      (testing "explicit import! converts a legacy file store into a compat store"
        (let [db2 (fx/open ":memory:")
              s2 (fx/store db2)]
          (try
            (fx/clear-log! db2)
            (let [w (store/import! fs s2)]
              (is (some? w))
              (is (= 1 (count (fx/writes db2))))
              (is (= [:header :pending :track :volumes]
                     (:parts (first (fx/writes db2)))))
              (is (= store/compat-format (:format (bstore/read-part s2 :header))))
              (let [back (bnm/load s2)]
                (assert-deep-snapshot (:snapshot expected) back)
                (assert-samples (:forecast-samples expected)
                                (forecast-samples back (:forecast-opts expected))
                                1e-12))
              (testing "compat drivers reads only target and sources"
                (fx/clear-log! db2)
                (let [[id ch n] (second (:driver-queries expected))]
                  (bnm/drivers s2 id ch :n n)
                  (let [calls (fx/read-nodes-calls db2)]
                    (is (seq calls))
                    (is (every? #(some? (:ids %)) calls))
                    (is (< (reduce + (map (comp count :ids) calls))
                           (count (get-in expected [:snapshot :structure :nodes]))))))))
            (finally (fx/close db2)))))
      (testing "continuation through SQLite legacy load matches bnm.core"
        (let [db3 (fx/open ":memory:")
              s3 (fx/store db3)]
          (try
            (copy-store! fs s3)
            (let [cont (interp/run {:name "snapshot-continuation"
                                    :ops (:continuation-ops expected)}
                                   s3)]
              (is (empty? (cmp/diff (:continuation expected) cont 1e-9))))
            (finally (fx/close db3)))))
      (is (= hash0 (tu/file-bytes fixture)) "never writes the bnm file store")
      (finally (fx/close db)))))
