(ns holon.columns.checkpoint-test
  (:require [clojure.java.io :as io]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.checkpoint :as ck]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]
            [holon.store :as store]
            [holon.store.sqlite :as sqlite]))

(defn- trained-pair []
  (let [r (rng/make-rng 77)
        cols (fn [] (vec (sort (rng/sample-indices r 64 6))))
        basal (fn [] (vec (sort (rng/sample-indices r 64 5))))
        apical (fn [] (vec (sort (rng/sample-indices r 64 5))))
        m0 (tm/pair-memory {:column-count 64 :basal-input-size 64 :apical-input-size 64
                            :cells-per-column 4 :min-threshold 3 :activation-threshold 3
                            :reduced-basal-threshold 3 :sample-size 5
                            :initial-permanence 0.5 :connected-permanence 0.6
                            :permanence-increment 0.1 :permanence-decrement 0.02
                            :seed 11})
        data (vec (for [_ (range 12)] [(cols) (basal) (apical)]))]
    (reduce (fn [m [c b a]] (tm/compute-pair m c b a nil nil true)) m0 data)))

(defn- trained-seq []
  (let [r (rng/make-rng 78)
        pat (fn [] (vec (sort (rng/sample-indices r 64 6))))
        m0 (tm/sequence-memory {:column-count 64 :apical-input-size 64
                                :cells-per-column 4 :min-threshold 3 :activation-threshold 3
                                :reduced-basal-threshold 3 :sample-size 5
                                :initial-permanence 0.5 :connected-permanence 0.6
                                :permanence-increment 0.1 :permanence-decrement 0.02
                                :seed 12})
        seqs (vec (repeatedly 4 #(vec (repeatedly 8 pat))))]
    (reduce (fn [m _]
              (reduce (fn [m seq]
                        (tm/reset (reduce (fn [m p] (tm/compute m p nil nil true)) m seq)))
                      m seqs))
            m0 (range 4))))

(defn- state-summary [m]
  {:active (vec (tm/get-active-cells m))
   :predicted (vec (tm/get-predicted-cells m))
   :next-predicted (vec (tm/get-next-predicted-cells m))
   :seg-count (get-in m [:basal :seg-count])
   :syn-count (get-in m [:basal :syn-count])
   :basal-syn-perm (vec (get-in m [:basal :syn-perm]))
   :apical-syn-perm (vec (get-in m [:apical :syn-perm]))
   :dead (:dead m)})

(defn- check-round-trip [store]
  (let [tm (trained-seq)
        _ (ck/save-tm! store "tm-seq" tm)
        back (ck/load-tm store "tm-seq")
        next-pats (let [r (rng/make-rng 999)]
                    (vec (repeatedly 5 #(vec (sort (rng/sample-indices r 64 6))))))
        continue (fn [m]
                   (reduce (fn [m p] (tm/compute m p nil nil true)) m next-pats))]
    (is (some? back))
    (is (= (state-summary tm) (state-summary back)) "restored state equals the saved state")
    (let [a (continue tm)
          b (continue back)]
      (is (= (state-summary a) (state-summary b)) "restored model continues identically"))))

(deftest round-trip-memory-store
  (check-round-trip (store/memory-store)))

(deftest round-trip-file-store
  (let [path (str (System/getProperty "java.io.tmpdir") "/holon-tm-checkpoint.bin")]
    (io/delete-file path true)
    (try
      (check-round-trip (store/file-store path))
      (finally (io/delete-file path true)
               (io/delete-file (str path ".part") true)))))

(deftest round-trip-sqlite-store
  (let [db (sqlite/open ":memory:")]
    (try
      (check-round-trip (sqlite/sqlite-store db))
      (finally (sqlite/close db)))))

(deftest pair-memory-round-trip
  (let [s (store/memory-store)
        m (trained-pair)
        _ (ck/save-tm! s "tm-pair" m)
        back (ck/load-tm s "tm-pair")]
    (is (= (state-summary m) (state-summary back)))
    (is (= (vec (:apical-potential-overlaps m)) (vec (:apical-potential-overlaps back))))))

(deftest checkpoint-rejects-bad-versions-and-truncated-shapes
  (let [s (store/memory-store)
        m (trained-pair)
        {:keys [meta data]} (ck/encode-tm m)]
    (is (= ck/checkpoint-version (:version meta)))
    (testing "version must be present and supported"
      (is (thrown? Exception (ck/decode-tm (dissoc meta :version) data)))
      (is (thrown? Exception (ck/decode-tm (assoc meta :version 999) data))))
    (testing "missing connection metadata is refused instead of defaulting to zero capacity"
      (is (thrown? Exception (ck/decode-tm (dissoc meta :conn-meta) data)))
      (is (thrown? Exception (ck/decode-tm (update meta :conn-meta dissoc :basal) data)))
      (is (thrown? Exception (ck/decode-tm (assoc-in meta [:conn-meta :basal :seg-cap] 0) data))))
    (testing "inconsistent array lengths are refused"
      (let [arrays (store/decode-arrays data)
            short (assoc arrays :basal-cell-seg-count (double-array 1))]
        (is (thrown? Exception (ck/decode-tm meta (store/encode-arrays short)))))
      (let [arrays (store/decode-arrays data)
            missing (dissoc arrays :basal-syn-perm)]
        (is (thrown? Exception (ck/decode-tm meta (store/encode-arrays missing))))))
    (testing "a bad rng/dead list is refused"
      (is (thrown? Exception (ck/decode-tm (assoc meta :rng []) data)))
      (is (thrown? Exception (ck/decode-tm (assoc meta :dead [999999]) data))))))

(deftest encoded-tm-blob-decodes-generically-and-typed
  (let [m (trained-pair)
        {:keys [meta data]} (ck/encode-tm m)
        doubles (store/decode-arrays data)
        long-keys (into (set (map #(keyword (str "tm-" (name %))) ck/tm-long-keys))
                        (for [side [:basal :apical] k ck/conn-long-keys]
                          (keyword (str (name side) "-" (name k)))))
        typed (store/decode-arrays-typed data long-keys)]
    (is (= (set (keys doubles)) (set (keys typed))))
    (is (every? #(= (mapv double (vec (get typed %))) (vec (get doubles %))) (keys typed)))
    (testing "malformed data is rejected by decode-tm"
      (is (thrown? Exception (ck/decode-tm meta (store/encode-arrays-mixed {:bogus (long-array [1])}))))
      (is (thrown? Exception (ck/decode-tm meta (java.util.Arrays/copyOf ^bytes data 16)))))))
