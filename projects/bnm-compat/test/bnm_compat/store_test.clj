(ns bnm-compat.store-test
  (:require [bnm-compat.compare :as cmp]
            [bnm-compat.sqlite-fixture :as fx]
            [bnm-compat.test-util :as tu]
            [bnm-scenario.interp :as interp]
            [bnm-scenario.synthetic :as synthetic]
            [bnm-scenario.util :as u]
            [bnm.core :as bnm]
            [bnm.store :as bstore]
            [clojure.test :refer [deftest is testing]]))

(def b0 (* 13 217))
(def day0 (* 7 b0))

(defn- day-in [bin offset]
  (u/date-str (+ (* 7 bin) offset)))

(defn- save-log [db s m]
  (fx/clear-log! db)
  [(bnm/save! s m) (fx/writes db)])

(deftest save-what-changed-transitions
  (let [db (fx/open ":memory:")
        s (fx/store db)
        cfg {:restructure-every 4}
        m0 (bnm/create cfg)]
    (try
      (let [[m1 w0] (save-log db s m0)
            [m3 w1] (save-log db s m1)
            m2 (bnm/add-coverage m3 "newsroom" [(day-in b0 0)])
            [m4 w2] (save-log db s m2)
            m5 (bnm/add-coverage m4 "newsroom" [(day-in (inc b0) 0)])
            [m6 w3] (save-log db s m5)]
        (testing "first save writes every part and row"
          (is (= 1 (count w0)))
          (is (= [:header :pending :track :volumes] (:parts (first w0))))
          (is (= ["world"] (:rows (first w0))))
          (is (= [] (:deleted (first w0)))))
        (testing "nothing changed writes only pending"
          (is (= 1 (count w1)))
          (is (= [:pending] (:parts (first w1))))
          (is (= [] (:rows (first w1))))
          (is (= [] (:deleted (first w1)))))
        (testing "buffered events only (no bin closed) also write only pending"
          (is (nil? (:bin m2)))
          (is (= 1 (count w2)))
          (is (= [:pending] (:parts (first w2))))
          (is (= [] (:rows (first w2)))))
        (testing "closing a bin writes every part and node row"
          (is (= b0 (:bin m5)))
          (is (= 1 (count w3)))
          (is (= [:header :pending :track :volumes] (:parts (first w3))))
          (is (= ["world"] (:rows (first w3))))
          (is (= [] (:deleted (first w3)))))
        (testing "reload preserves the saved state"
          (let [back (bnm/load s)]
            (is (= (interp/state-view m6) (interp/state-view back)))
            (is (= b0 (:bin back))))))
      (finally (fx/close db)))))

(deftest track-only-registration-writes-pending-and-track
  (let [db (fx/open ":memory:")
        s (fx/store db)
        cfg {:period-bins 1 :restructure-every 0}
        m0 (bnm/create cfg)
        m1 (-> m0
               (bnm/add-coverage "newsroom" [(day-in b0 0)])
               (bnm/add-coverage "newsroom" [(day-in (inc b0) 0)]))
        m1s (bnm/save! s m1)]
    (try
      (is (= b0 (:bin m1s)))
      (fx/clear-log! db)
      (let [rows [{:node "world" :channel :violence :p-escalate 0.4 :sims 4
                   :p-cal 0.35 :p-hist 0.3 :p-clim 0.2 :stratum :quiet
                   :last 0.0 :low 0.0 :median 0.0 :high 1.0
                   :bin b0 :horizon 1}]
            m2 (bnm/register m1s rows)
            _ (is (not (identical? (:track m1s) (:track m2))))
            m3 (bnm/save! s m2)
            writes (fx/writes db)]
        (is (= 1 (count writes)))
        (is (= [:pending :track] (:parts (first writes))))
        (is (= [] (:rows (first writes))))
        (is (= [] (:deleted (first writes))))
        (testing "further no-change save drops track again"
          (fx/clear-log! db)
          (bnm/save! s m3)
          (is (= [:pending] (:parts (first (fx/writes db)))))))
      (finally (fx/close db)))))

(deftest restructure-inserts-and-deletes-node-rows
  (let [db (fx/open ":memory:")
        s (fx/store db)
        cfg {:forget 0.5
             :restructure-every 0
             :structure-opts {:min-country-volume 1.0
                              :min-dyad-volume 999.0
                              :min-actor-volume 999.0
                              :min-pair-volume 999.0
                              :min-province-volume 999.0
                              :max-dyads 0 :max-actors 0 :max-pairs 0 :max-provinces 0
                              :neighbors 2}}
        m0 (bnm/create cfg)
        date0 (day-in b0 0)
        _ (is (nil? (:bin m0)))]
    (try
      (let [dates-b0 (mapv #(day-in b0 %) (range 7))
            m1 (-> m0
                   (bnm/add-coverage "newsroom" dates-b0)
                   (bnm/add-events "newsroom"
                                   [{:date date0 :a1 "USA" :s1 "GOV" :a2 "FRA" :s2 "MIL"
                                     :type :assault :mode :did :n 5.0}])
                   (bnm/add-coverage "newsroom" [(day-in (inc b0) 0)])
                   (bnm/restructure))
            old-ids (mapv :id (get-in m1 [:structure :nodes]))]
        (is (= b0 (:bin m1)))
        (is (> (count old-ids) 1) "restructure inserts nodes from volumes")
        (is (some #{"USA"} old-ids))
        (fx/clear-log! db)
        (bnm/save! s m1)
        (let [w (first (fx/writes db))]
          (is (= old-ids (:rows w)))
          (is (= [] (:deleted w))))
        (testing "decayed volumes shrink structure; save deletes dropped rows"
          (fx/clear-log! db)
          (let [m2 (-> m1
                       (bnm/add-coverage "newsroom" [(day-in (+ b0 2) 0)])
                       (bnm/add-coverage "newsroom" [(day-in (+ b0 3) 0)])
                       (bnm/add-coverage "newsroom" [(day-in (+ b0 4) 0)])
                       (bnm/restructure))
                new-ids (mapv :id (get-in m2 [:structure :nodes]))]
            (is (= (+ b0 3) (:bin m2)))
            (is (< (count new-ids) (count old-ids)))
            (is (not (some #{"USA"} new-ids)))
            (fx/clear-log! db)
            (bnm/save! s m2)
            (let [w2 (first (fx/writes db))
                  expected-deleted (set (remove (set new-ids) old-ids))]
              (is (= [:header :pending :track :volumes] (:parts w2)))
              (is (= new-ids (:rows w2)))
              (is (= expected-deleted (set (:deleted w2))))
              (is (= (set new-ids) (set (bstore/node-ids s))))))))
      (finally (fx/close db)))))

(deftest sqlite-store-full-synthetic-parity-continuation
  (let [db (fx/open ":memory:")
        s (fx/store db)
        expected (tu/read-edn (tu/fixture "synthetic-parity.edn"))
        actual (interp/run synthetic/scenario s)
        d (cmp/diff expected actual 1e-9)]
    (try
      (is (empty? d)
          (str "SQLite store scenario diffs: " (pr-str (vec (take 8 d)))))
      (is (< (cmp/max-number-diff expected actual) 1e-9))
      (is (= :bnm-compat/v1 (:format (bstore/read-part s :header)))
          "compat header written")
      (finally (fx/close db)))))
