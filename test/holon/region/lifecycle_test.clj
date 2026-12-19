(ns holon.region.lifecycle-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.lifecycle :as life]
            [holon.region.state :as st]
            [holon.region.ids :as ids]
            [holon.region.affinity :as aff]
            [holon.region.schema :as schema]
            [holon.region.decision :as decision]
            [holon.region.belief :as belief]
            [holon.region.codespace :as cs]
            [holon.region.checkpoint :as cp]
            [holon.spatial :as spatial]
            [holon.bench.s1c-c0-fixtures :as fx]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-9))
(defn- approx-tol [a b tol] (< (Math/abs (- (double a) (double b))) (double tol)))
(defn- error-of [f] (try (f) nil (catch Throwable e (or (:error (ex-data e)) (ex-message e)))))
(defn- enc [s] (cp/encode (cp/checkpoint s)))
(defn- members [s] (into {} (for [[rid r] (:regions s)] [rid (set (:members r))])))
(defn- tx-entries [s t] (filterv #(= t (long (:tx-id %))) (:ledger s)))
(defn- placement-entries [s] (filterv #(= :placement (:kind %)) (:ledger s)))
(defn- slot-retire-entries [s] (filterv #(= :slot-retire (:kind %)) (:ledger s)))
(defn- sorted-nums [xs] (vec (sort xs)))
(defn- col-set [a b] (set (map fx/col (range a b))))

(deftest geometry-raw-cells-neighbors-and-placement-candidate
  (is (= [1.0 0.0 0.0] (life/normalize3 [0.0 0.0 0.0])))
  (let [[x y z] (life/normalize3 [3.0 4.0 0.0])]
    (is (approx= 0.6 x)) (is (approx= 0.8 y)) (is (approx= 0.0 z)))
  (is (= 5593470737194156032 (life/raw-cell [1.0 0.0 0.0])))
  (is (= -6368089873101881344 (life/raw-cell [0.0 1.0 0.0])))
  (is (= 279223176896970752 (life/raw-cell [0.0 0.0 1.0])))
  (is (= -5179139571476070400 (life/raw-cell [0.0 0.0 -1.0])))
  (is (= 5593470737194156032 (life/nearest-free-cell 5593470737194156032 #{})))
  (is (= 5575456338684674048
         (life/nearest-free-cell 5593470737194156032 #{5593470737194156032})))
  (testing "centroid candidate exact cell and frozen geometry"
    (let [u0 [1.0 0.0 0.0]
          u1 (life/normalize3 [0.9 0.2 0.0])
          u2 (life/normalize3 [0.9 0.0 0.2])
          u3 (life/normalize3 [0.9 0.1 0.1])
          cols {:col:0 {:id :col:0 :position u0}
                :col:1 {:id :col:1 :position u1}
                :col:2 {:id :col:2 :position u2}
                :col:3 {:id :col:3 :position u3}}
          members [:col:0 :col:1 :col:2 :col:3]
          cand (life/placement-candidate members cols {})
          s (reduce (fn [acc u] (mapv + acc u)) [0.0 0.0 0.0] [u0 u1 u2 u3])
          norm (Math/sqrt (reduce + 0.0 (map #(* % %) s)))
          unit (mapv #(/ (double %) norm) s)
          mean-cos (/ (reduce + 0.0 (for [u [u0 u1 u2 u3]]
                                      (reduce + 0.0 (map * u unit))))
                      4.0)]
      (is (= 5701557128251047936 cand))
      (is (approx= 5701557128251047936 (life/raw-cell unit)))
      (is (approx-tol (first unit) 0.993195662944 1e-9))
      (is (approx-tol (second unit) 0.082347966306 1e-9))
      (is (approx-tol (nth unit 2) 0.082347966306 1e-9))
      (is (approx-tol mean-cos 0.991811736420 1e-9))))
  (testing "dispersed medoid exact cell"
    (let [cols {:col:0 {:id :col:0 :position [1.0 0.0 0.0]}
                :col:1 {:id :col:1 :position [-1.0 0.0 0.0]}
                :col:2 {:id :col:2 :position [0.0 1.0 0.0]}
                :col:3 {:id :col:3 :position [0.0 -1.0 0.0]}}
          affs {[:col:0 :col:1] 0.5 [:col:0 :col:2] 0.4 [:col:0 :col:3] 0.3
                [:col:1 :col:2] 0.2 [:col:1 :col:3] 0.1 [:col:2 :col:3] 0.1}]
      (is (= 5593470737194156032
             (life/placement-candidate [:col:0 :col:1 :col:2 :col:3] cols affs))))))

(deftest seed301-302-region-birth-and-interrupt
  (testing "seed301 basic birth at event50 exact members/counters/hash"
    (let [s (:state (fx/life-birth-basic))
          r (get-in s [:regions :region:0])]
      (is (= #{:region:0} (set (keys (:regions s)))))
      (is (= (col-set 0 4) (set (:members r))))
      (is (= [:col:0 :col:1 :col:2 :col:3] (:members r)))
      (is (= 50 (:birth-event r)))
      (is (= 0 (:meta-slot r)))
      (is (= 8 (count (:columns s))))
      (is (= 1 (:region-map-epoch s) (:output-epoch s)))
      (is (approx= 0.856942007385
                   (aff/mean-active-affinity (:affinity s) (:members r) 50)))
      (is (= (schema/decision-schema-hash) (get-in r [:schema-hashes :decision])))
      (is (= (schema/lattice-schema-hash {}) (get-in r [:schema-hashes :lattice])))
      (is (= :region:0 (:region-id (get-in s [:columns :col:0]))))))
  (testing "seed302 interrupt at17/18 resets birth counter, no region through100"
    (let [s0 (st/make-state {:seed 302 :initial-columns (fx/cols 8)
                             :initial-edges (fx/complete-edges (mapv fx/col (range 4)) 0.305 true)})
          states (vec (reductions st/commit s0 (repeat 100 {})))
          s17 (nth states 17) s18 (nth states 18) s100 (nth states 100)
          pair (aff/canonical-pair (fx/col 0) (fx/col 1))]
      (is (approx= 0.300156429754 (aff/effective-a (aff/edge (:affinity s17) (fx/col 0) (fx/col 1)) 17)))
      (is (approx= 0.299856273324 (aff/effective-a (aff/edge (:affinity s18) (fx/col 0) (fx/col 1)) 18)))
      (is (> (aff/effective-a (aff/edge (:affinity s17) (fx/col 0) (fx/col 1)) 17) 0.30))
      (is (< (aff/effective-a (aff/edge (:affinity s18) (fx/col 0) (fx/col 1)) 18) 0.30))
      (is (= 17 (get (:birth-counters s17) (ids/sorted-ids (mapv fx/col (range 4))))))
      (is (empty? (:regions s18)))
      (is (not (contains? (:birth-counters s18) (ids/sorted-ids (mapv fx/col (range 4))))))
      (is (empty? (:regions s100)))
      (is (= 8 (count (:columns s100))))
      (is (= 0 (:region-map-epoch s100) (:output-epoch s100)))
      (is (= pair (aff/canonical-pair (fx/col 0) (fx/col 1)))))))

(deftest seed303-split-basic-exact-transfer-and-protection
  (let [{:keys [s0 s99 s100 s120 head-a]} (fx/life-split-basic)
        r0 (get-in s100 [:regions :region:0])
        r1 (get-in s100 [:regions :region:1])
        cs (:codespace s100)]
    (testing "pre-split state at t=99 is intact, patience completes at event100"
      (is (= #{:region:0} (set (keys (:regions s99)))))
      (is (= (col-set 0 8) (set (get-in s99 [:regions :region:0 :members]))))
      (is (= {:ch-a [1] :ch-b [2] :ch-c [3]}
             (get-in s99 [:regions :region:0 :channel-slots])))
      (is (= 0 (:meta-slot (get-in s99 [:regions :region:0]))))
      (is (= 0 (:region-map-epoch s99) (:output-epoch s99)))
      (is (empty? (:ledger s99)))
      (is (= 1 (get-in s99 [:ids :next-region])))
      (is (= 8 (get-in s99 [:ids :next-col]))))
    (is (= #{:region:0 :region:1} (set (keys (:regions s100)))))
    (is (= (col-set 0 4) (set (:members r0))))
    (is (= (col-set 4 8) (set (:members r1))))
    (is (= :region:0 (:parent-region-id r1)))
    (is (nil? (:parent-region-id r0)))
    (testing "survivor exclusive channel keeps state/slot; sibling exclusive gets exact copy/new slot"
      (is (= #{:ch-a :ch-c} (set (keys (:channels r0)))))
      (is (= #{:ch-b :ch-c} (set (keys (:channels r1)))))
      (is (= 3 (:successes (get-in r0 [:channels :ch-a]))))
      (is (= 1 (:failures (get-in r0 [:channels :ch-a]))))
      (is (= 4 (:successes (get-in r0 [:channels :ch-c]))))
      (is (= 2 (:failures (get-in r0 [:channels :ch-c]))))
      (is (= [1] (get-in r0 [:channel-slots :ch-a])))
      (is (= [3] (get-in r0 [:channel-slots :ch-c])))
      (is (= 0 (:meta-slot r0)))
      (is (= 2 (:successes (get-in r1 [:channels :ch-b]))))
      (is (= 5 (:failures (get-in r1 [:channels :ch-b]))))
      (is (= 0 (:successes (get-in r1 [:channels :ch-c]))))
      (is (= 0 (:failures (get-in r1 [:channels :ch-c]))))
      (is (true? (get-in r1 [:channels :ch-c :partial-channel-split])))
      (is (not (get-in r1 [:channels :ch-b :partial-channel-split])))
      (is (= [5] (get-in r1 [:channel-slots :ch-b])))
      (is (= [6] (get-in r1 [:channel-slots :ch-c])))
      (is (= 4 (:meta-slot r1))))
    (testing "decision heads survive/fresh and schema hashes are real"
      (is (= head-a (:decision-head r0)))
      (is (= schema/decision-schema (get-in r1 [:decision-head :schema])))
      (is (= [0.0 0.0] (get-in r1 [:decision-head :option-values])))
      (is (= 0 (get-in r1 [:decision-head :visits])))
      (is (= (schema/decision-schema-hash) (get-in r0 [:schema-hashes :decision])))
      (is (= (schema/decision-schema-hash) (get-in r1 [:schema-hashes :decision])))
      (is (= (schema/lattice-schema-hash (:channels r0))
             (get-in r0 [:schema-hashes :lattice])))
      (is (= (schema/lattice-schema-hash (:channels r1))
             (get-in r1 [:schema-hashes :lattice]))))
    (testing "codespace allocation order and tombstone of old exclusive slot"
      (is (= [false false true false false false false]
             (mapv #(boolean (get-in cs [:slots % :tombstoned?])) (range 7))))
      (is (= 7 (count (:slots cs))))
      (is (= 4 (get-in cs [:owners (cs/request-key :meta :region:1 nil 0)])))
      (is (= 5 (get-in cs [:owners (cs/request-key :channel :region:1 :ch-b 0)])))
      (is (= 6 (get-in cs [:owners (cs/request-key :channel :region:1 :ch-c 0)])))
      (is (nil? (get-in cs [:owners (cs/request-key :channel :region:0 :ch-b 0)]))))
  (testing "epochs, archived parent snapshot, remap and no later transitions"
    (is (= 1 (:region-map-epoch s100) (:output-epoch s100)))
    (is (= 1 (count (:archived-snapshots s100))))
    (is (= :split (:kind (first (:archived-snapshots s100)))))
    (is (= :region:0 (:region-id (first (:archived-snapshots s100)))))
    (is (= 100 (:epoch (first (:archived-snapshots s100)))))
    (is (= (col-set 0 8) (set (get-in (first (:archived-snapshots s100)) [:snapshot :members]))))
    (is (seq (filter #(= :split (:kind %)) (tx-entries s100 100))))
    (is (seq (filter #(= :slot-retire (:kind %)) (tx-entries s100 100))))
    (is (some #(and (= :slot-retire (:kind %))
                    (= 2 (get-in % [:from :slot])))
              (tx-entries s100 100)))
    (is (some #(and (= :slot-alloc (:kind %))
                    (= :region:1 (get-in % [:to :region-id]))
                    (= 5 (get-in % [:to :slot])))
              (tx-entries s100 100)))
    (is (some #(and (= :slot-alloc (:kind %))
                    (= :region:1 (get-in % [:to :region-id]))
                    (= :ch-c (get-in % [:to :channel-id]))
                    (= 6 (get-in % [:to :slot]))
                    (= :fresh (get-in % [:state-transfer :mode])))
              (tx-entries s100 100)))
    (is (seq (:remap-ledger s100)))
    (is (= (set (keys (:regions s100))) (set (keys (:regions s120)))))
    (is (= (members s100) (members s120)))
    (is (= (get-in s100 [:regions :region:0 :channels])
           (get-in s120 [:regions :region:0 :channels])))
    (is (= (get-in s100 [:regions :region:1 :channels])
           (get-in s120 [:regions :region:1 :channels])))
    (is (= 1 (:region-map-epoch s120) (:output-epoch s120)))
    (is (empty? (filter #(> (long (:tx-id % 0)) 100) (:ledger s120))))
    (is (= (enc (:s100 (fx/life-split-basic))) (enc s100))))))

(deftest seed304-split-k3-canonical-tie-order
  (let [s (:state (fx/life-split-k3))
        ms (members s)]
    (is (= #{:region:0 :region:1 :region:2} (set (keys ms))))
    (is (= (col-set 0 4) (get ms :region:0)))
    (is (= (col-set 8 12) (get ms :region:1)))
    (is (= (col-set 4 8) (get ms :region:2)))
    (is (= 12 (count (:columns s))))
    (is (= 12 (count (apply concat (vals ms)))))
    (is (= 0 (get-in s [:regions :region:0 :meta-slot])))
    (is (= 1 (get-in s [:regions :region:1 :meta-slot])))
    (is (= 2 (get-in s [:regions :region:2 :meta-slot])))
    (is (= 1 (:region-map-epoch s) (:output-epoch s)))
    (is (= 1 (count (:archived-snapshots s))))
    (is (seq (filter #(and (= :split (:kind %)) (= :region:0 (get-in % [:from :region-id])))
                     (tx-entries s 100))))
    (is (= 2 (count (filter #(= :split (:kind %)) (:ledger s)))))
    (is (empty? (filter #(= :death (:kind %)) (:ledger s))))
    (is (empty? (filter #(> (long (:tx-id % 0)) 100) (:ledger s))))
    (is (= 3 (get-in s [:ids :next-region])))))

(deftest seed305-split-ineligible-small
  (let [s (:state (fx/life-split-ineligible-small))]
    (is (= #{:region:0} (set (keys (:regions s)))))
    (is (= (col-set 0 8) (set (get-in s [:regions :region:0 :members]))))
    (is (= 8 (count (:columns s))))
    (is (empty? (:archived-snapshots s)))
    (is (empty? (:ledger s)))
    (is (= 0 (:region-map-epoch s) (:output-epoch s)))
    (is (= 1 (get-in s [:ids :next-region])))))

(deftest seed306-merge-basic-transfer-incompatible-and-tombstones
  (let [{:keys [s0 s99 s100 s120 head-a head-b mismatched-head]} (fx/life-merge-basic)
        r0 (get-in s100 [:regions :region:0])
        cs (:codespace s100)
        tx100 (tx-entries s100 100)
        shared (get-in r0 [:channels :ch-shared])]
    (testing "at t=99 no merge yet; exact merge at100"
      (is (= #{:region:0 :region:1} (set (keys (:regions s99)))))
      (is (= (col-set 0 4) (set (get-in s99 [:regions :region:0 :members]))))
      (is (= (col-set 4 8) (set (get-in s99 [:regions :region:1 :members]))))
      (is (= 0 (:region-map-epoch s99) (:output-epoch s99))))
    (is (= #{:region:0} (set (keys (:regions s100)))))
    (is (= (col-set 0 8) (set (:members r0))))
    (is (true? (get-in s100 [:archived-regions :region:1 :archived?])))
    (is (= :region:0 (get-in s100 [:consumer-remap :region:1])))
    (is (= 8.0 (:sum-counts shared)))
    (is (= 6.0 (:exposure shared)))
    (is (= (schema/decision-schema-hash) (get-in r0 [:schema-hashes :decision])))
    (is (= (schema/lattice-schema-hash (:channels r0)) (get-in r0 [:schema-hashes :lattice])))
    (is (approx= (/ 9.0 7.0)
                 (/ (+ (double (:sum-counts shared)) 1.0)
                    (+ (double (:exposure shared)) 1.0))))
    (is (approx= (/ 72.0 49.0)
                 (+ (/ 9.0 7.0) (/ (/ 9.0 7.0) 7.0))))
    (testing "matching decision heads combine weighted by visits"
      (let [h (:decision-head r0)]
        (is (= 40 (:visits h)))
        (is (approx= 0.25 (first (:option-values h))))
        (is (approx= 0.75 (second (:option-values h)))))
      (is (= head-a (get-in s0 [:regions :region:0 :decision-head])))
      (is (= head-b (get-in s0 [:regions :region:1 :decision-head]))))
    (testing "incompatible channel retained/archived; retired slots tombstoned"
      (is (= 4 (get-in r0 [:channels :ch-incompat :K])))
      (is (true? (get-in s100 [:archived-channels [:region:1 :ch-incompat] :archived?])))
      (is (true? (get-in s100 [:archived-channels [:region:1 :ch-shared] :archived?])))
      (is (= {:ch-shared [1] :ch-incompat [2]}
             (get-in s100 [:regions :region:0 :channel-slots])))
      (is (every? #(true? (get-in cs [:slots % :tombstoned?])) [3 4 5]))
      (is (every? #(not (get-in cs [:slots % :tombstoned?])) [0 1 2]))
      (is (= #{0 1 2} (set (vals (:owners cs)))))
      (is (= #{(cs/request-key :meta (fx/reg 0) nil 0)
               (cs/request-key :channel (fx/reg 0) :ch-shared 0)
               (cs/request-key :channel (fx/reg 0) :ch-incompat 0)}
             (set (keys (:owners cs)))))
      (is (= #{3 4 5}
             (set (keep #(get-in % [:from :slot]) tx100))))
      (is (= 3 (count (filter #(= :slot-retire (:kind %)) tx100)))))
    (is (some #(and (= :merge (:kind %))
                    (= :ch-shared (get-in % [:from :channel-id]))
                    (= :combine (get-in % [:state-transfer :mode])))
              tx100))
    (is (some #(and (= :merge (:kind %))
                    (= :ch-incompat (get-in % [:from :channel-id]))
                    (true? (get-in % [:state-transfer :summary :incompatible_state_retained])))
              tx100))
    (is (= 1 (:region-map-epoch s100) (:output-epoch s100)))
    (is (contains? (get-in s100 [:ids :tombstones :regions]) :region:1))
    (is (empty? (filter #(> (long (:tx-id % 0)) 100) (:ledger s120))))
    (is (= (set (keys (:regions s100))) (set (keys (:regions s120)))))
    (is (= (members s100) (members s120)))
    (testing "mismatched decision schema merge retains survivor, archives retired"
      (let [sbad (:state mismatched-head)
            rbad (get-in sbad [:regions :region:0])
            led (tx-entries sbad 1)]
        (is (= #{:region:0} (set (keys (:regions sbad)))))
        (is (= (:head-bad-a mismatched-head) (:decision-head rbad)))
        (is (= (decision/archive-head (:head-bad-b mismatched-head))
               (get-in sbad [:archived-regions :region:1 :decision-head])))
        (is (true? (get-in sbad [:archived-regions :region:1
                                 :decision-head :archived?])))
        (is (true? (get-in sbad [:archived-regions :region:1 :archived?])))
        (is (some #(and (= :merge (:kind %))
                        (= :decision-head (get-in % [:from :channel-id]))
                        (true? (get-in % [:state-transfer :summary :incompatible_state_retained])))
                  led))
        (is (= (schema/digest (:schema (:head-bad-a mismatched-head)))
               (get-in rbad [:schema-hashes :decision])))
        (is (= #{3 4 5}
               (set (keep #(get-in % [:from :slot]) (slot-retire-entries sbad)))))))))

(deftest seed307-merge-transitive-same-event-inheritance
  (let [s (:state (fx/life-merge-transitive))
        ms (members s)
        merge-tx (filter #(= :merge (:kind %)) (:ledger s))]
    (is (= #{:region:0} (set (keys ms))))
    (is (= (col-set 0 12) (get ms :region:0)))
    (is (= 12 (count (:columns s))))
    (is (= #{:region:1 :region:2}
           (set (get-in s [:ids :tombstones :regions]))))
    (is (true? (get-in s [:archived-regions :region:1 :archived?])))
    (is (true? (get-in s [:archived-regions :region:2 :archived?])))
    (is (= :region:0 (:region-id (get-in s [:columns :col:4]))))
    (is (= :region:0 (:region-id (get-in s [:columns :col:8]))))
    (is (= :region:0 (get-in s [:consumer-remap :region:1])))
    (is (= :region:0 (get-in s [:consumer-remap :region:2])))
    (is (seq merge-tx))
    (is (every? #(= 100 (long (:tx-id % 0))) merge-tx))
    (is (empty? (filter #(> (long (:tx-id % 0)) 100) (:ledger s))))
    (is (= 1 (:region-map-epoch s) (:output-epoch s)))
    (is (approx= 0.724558275967 (* 0.8 (Math/pow 0.999 99))))
    (is (approx= 0.633988491471 (* 0.7 (Math/pow 0.999 99))))
    (is (approx= 0.543418706975 (* 0.6 (Math/pow 0.999 99))))
    (is (approx= 0.588703599223
                 (/ (+ (* 0.7 (Math/pow 0.999 99))
                       (* 0.6 (Math/pow 0.999 99))) 2.0)))
    (let [ids-order (vec (distinct (keep #(get-in % [:from :region-id])
                                         (filter #(= :merge (:kind %)) (:remap-ledger s)))))
          r1-idx (first (keep-indexed (fn [i rid] (when (= rid :region:1) i)) ids-order))
          r2-idx (first (keep-indexed (fn [i rid] (when (= rid :region:2) i)) ids-order))]
      (is (some? r1-idx))
      (is (some? r2-idx))
      (is (< r1-idx r2-idx)))))

(deftest seed308-merge-ineligible
  (let [s (:state (fx/life-merge-ineligible))]
    (is (= #{:region:0 :region:1} (set (keys (:regions s)))))
    (is (= (col-set 0 4) (set (get-in s [:regions :region:0 :members]))))
    (is (= (col-set 4 8) (set (get-in s [:regions :region:1 :members]))))
    (is (= 8 (count (:columns s))))
    (is (empty? (:ledger s)))
    (is (= 0 (:region-map-epoch s) (:output-epoch s)))
    (let [e (aff/edge (:affinity s) (fx/col 0) (fx/col 4))]
      (is (approx= 0.292911661774 (aff/effective-a e 150)))
      (is (< (aff/effective-a e 150) 0.35)))))

(deftest seed309-death-order-archives-no-auto-kill-and-phantom-members
  (let [{:keys [state empty-state]} (fx/life-death)
        tx200 (tx-entries state 200)
        cols-tomb (get-in state [:ids :tombstones :columns])
        regs-tomb (get-in state [:ids :tombstones :regions])]
    (testing "columns die before region at event200, archived, tombstoned"
      (is (empty? (:columns state)))
      (is (empty? (:regions state)))
      (is (= #{:col:0 :col:1 :col:2 :col:3} cols-tomb))
      (is (= #{:region:0} regs-tomb))
      (is (= 4 (get-in state [:ids :next-col])))
      (is (= 1 (get-in state [:ids :next-region])))
      (is (= :col:4 (first (ids/allocate-col (:ids state)))))
      (is (= :region:1 (first (ids/allocate-region (:ids state)))))
      (let [deaths (filterv #(= :death (:kind %)) tx200)
            col-deaths (filterv #(contains? (:from %) :column-id) deaths)
            reg-deaths (filterv #(and (contains? (:from %) :region-id) (not (contains? (:from %) :column-id))) deaths)]
        (is (= [:col:0 :col:1 :col:2 :col:3]
               (mapv #(get-in % [:from :column-id]) col-deaths)))
        (is (every? #(= :region:0 (get-in % [:from :region-id])) col-deaths))
        (is (= [:region:0] (mapv #(get-in % [:from :region-id]) reg-deaths)))
        (is (= 5 (count deaths))))
      (is (every? #(= 200 (long (:tx-id % 0))) tx200))
      (is (empty? (filter #(< (long (:tx-id % 0)) 200) (:ledger state))))
      (is (every? #(true? (get-in state [:archived-regions [:column %] :archived?]))
                  [:col:0 :col:1 :col:2 :col:3]))
      (is (true? (get-in state [:archived-regions :region:0 :archived?])))
      (is (every? #(true? (get-in state [:codespace :slots % :tombstoned?])) [0 1]))
      (is (empty? (:owners (:codespace state)))))
    (testing "309b empty region dies event1 and tombstones slot"
      (is (empty? (:regions empty-state)))
      (is (empty? (:columns empty-state)))
      (is (contains? (get-in empty-state [:ids :tombstones :regions]) :region:0))
      (is (every? #(true? (get-in empty-state [:codespace :slots % :tombstoned?])) [0]))
      (is (= 1 (:region-map-epoch empty-state) (:output-epoch empty-state)))
      (is (some #(and (= :death (:kind %))
                      (= :region:0 (get-in % [:from :region-id])))
                (:ledger empty-state))))
    (testing "region death leaves active ungrouped columns alive"
      (let [s0 (st/make-state {:seed 309
                               :initial-columns [{:id (fx/col 0) :atom :a0}
                                                 {:id (fx/col 1) :atom :a1}]
                               :initial-regions [{:id (fx/reg 0) :members []}]})
            s1 (st/commit s0 {:observations [{:entity-id (fx/col 0) :features [0]}]})]
        (is (empty? (:regions s1)))
        (is (contains? (:columns s1) (fx/col 0)))
        (is (:active? (get-in s1 [:columns (fx/col 0)])))
        (is (nil? (:region-id (get-in s1 [:columns (fx/col 0)]))))
        (is (contains? (:columns s1) (fx/col 1)))))
    (testing "dead column is removed cleanly from region members (no nil)"
      (let [s0 (st/make-state {:seed 309
                               :initial-columns [{:id (fx/col 0) :atom :a0
                                                  :inactivity-count 199}
                                                 {:id (fx/col 1) :atom :a1}]
                               :initial-regions [{:id (fx/reg 0)
                                                  :members [(fx/col 0) (fx/col 1)]}]})
            s1 (st/commit s0 {})]
        (is (contains? (:regions s1) (fx/reg 0)))
        (is (= [(fx/col 1)] (get-in s1 [:regions (fx/reg 0) :members])))
        (is (every? some? (get-in s1 [:regions (fx/reg 0) :members])))
        (is (not (contains? (:columns s1) (fx/col 0))))
        (is (= 1 (:region-map-epoch s1)))
        (is (= 0 (:output-epoch s1)))
        (is (= [:death] (mapv :kind (:ledger s1))))))))

(deftest seed310-precedence-conflict-exact
  (let [{s0 :s0 s1 :s1} (fx/life-precedence-conflict)
        ms (members s1)
        cs (:codespace s1)
        tx1 (tx-entries s1 1)]
    (testing "initial state counters and invalid placements"
      (is (= 24 (count (:columns s0))))
      (is (= 4 (get-in s0 [:ids :next-region])))
      (is (= 24 (get-in s0 [:ids :next-col])))
      (is (every? #(false? (get-in % [:placement :placement-valid?]))
                  (vals (:regions s0))))
      (is (= #{0 1 2 3 4 5 6 7} (set (keys (:slots (:codespace s0)))))))
    (testing "death>birth>merge>split>placement final active structure"
      (is (= #{:region:0 :region:2 :region:4 :region:5} (set (keys (:regions s1)))))
      (is (= (col-set 0 8) (get ms :region:0)))
      (is (= (col-set 8 12) (get ms :region:2)))
      (is (= (col-set 16 20) (get ms :region:4)))
      (is (= (col-set 12 16) (get ms :region:5)))
      (is (= #{:region:1 :region:3} (get-in s1 [:ids :tombstones :regions])))
      (is (= #{:col:20 :col:21 :col:22 :col:23}
             (get-in s1 [:ids :tombstones :columns])))
      (is (= (set (map fx/col (range 20))) (set (keys (:columns s1)))))
      (is (= :region:2 (:parent-region-id (get-in s1 [:regions :region:5]))))
      (is (= 0 (get-in s1 [:regions :region:4 :inactivity-count])))
      (is (= 1 (:birth-event (get-in s1 [:regions :region:4]))))
      (is (= 1 (:birth-event (get-in s1 [:regions :region:5]))))
      (is (true? (get-in s1 [:archived-regions :region:1 :archived?])))
      (is (true? (get-in s1 [:archived-regions :region:3 :archived?]))))
    (testing "merge combine, split copy/fresh, slots, tombstones"
      (let [r0 (get-in s1 [:regions :region:0])
            r2 (get-in s1 [:regions :region:2])
            r4 (get-in s1 [:regions :region:4])
            r5 (get-in s1 [:regions :region:5])]
        (is (= 3 (:successes (get-in r0 [:channels :ch-shared]))))
        (is (= 4 (:failures (get-in r0 [:channels :ch-shared]))))
        (is (= [1] (get-in r0 [:channel-slots :ch-shared])))
        (is (= 0 (:meta-slot r0)))
        (is (= 0 (:successes (get-in r2 [:channels :ch2]))))
        (is (= 0 (:failures (get-in r2 [:channels :ch2]))))
        (is (nil? (get-in r2 [:channels :ch2 :partial-channel-split])))
        (is (= [5] (get-in r2 [:channel-slots :ch2])))
        (is (= 4 (:meta-slot r2)))
        (is (empty? (:channels r4)))
        (is (= 8 (:meta-slot r4)))
        (is (true? (get-in r5 [:channels :ch2 :partial-channel-split])))
        (is (= 0 (:successes (get-in r5 [:channels :ch2]))))
        (is (= 0 (:failures (get-in r5 [:channels :ch2]))))
        (is (= [10] (get-in r5 [:channel-slots :ch2])))
        (is (= 9 (:meta-slot r5)))
        (is (= #{2 3 6 7} (set (keys (:tombstones cs)))))
        (is (every? #(true? (get-in cs [:slots % :tombstoned?])) [2 3 6 7]))
        (is (every? #(not (get-in cs [:slots % :tombstoned?])) [0 1 4 5 8 9 10]))
        (is (= #{0 1 4 5 8 9 10} (set (vals (:owners cs)))))
        (is (= (schema/decision-schema-hash)
               (get-in r0 [:schema-hashes :decision])
               (get-in r2 [:schema-hashes :decision])))
        (is (= (schema/decision-schema-hash)
               (get-in r4 [:schema-hashes :decision])
               (get-in r5 [:schema-hashes :decision])))))
    (testing "placements raw/cell collision displacement and epochs"
      (let [p0 (get-in s1 [:regions :region:0 :placement])
            p2 (get-in s1 [:regions :region:2 :placement])
            p4 (get-in s1 [:regions :region:4 :placement])
            p5 (get-in s1 [:regions :region:5 :placement])]
        (is (= 5593470737194156032 (:placement-raw-cell p0)))
        (is (= 5593470737194156032 (:placement-cell p0)))
        (is (false? (boolean (:placement-displaced? p0))))
        (is (= 5593470737194156032 (:placement-raw-cell p2)))
        (is (= 5575456338684674048 (:placement-cell p2)))
        (is (true? (:placement-displaced? p2)))
        (is (= 279223176896970752 (:placement-raw-cell p4)))
        (is (= 279223176896970752 (:placement-cell p4)))
        (is (= -6368089873101881344 (:placement-raw-cell p5)))
        (is (= -6368089873101881344 (:placement-cell p5)))
        (is (true? (:placement-valid? p0)))
        (is (true? (:placement-valid? p2)))
        (is (true? (:placement-valid? p4)))
        (is (true? (:placement-valid? p5)))
        (is (= 0 (:placement-stable-counter p0)))
        (is (= 0 (:placement-stable-counter p2)))
        (is (= 1 (:observation-epoch s1) (:stream-event-index s1)))
        (is (= 1 (:region-map-epoch s1) (:output-epoch s1)))))
    (testing "exact ledger phases and required entries"
      (let [deaths (filterv #(= :death (:kind %)) tx1)
            col-deaths (filterv #(contains? (:from %) :column-id) deaths)
            reg-deaths (filterv #(and (contains? (:from %) :region-id) (not (contains? (:from %) :column-id))) deaths)
            placements (filterv #(= :placement (:kind %)) tx1)]
        (is (= [:col:20 :col:21 :col:22 :col:23]
               (mapv #(get-in % [:from :column-id]) col-deaths)))
        (is (= [:region:3] (mapv #(get-in % [:from :region-id]) reg-deaths)))
        (is (= [:region:0 :region:2 :region:4 :region:5]
               (mapv #(get-in % [:to :region-id]) placements)))
        (is (= [5575456338684674048]
               (vec (for [p placements
                          :when (= :region:2 (get-in p [:to :region-id]))]
                      (get-in p [:to :cell])))))
        (is (true? (get-in (first (filter #(= :region:2 (get-in % [:to :region-id]))
                                          placements))
                           [:state-transfer :summary :displaced])))
        (is (some #(and (= :birth (:kind %))
                        (= :region:4 (get-in % [:to :region-id]))
                        (= 8 (get-in % [:to :slot])))
                  tx1))
        (is (some #(and (= :merge (:kind %))
                        (= :region:1 (get-in % [:from :region-id]))
                        (= :region:0 (get-in % [:to :region-id]))
                        (= :ch-shared (get-in % [:from :channel-id]))
                        (= :combine (get-in % [:state-transfer :mode])))
                  tx1))
        (is (some #(and (= :split (:kind %))
                        (= :region:2 (get-in % [:from :region-id]))
                        (= :region:5 (get-in % [:to :region-id])))
                  tx1))
        (is (some #(and (= :slot-alloc (:kind %))
                        (= :region:5 (get-in % [:to :region-id]))
                        (= :ch2 (get-in % [:to :channel-id]))
                        (= 10 (get-in % [:to :slot]))
                        (= :fresh (get-in % [:state-transfer :mode])))
                  tx1))
        (is (some #(and (= :slot-retire (:kind %))
                        (= 3 (get-in % [:from :slot])))
                  tx1))
        (is (some #(and (= :slot-retire (:kind %))
                        (= 2 (get-in % [:from :slot])))
                  tx1))
        (is (some #(and (= :slot-retire (:kind %))
                        (= 6 (get-in % [:from :slot])))
                  tx1))
        (is (some #(and (= :slot-retire (:kind %))
                        (= 7 (get-in % [:from :slot])))
                  tx1))
        (let [rank (fn [k] (case k :death 0 :birth 1 :merge 2 :split 3 :placement 4 -1))
              ordering (filterv #(not (contains? #{:slot-alloc :slot-retire} (:kind %)))
                                (:ledger s1))
              ranks (mapv #(rank (:kind %)) ordering)]
          (is (= ranks (vec (sort ranks))) "ledger main phase order nondecreasing"))))
    (is (= (enc s1) (enc (:s1 (fx/life-precedence-conflict))))
        "deterministic rerun bit-identical")))

(deftest seed310b-precedence-defer-and-next-event-merge
  (let [{:keys [s0 s1 s2]} (fx/life-precedence-defer)
        tx1 (tx-entries s1 1)
        tx2 (tx-entries s2 2)]
    (testing "event1 death removes col4, defers merge and preserves counter"
      (is (= [:death] (mapv :kind tx1)))
      (is (= :col:4 (get-in (first tx1) [:from :column-id])))
      (is (= :region:0 (get-in (first tx1) [:from :region-id])))
      (is (not (contains? (:columns s1) (fx/col 4))))
      (is (contains? (get-in s1 [:ids :tombstones :columns]) (fx/col 4)))
      (is (= (col-set 0 4) (set (get-in s1 [:regions :region:0 :members]))))
      (is (= (col-set 5 9) (set (get-in s1 [:regions :region:1 :members]))))
      (is (= 99 (get-in s1 [:merge-counters (ids/sorted-ids [(fx/reg 0) (fx/reg 1)])]))
          "merge counter preserved, not incremented")
      (is (= 1 (:region-map-epoch s1)))
      (is (= 0 (:output-epoch s1)))
      (is (empty? (filter #(= :merge (:kind %)) tx1)))
      (is (every? #(not= :merge (:kind %)) (:ledger s1))))
    (testing "event2 merges region1 into region0, output epoch and tombstones bump"
      (is (= #{:region:0} (set (keys (:regions s2)))))
      (is (= (into (col-set 0 4) (col-set 5 9))
             (set (get-in s2 [:regions :region:0 :members]))))
      (is (= 3 (:successes (get-in s2 [:regions :region:0 :channels :ch-shared]))))
      (is (= 4 (:failures (get-in s2 [:regions :region:0 :channels :ch-shared]))))
      (is (= [1] (get-in s2 [:regions :region:0 :channel-slots :ch-shared])))
      (is (= 0 (:meta-slot (get-in s2 [:regions :region:0]))))
      (is (= 2 (:region-map-epoch s2)))
      (is (= 1 (:output-epoch s2)))
      (is (= :region:0 (get-in s2 [:consumer-remap :region:1])))
      (is (contains? (get-in s2 [:ids :tombstones :regions]) :region:1))
      (is (true? (get-in s2 [:archived-regions :region:1 :archived?])))
      (is (every? #(true? (get-in s2 [:codespace :slots % :tombstoned?])) [2 3]))
      (is (some #(and (= :merge (:kind %))
                      (= :region:1 (get-in % [:from :region-id]))
                      (= :region:0 (get-in % [:to :region-id]))
                      (= :ch-shared (get-in % [:from :channel-id])))
                tx2))
      (is (= #{2 3}
             (set (keep #(when (= :slot-retire (:kind %)) (get-in % [:from :slot])) tx2))))
      (is (every? #(not= :death (:kind %)) tx2)))
    (testing "further events produce no further transitions; rerun identical"
      (let [s5 (reduce st/commit s2 (repeat 5 {}))]
        (is (= (members s2) (members s5)))
        (is (= 2 (:region-map-epoch s5)))
        (is (= 1 (:output-epoch s5)))
        (is (empty? (filter #(> (long (:tx-id % 0)) 2) (:ledger s5))))
        (is (= (enc s2) (enc (:s2 (fx/life-precedence-defer)))))))))

(deftest seed311-placement-centroid-dispersed-collision-invalid
  (testing "centroid commits at event20 exactly once"
    (let [{:keys [states]} (fx/life-placement-centroid)
          p (fn [t] (get-in (nth states t) [:regions :region:0 :placement]))
          placements (placement-entries (nth states 25))]
      (is (= 279223176896970752 (:placement-cell (p 0))))
      (is (= 279223176896970752 (:placement-raw-cell (p 0))))
      (is (= 5701557128251047936 (:placement-candidate-cell (p 1))))
      (is (= 1 (:placement-stable-counter (p 1))))
      (is (= 19 (:placement-stable-counter (p 19))))
      (is (= 279223176896970752 (:placement-cell (p 19))))
      (is (= 0 (:placement-stable-counter (p 20))))
      (is (= 5701557128251047936 (:placement-raw-cell (p 20))))
      (is (= 5701557128251047936 (:placement-cell (p 20))))
      (is (= 5701557128251047936 (:placement-cell (p 25))))
      (is (= 0 (:placement-stable-counter (p 25))))
      (is (= 1 (count placements)))
      (is (= 20 (:tx-id (first placements))))
      (is (= 5701557128251047936 (get-in (first placements) [:to :cell])))
      (is (every? #(empty? (placement-entries (nth states %))) (range 1 20)))
      (is (= 1 (count (placement-entries (nth states 21)))))))
  (testing "dispersed medoid commits at event20"
    (let [{:keys [states]} (fx/life-placement-dispersed)
          p (fn [t] (get-in (nth states t) [:regions :region:0 :placement]))
          placements (placement-entries (nth states 25))]
      (is (= -5179139571476070400 (:placement-cell (p 0))))
      (is (= 5593470737194156032 (:placement-candidate-cell (p 1))))
      (is (= -5179139571476070400 (:placement-cell (p 19))))
      (is (= 5593470737194156032 (:placement-cell (p 20))))
      (is (= 5593470737194156032 (:placement-raw-cell (p 20))))
      (is (= 20 (:tx-id (first placements))))
      (is (= 1 (count placements)))))
  (testing "collision sorted region IDs, nearest-free hop1, raw kept"
    (let [{:keys [states]} (fx/life-placement-collision)
          p (fn [t rid] (get-in (nth states t) [:regions rid :placement]))
          placements (placement-entries (nth states 25))]
      (is (= 279223176896970752 (:placement-cell (p 19 :region:2))))
      (is (= -5179139571476070400 (:placement-cell (p 19 :region:3))))
      (is (= 5593470737194156032 (:placement-cell (p 20 :region:2))))
      (is (= 5593470737194156032 (:placement-raw-cell (p 20 :region:2))))
      (is (not (true? (:placement-displaced? (p 20 :region:2)))))
      (is (= 5593470737194156032 (:placement-raw-cell (p 20 :region:3))))
      (is (= 5575456338684674048 (:placement-cell (p 20 :region:3))))
      (is (true? (:placement-displaced? (p 20 :region:3))))
      (is (= [:region:2 :region:3]
             (mapv #(get-in % [:to :region-id]) placements)))
      (is (every? #(= 20 (:tx-id %)) placements))
      (is (= 2 (count placements)))
      (is (= 5575456338684674048
             (get-in (second placements) [:state-transfer :summary :cell])))
      (is (true? (get-in (second placements) [:state-transfer :summary :displaced])))
      (doseq [rid [:region:2 :region:3]]
        (let [a (p 20 rid) b (p 25 rid)]
          (is (= (:placement-cell a) (:placement-cell b)))
          (is (= (:placement-raw-cell a) (:placement-raw-cell b)))
          (is (= (:placement-displaced? a) (:placement-displaced? b)))
          (is (= 0 (:placement-stable-counter b)))))
      (is (= 2 (count (placement-entries (nth states 25)))))))
  (testing "invalid target commits immediately event1 and stays stable"
    (let [{:keys [states]} (fx/life-placement-invalid)
          p (fn [t] (get-in (nth states t) [:regions :region:0 :placement]))
          placements (placement-entries (nth states 2))]
      (is (false? (:placement-valid? (p 0))))
      (is (true? (:placement-valid? (p 1))))
      (is (= 5701557128251047936 (:placement-raw-cell (p 1))))
      (is (= 5701557128251047936 (:placement-cell (p 1))))
      (is (= 0 (:placement-stable-counter (p 1))))
      (is (= 1 (count placements)))
      (is (= 1 (:tx-id (first placements))))
      (is (= 1 (count (placement-entries (nth states 2)))))))
  (testing "stale occupancy guard: swaps and vacated cells avoid false displacement"
    (let [cx 5593470737194156032
          cy -6368089873101881344
          cols (vec (concat (for [i (range 4)]
                              {:id (fx/col i) :atom (keyword (str "s" i))
                               :position [0.0 1.0 0.0]})
                            (for [i (range 4 8)]
                              {:id (fx/col i) :atom (keyword (str "s" i))
                               :position [1.0 0.0 0.0]})))
          s0 (st/make-state
              {:seed 311 :initial-columns cols
               :initial-regions
               [{:id (fx/reg 2) :members (mapv fx/col (range 0 4))
                 :placement {:placement-valid? true
                             :placement-raw-cell cx :placement-cell cx
                             :placement-candidate-cell cy :placement-stable-counter 19}}
                {:id (fx/reg 3) :members (mapv fx/col (range 4 8))
                 :placement {:placement-valid? true
                             :placement-raw-cell cy :placement-cell cy
                             :placement-candidate-cell cx :placement-stable-counter 19}}]})
          s1 (st/commit s0 {})
          p2 (get-in s1 [:regions (fx/reg 2) :placement])
          p3 (get-in s1 [:regions (fx/reg 3) :placement])]
      (is (= cy (:placement-raw-cell p2) (:placement-cell p2)))
      (is (= cx (:placement-raw-cell p3) (:placement-cell p3)))
      (is (false? (boolean (:placement-displaced? p2))))
      (is (false? (boolean (:placement-displaced? p3))))
      (is (= 2 (count (placement-entries s1)))))
    (let [cx 5593470737194156032
          cy -6368089873101881344
          cols (vec (for [i (range 4)]
                      {:id (fx/col i) :atom (keyword (str "v" i))
                       :position [0.0 1.0 0.0]}))
          s0 (st/make-state
              {:seed 311 :initial-columns cols
               :initial-regions
               [{:id (fx/reg 2) :members (mapv fx/col (range 0 4))
                 :placement {:placement-valid? true
                             :placement-raw-cell cx :placement-cell cx
                             :placement-candidate-cell cy :placement-stable-counter 19}}
                {:id (fx/reg 3) :members []
                 :placement {:placement-valid? true
                             :placement-raw-cell cy :placement-cell cy}}]})
          s1 (st/commit s0 {})
          p2 (get-in s1 [:regions (fx/reg 2) :placement])]
      (is (not (contains? (:regions s1) (fx/reg 3))))
      (is (= cy (:placement-raw-cell p2) (:placement-cell p2)))
      (is (false? (boolean (:placement-displaced? p2)))))))

(deftest seed312-hierarchy-levels-recurrent
  (let [r (fx/hier-chain-cycle)]
    (is (= [0 1 2 3 3 3 4]
           (mapv #(get-in r [:levels %]) (map fx/reg (range 7)))))
    (is (= #{[(fx/reg 3) (fx/reg 4)] [(fx/reg 4) (fx/reg 5)] [(fx/reg 5) (fx/reg 3)]}
           (:recurrent r)))
    (is (= 5 (count (:sccs r))))))

(deftest seed313-identity-churn-schedule-and-placement-commits
  (let [s (:state (fx/identity-churn))
        placements (placement-entries s)
        txs (frequencies (map #(long (:tx-id %)) placements))]
    (is (= (set (map fx/col (range 8))) (set (keys (:columns s)))))
    (is (= #{:region:0 :region:1} (set (keys (:regions s)))))
    (is (= (col-set 0 4) (set (get-in s [:regions :region:0 :members]))))
    (is (= (col-set 4 8) (set (get-in s [:regions :region:1 :members]))))
    (is (empty? (get-in s [:ids :tombstones :columns])))
    (is (empty? (get-in s [:ids :tombstones :regions])))
    (is (empty? (:archived-regions s)))
    (is (= 8 (get-in s [:ids :next-col])))
    (is (= 2 (get-in s [:ids :next-region])))
    (is (= 10 (count placements)))
    (is (= {70 2 120 2 170 2 220 2 270 2} txs))
    (is (empty? (filter #(and (= :placement (:kind %))
                              (not (contains? #{70 120 170 220 270}
                                             (long (:tx-id % 0)))))
                        (:ledger s))))
    (is (every? #(contains? #{70 120 170 220 270} (long (:tx-id % 0))) placements))
    (is (= 5 (:region-map-epoch s)))
    (is (= 0 (:output-epoch s)))
    (is (= (enc s) (enc (:state (fx/identity-churn)))))
    (testing "scope mapping independent, stale epoch rejected, checkpoint exact"
      (let [s2 (ids/add-scope-mapping s :scope/f1
                                      {:columns [(fx/col 0)] :regions [(fx/reg 0)]})
            r (cp/roundtrip s2)]
        (is (= 5 (:mapping-epoch (ids/lookup-scope s2 :scope/f1))))
        (is (= :stale-scope-epoch (error-of #(ids/lookup-scope s2 :scope/f1 0))))
        (is (= (:scope-mappings s2) (:scope-mappings r)))
        (is (= (enc s2) (enc r)))))))

(deftest schema-incompatible-merge-and-direct-helper-guards
  (let [{:keys [a b combine head-status head-combine head-a state]} (fx/schema-incompat)
        tx1 (tx-entries state 1)
        r0 (get-in state [:regions :region:0])]
    (is (= [nil :incompatible] combine))
    (is (= [nil :incompatible] [head-combine head-status]))
    (is (= #{:region:0} (set (keys (:regions state)))))
    (is (true? (get-in state [:archived-regions :region:1 :archived?])))
    (is (true? (get-in state [:archived-channels [:region:1 :ch] :archived?])))
    (is (= 4 (get-in r0 [:channels :ch :K])))
    (is (= head-a (:decision-head r0)))
    (is (some #(and (= :merge (:kind %))
                    (= :ch (get-in % [:from :channel-id]))
                    (true? (get-in % [:state-transfer :summary :incompatible_state_retained])))
              tx1))
    (is (some #(and (= :merge (:kind %))
                    (= :decision-head (get-in % [:from :channel-id]))
                    (true? (get-in % [:state-transfer :summary :incompatible_state_retained])))
              tx1))
    (is (= #{2 3} (set (keep #(get-in % [:from :slot]) (slot-retire-entries state)))))
    (is (= :region:0 (get-in state [:consumer-remap :region:1])))
    (is (= 1 (:region-map-epoch state) (:output-epoch state)))
    (testing "digest collision guard enforces full canonical schema equality"
      (is (= [nil :incompatible] (belief/combine-nodes a b)))
      (with-redefs [schema/digest (constantly "same-digest")]
        (is (= "same-digest" (schema/digest (:schema a)) (schema/digest (:schema b))))
        (is (false? (belief/compatible? a b)))
        (is (= [nil :incompatible] (belief/combine-nodes a b)))))))
