(ns holon.region.checkpoint-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.state :as st]
            [holon.region.checkpoint :as cp]
            [holon.region.ids :as ids]
            [holon.region.affinity :as aff]
            [holon.region.belief :as belief]
            [holon.region.decision :as decision]
            [holon.region.schema :as schema]
            [holon.region.provenance :as prov]
            [holon.rng :as rng]
            [holon.bench.s1c-c0-fixtures :as fx]))

(defn- error-of [f]
  (try (f) nil (catch Throwable e (or (:error (ex-data e)) (ex-message e)))))
(defn- enc [s] (cp/encode (cp/checkpoint s)))

(defn- add-prov-scope [state]
  (let [p (-> (prov/make-provenance)
              (prov/add-link (fx/reg 0) (fx/reg 1) {:kind :consumes})
              (prov/add-link (fx/reg 1) (fx/reg 0) {:kind :feedback})
              (prov/add-link (fx/reg 0) (fx/reg 2) {:kind :consumes}))
        analyzed (prov/analyze-provenance p [(fx/reg 0) (fx/reg 1) (fx/reg 2)])]
    (-> state
        (assoc :provenance analyzed)
        (ids/add-scope-mapping :scope/f1 {:columns [(fx/col 0)]
                                          :regions [(fx/reg 0)]
                                          :provenance [{:event 0}]}))))

(defn- split-fixture-316 []
  (let [c8 (mapv fx/col (range 8))
        ch-a (merge (fx/channel-binary 2) {:successes 3 :failures 1})
        ch-b (merge (fx/channel-binary 2) {:successes 2 :failures 5})
        ch-c (merge (fx/channel-binary 2) {:successes 4 :failures 2})
        head-a (decision/make-head {:option-values [1.0 0.0] :visits 10
                                    :schema schema/decision-schema})
        s0 (add-prov-scope
            (st/make-state
             {:seed 316 :initial-columns (fx/cols 8) :initial-edges (fx/split-edges-303)
              :initial-regions
              [{:id (fx/reg 0) :members c8
                :channels {:ch-a ch-a :ch-b ch-b :ch-c ch-c}
                :decision-head head-a
                :channel-provenance {:ch-a #{(fx/col 0) (fx/col 1)}
                                     :ch-b #{(fx/col 4) (fx/col 5)}
                                     :ch-c #{(fx/col 1) (fx/col 4)}}}]}))
        states (vec (reductions st/commit s0 (repeat 120 {})))]
    {:s0 s0 :before (nth states 99) :mid (nth states 100)
     :after (nth states 120) :states states}))

(defn- merge-fixture-317 []
  (let [c8 (mapv fx/col (range 8))
        a (vec (take 4 c8)) b (vec (drop 4 c8))
        shared (fx/channel-count 1)
        incomp-a {:type :categorical :K 4 :prior [1 1 1 1]
                  :support-bins (mapv (fn [i] {:outcome i}) (range 4))}
        incomp-b {:type :categorical :K 5 :prior [1 1 1 1 1]
                  :support-bins (mapv (fn [i] {:outcome i}) (range 5))}
        head-a (decision/make-head {:option-values [1.0 0.0] :visits 10
                                    :schema schema/decision-schema})
        head-b (decision/make-head {:option-values [0.0 1.0] :visits 30})
        s0 (add-prov-scope
            (st/make-state
             {:seed 317 :initial-columns (fx/cols 8)
              :initial-edges (vec (concat (fx/complete-edges a 0.8 true)
                                          (fx/complete-edges b 0.8 true)
                                          (fx/cross-edges a b 0.6 true)))
              :initial-regions
              [{:id (fx/reg 0) :members a :decision-head head-a
                :channels {:ch-shared (merge shared {:sum-counts 3.0 :exposure 2.0})
                           :ch-incompat incomp-a}}
               {:id (fx/reg 1) :members b :decision-head head-b
                :channels {:ch-shared (merge shared {:sum-counts 5.0 :exposure 4.0})
                           :ch-incompat incomp-b}}]
              :initial-slots {(fx/reg 0) {:meta 0 :channels {:ch-shared [1] :ch-incompat [2]}}
                              (fx/reg 1) {:meta 3 :channels {:ch-shared [4] :ch-incompat [5]}}}}))
        states (vec (reductions st/commit s0 (repeat 120 {})))]
    {:s0 s0 :before (nth states 99) :mid (nth states 100)
     :after (nth states 120) :states states}))

(defn- death-fixture-318 []
  (let [c4 (mapv fx/col (range 4))
        s0 (add-prov-scope
            (st/make-state
             {:seed 318 :initial-columns (fx/cols 4)
              :initial-edges (fx/complete-edges c4 0.8 true)
              :initial-regions [{:id (fx/reg 0) :members c4
                                 :channels {:ch (fx/channel-count 1)}}]}))
        states (vec (reductions st/commit s0 (repeat 210 {})))]
    {:s0 s0 :before (nth states 199) :mid (nth states 200)
     :after (nth states 210) :states states}))

(defn- assert-full-checkpoint [state seed]
  (let [cp (cp/checkpoint state)
        text (cp/encode cp)
        restored (cp/restore text)
        text2 (cp/encode (cp/checkpoint restored))
        rng (:rng-registry state)
        hashes (:schema-hashes cp)]
    (is (= text text2))
    (is (cp/exact-restore? state restored))
    (is (= 1 (:checkpoint-version cp)))
    (is (= 1 (:schema-version cp)))
    (is (= (schema/schema-hashes state) hashes))
    (is (= #{:lattice :decision :output} (set (keys hashes))))
    (doseq [[k v] hashes]
      (is (string? v) (str "hash string " k))
      (is (= 64 (count v)) (str "hash length " k)))
    (is (= {:observation (:observation-epoch state)
            :stream (:stream-event-index state)
            :region-map (:region-map-epoch state)
            :output (:output-epoch state)} (:epochs cp)))
    (is (= #{:sampling :birth-jitter :slot-allocation :arbiter :calibration :bootstrap}
           (set (keys rng))))
    (is (= {:sampling [seed seed]
            :birth-jitter [(+ seed 1) (+ seed 1)]
            :slot-allocation [(+ seed 2) (+ seed 2)]
            :arbiter [seed seed]
            :calibration [(+ seed 3) (+ seed 3)]
            :bootstrap [20261217 20261217]}
           (into {} (for [[k m] rng] [k [(:seed m) (:state m)]]))))
    (is (= (cp/serialize-value rng) (:rng-registry cp)))
    (doseq [k [:seed :observation-epoch :stream-event-index :region-map-epoch
               :output-epoch :ids :columns :active-columns :regions
               :archived-regions :archived-channels :archived-snapshots
               :affinity :codespace :pending :birth-counters :merge-counters
               :split-counters :scope-mappings :provenance :ledger :remap-ledger
               :candidates :channel-schemas :channel-calibration :consumer-remap
               :bridge :position-schedule :rng-registry]]
      (is (= (get state k) (get restored k)) (str "field restored " k)))
    (testing "schema digests and full canonical schemas"
      (is (= (schema/decision-schema-hash) (:decision hashes)))
      (is (= (schema/output-schema-hash
              (get-in state [:codespace :version] 1)
              (get-in state [:codespace :capacity] 4096)
              (get-in state [:codespace :slot-width] 32))
             (:output hashes)))
      (is (= (schema/schema-hashes state) (schema/schema-hashes restored)))
      (doseq [[rid r] (:regions state)]
        (is (= (:schema-hashes r) (get-in restored [:regions rid :schema-hashes])))
        (is (= (:schema (:decision-head r))
               (get-in restored [:regions rid :decision-head :schema]))))
      (doseq [[rid r] (:regions state)
              [cid node] (:channels r)]
        (is (= (schema/channel-schema (:schema node))
               (get-in restored [:regions rid :channels cid :schema])))))
    (testing "codespace slots/owners/tombstones/remap ledger"
      (is (= (:slots (:codespace state)) (:slots (:codespace restored))))
      (is (= (:owners (:codespace state)) (:owners (:codespace restored))))
      (is (= (:tombstones (:codespace state)) (:tombstones (:codespace restored))))
      (is (= (:ledger (:codespace state)) (:ledger (:codespace restored)))))
    (testing "scope mapping lookup works after restore"
      (is (= (ids/lookup-scope state :scope/f1)
             (ids/lookup-scope restored :scope/f1))))
    (testing "provenance/recurrent restored"
      (is (= (:provenance state) (:provenance restored))))
    restored))

(defn- assert-continuation [state evs seed]
  (let [r (cp/restore (cp/encode (cp/checkpoint state)))]
    (is (= (enc (fx/run-events state evs))
           (enc (fx/run-events r evs)))
        (str "deterministic continuation seed " seed))
    (is (cp/exact-restore? state r))))

(deftest seeds-316-317-318-full-restore-and-continuation
  (let [f316 (split-fixture-316)
        f317 (merge-fixture-317)
        f318 (death-fixture-318)]
    (testing "seed316 split before/during/after"
      (is (= #{:region:0} (set (keys (:regions (:before f316))))))
      (is (= #{:region:0 :region:1} (set (keys (:regions (:mid f316))))))
      (is (= 100 (get-in (:mid f316) [:regions :region:1 :birth-event])))
      (is (seq (:remap-ledger (:mid f316))))
      (is (= 1 (:region-map-epoch (:mid f316)) (:output-epoch (:mid f316))))
      (is (seq (:due (:affinity (:before f316)))))
      (doseq [s [(:before f316) (:mid f316) (:after f316)]]
        (let [r (assert-full-checkpoint s 316)]
          (is (= (ids/lookup-scope r :scope/f1)
                 (ids/lookup-scope s :scope/f1)))))
      (is (= (enc (:mid f316))
             (enc (st/commit (cp/restore (cp/encode (cp/checkpoint (:before f316)))) {}))))
      (is (= (enc (:after f316))
             (enc (fx/run-events (cp/restore (cp/encode (cp/checkpoint (:before f316))))
                                 (repeat 21 {})))))
      (assert-continuation (:mid f316) (repeat 5 {}) 316)
      (assert-continuation (:after f316) (repeat 5 {}) 316))
    (testing "seed317 merge before/during/after with remap ledger"
      (is (= #{:region:0 :region:1} (set (keys (:regions (:before f317))))))
      (is (= #{:region:0} (set (keys (:regions (:mid f317))))))
      (is (= {:region:1 :region:0} (:consumer-remap (:mid f317))))
      (is (seq (:remap-ledger (:mid f317))))
      (is (= #{3 4 5} (set (keys (:tombstones (:codespace (:mid f317)))))))
      (is (= 8.0 (get-in (:mid f317) [:regions :region:0 :channels :ch-shared :sum-counts])))
      (doseq [s [(:before f317) (:mid f317) (:after f317)]]
        (assert-full-checkpoint s 317))
      (is (= (enc (:mid f317))
             (enc (st/commit (cp/restore (cp/encode (cp/checkpoint (:before f317)))) {}))))
      (is (= (enc (:after f317))
             (enc (fx/run-events (cp/restore (cp/encode (cp/checkpoint (:before f317))))
                                 (repeat 21 {})))))
      (assert-continuation (:mid f317) (repeat 5 {}) 317)
      (assert-continuation (:after f317) (repeat 5 {}) 317))
    (testing "seed318 death before/during/after"
      (is (= #{:region:0} (set (keys (:regions (:before f318))))))
      (is (= 4 (count (:columns (:before f318)))))
      (is (empty? (:regions (:mid f318))))
      (is (empty? (:columns (:mid f318))))
      (is (= #{:col:0 :col:1 :col:2 :col:3}
             (get-in (:mid f318) [:ids :tombstones :columns])))
      (is (= #{:region:0} (get-in (:mid f318) [:ids :tombstones :regions])))
      (is (= 1 (:region-map-epoch (:mid f318)) (:output-epoch (:mid f318))))
      (is (empty? (:owners (:codespace (:mid f318)))))
      (doseq [s [(:before f318) (:mid f318) (:after f318)]]
        (assert-full-checkpoint s 318))
      (is (= (enc (:mid f318))
             (enc (st/commit (cp/restore (cp/encode (cp/checkpoint (:before f318)))) {}))))
      (is (= (enc (:after f318))
             (enc (fx/run-events (cp/restore (cp/encode (cp/checkpoint (:before f318))))
                                 (repeat 11 {})))))
      (assert-continuation (:mid f318) (repeat 10 {}) 318))))

(deftest mid-remap-checkpoint-and-expanded-codespace-exact
  (let [f317 (merge-fixture-317)
        mid (:mid f317)
        r (cp/restore (cp/encode (cp/checkpoint mid)))]
    (is (= (:remap-ledger mid) (:remap-ledger r)))
    (is (= (:consumer-remap mid) (:consumer-remap r)))
    (is (= (:archived-channels mid) (:archived-channels r)))
    (is (= (:archived-regions mid) (:archived-regions r)))
    (is (= (:tombstones (:codespace mid)) (:tombstones (:codespace r))))
    (testing "explicit code-space expansion state checkpoint"
      (let [expanded (st/expand-codespace
                      mid {:version 2 :capacity 8192 :from-version 1
                           :requests [{:kind :channel :region-id (fx/reg 0)
                                       :channel-id :ch-new :block-index 0}]}
                      101)
            r2 (assert-full-checkpoint expanded 317)]
        (is (= 2 (get-in expanded [:codespace :version])))
        (is (= 8192 (get-in expanded [:codespace :capacity])))
        (is (= 2 (:output-epoch expanded)))
        (is (some #(and (= :code-space-expand (:kind %))
                        (= 101 (:tx-id %))) (:ledger expanded)))
        (is (every? #(get-in expanded [:codespace :slots % :tombstoned?]) [0 1 2 3 4 5]))
        (is (false? (get-in expanded [:codespace :slots 6 :tombstoned?])))
        (is (= 6 (get-in expanded [:codespace :owners [:channel :region:0 :ch-new 0]])))
        (is (some #(and (= :slot-alloc (:kind %))
                        (= :ch-new (get-in % [:to :channel-id]))) (:remap-ledger expanded)))
        (is (= (enc (st/commit expanded {}))
               (enc (st/commit r2 {}))))))))

(deftest checkpoint-mismatch-errors-each-rng-schema-epoch
  (let [state (:mid (merge-fixture-317))
        cp (cp/checkpoint state)
        text (cp/encode cp)
        hashes (:schema-hashes cp)
        epochs (:epochs cp)
        rng (cp/serialize-value (:rng-registry state))]
    (testing "schema hash mismatch for each schema kind"
      (doseq [k [:lattice :decision :output]]
        (is (= :checkpoint-schema-mismatch
               (error-of #(cp/restore text {:expected-schema-hashes (assoc hashes k "bad")}))))
        (is (= :checkpoint-schema-mismatch
               (error-of #(cp/restore text {:expected-schema-hashes (dissoc hashes k)}))))))
    (testing "epoch mismatch for each epoch kind"
      (doseq [k [:observation :stream :region-map :output]]
        (is (= :checkpoint-epoch-mismatch
               (error-of #(cp/restore text {:expected-epochs (assoc epochs k 99999)}))))))
    (testing "RNG registry mismatch for each named stream seed/state"
      (doseq [k [:sampling :birth-jitter :slot-allocation :arbiter :calibration :bootstrap]]
        (is (= :checkpoint-rng-mismatch
               (error-of #(cp/restore text {:expected-rng-registry (assoc-in rng [k :state] 12345)}))))
        (is (= :checkpoint-rng-mismatch
               (error-of #(cp/restore text {:expected-rng-registry (assoc-in rng [k :seed] 12345)}))))
        (is (= :checkpoint-rng-mismatch
               (error-of #(cp/restore text {:expected-rng-registry (dissoc rng k)}))))))
    (testing "invalid/tampered checkpoint version errors deterministically"
      (is (= :checkpoint-version-mismatch
             (error-of #(cp/restore text {:expected-checkpoint-version 2}))))
      (let [bad-envelope (cp/encode (assoc cp :checkpoint-version 2))]
        (is (= :checkpoint-version-mismatch (error-of #(cp/restore bad-envelope)))))
      (let [bad-envelope2 (cp/encode (dissoc cp :checkpoint-version))]
        (is (= :checkpoint-version-mismatch (error-of #(cp/restore bad-envelope2))))))))

(deftest explicit-versioned-remap-accepted-and-recorded
  (let [state (:mid (merge-fixture-317))
        text (cp/encode (cp/checkpoint state))
        remap {:from-version 1 :to-version 2
               :entries [{:kind :schema-migrate :from 1 :to 2}]}
        r (cp/restore text {:expected-checkpoint-version 2 :explicit-remap remap})
        ledger (:ledger r)
        rl (:remap-ledger r)]
    (is (= (dissoc state :ledger :remap-ledger) (dissoc r :ledger :remap-ledger)))
    (is (= (inc (count (:ledger state))) (count ledger)))
    (is (= (inc (count (:remap-ledger state))) (count rl)))
    (is (some #(and (= :schema-migrate (:kind %))
                    (= 1 (:from-version %))
                    (= 2 (:to-version %))
                    (= (:entries remap) (:entries %))) ledger))
    (is (some #(and (= :schema-migrate (:kind %))
                    (= (:entries remap) (:entries %))) rl))
    (testing "mismatched or malformed remap rejected"
      (is (= :checkpoint-version-mismatch
             (error-of #(cp/restore text {:expected-checkpoint-version 2
                                          :explicit-remap (assoc remap :from-version 2)}))))
      (is (= :checkpoint-version-mismatch
             (error-of #(cp/restore text {:expected-checkpoint-version 2
                                          :explicit-remap (assoc remap :to-version 3)}))))
      (is (= :checkpoint-version-mismatch
             (error-of #(cp/restore text {:expected-checkpoint-version 2
                                          :explicit-remap (assoc remap :entries :bad)}))))
      (is (= :checkpoint-version-mismatch
             (error-of #(cp/restore text {:expected-checkpoint-version 3
                                          :explicit-remap remap})))))))

(deftest rollback-on-validation-and-resource-errors-bit-identical
  (testing "validation error leaves snapshot bit-identical"
    (let [state (:mid (merge-fixture-317))
          before (enc state)
          epochs-before [(:observation-epoch state) (:stream-event-index state)
                         (:region-map-epoch state) (:output-epoch state)]
          ledger-count (count (:ledger state))]
      (is (= :invalid-input
             (error-of #(st/commit state {:observations [{:features [0]}]}))))
      (is (= before (enc state)))
      (is (= epochs-before [(:observation-epoch state) (:stream-event-index state)
                            (:region-map-epoch state) (:output-epoch state)]))
      (is (= ledger-count (count (:ledger state))))))
  (testing "resource exhaustion during commit leaves snapshot bit-identical"
    (let [c0 (fx/channel-binary 2)
          s0 (st/make-state
              {:seed 318 :region-code-slots 4
               :initial-columns (fx/cols 2)
               :initial-regions [{:id (fx/reg 0) :members (mapv fx/col (range 2))
                                  :channels {:ch0 c0 :ch1 c0 :ch2 c0}}]})
          before (enc s0)]
      (is (= :region-code-space-exhausted
             (error-of #(st/commit s0 {:channel-events
                                       [{:region-id (fx/reg 0) :channel-id :ch3
                                         :outcome 1 :schema c0}]}))))
      (is (= before (enc s0)))
      (is (= 0 (:observation-epoch s0) (:stream-event-index s0)))
      (is (= 0 (:region-map-epoch s0) (:output-epoch s0)))
      (is (empty? (:ledger s0)))
      (is (= 4 (count (get-in s0 [:codespace :slots]))))
      (is (= 4 (count (get-in s0 [:codespace :owners])))))))

(deftest state-without-rng-registry-and-long-array-rng-codec
  (testing "state-with-rng-registry accepts raw states without registry/seed"
    (let [raw {:seed 41 :observation-epoch 2 :stream-event-index 2}
          raw-default {:observation-epoch 0}
          w (cp/state-with-rng-registry raw)
          wd (cp/state-with-rng-registry raw-default)
          reg (:rng-registry w)
          regd (:rng-registry wd)
          cp-env (cp/checkpoint raw)
          restored (cp/restore (cp/encode cp-env))]
      (is (= {:sampling [41 41] :birth-jitter [42 42] :slot-allocation [43 43]
              :arbiter [41 41] :calibration [44 44] :bootstrap [20261217 20261217]}
             (into {} (for [[k m] reg] [k [(:seed m) (:state m)]]))))
      (is (= {:sampling [1 1] :birth-jitter [2 2] :slot-allocation [3 3]
              :arbiter [1 1] :calibration [4 4] :bootstrap [20261217 20261217]}
             (into {} (for [[k m] regd] [k [(:seed m) (:state m)]]))))
      (is (= (cp/serialize-value reg) (:rng-registry cp-env)))
      (is (= reg (:rng-registry restored)))
      (is (= (cp/encode cp-env) (cp/encode (cp/checkpoint restored))))
      (is (cp/exact-restore? raw restored))))
  (testing "nested long-array codec roundtrip"
    (let [arr (long-array [1 -2 123456789012345 -9223372036854775808])
          x {:arr arr :nested [{:v [arr]}] :set #{1 2}}
          back (cp/deserialize-value (cp/serialize-value x))
          back-arr (:arr back)]
      (is (= (cp/serialize-value arr) (cp/serialize-value back-arr)))
      (is (= (type arr) (type back-arr)))
      (is (= [1 -2 123456789012345 -9223372036854775808]
             (vec (for [i (range (alength ^longs back-arr))] (aget ^longs back-arr i)))))
      (is (= (cp/serialize-value arr) (cp/serialize-value (get-in back [:nested 0 :v 0]))))
      (is (= #{1 2} (:set back)))))
  (testing "state RNG registry long-array state checkpoint continues identically"
    (let [r (rng/make-rng 41)
          _ (rng/next-long! r)
          s0 (st/make-state {:seed 41})
          s1 (assoc-in s0 [:rng-registry :sampling :state] r)
          restored (cp/restore (cp/encode (cp/checkpoint s1)))
          r2 (get-in restored [:rng-registry :sampling :state])
          expected (rng/next-long! r)
          got (rng/next-long! r2)]
      (is (= (type r) (type r2)))
      (is (= expected got))
      (is (= (cp/encode (cp/checkpoint s1))
             (cp/encode (cp/checkpoint restored)))))))

(deftest cross-version-checkpoint-explicit-remap-accepted
  (let [state (:mid (merge-fixture-317))
        cp (cp/checkpoint state)
        v2 (assoc cp :checkpoint-version 2)
        text2 (cp/encode v2)
        remap {:from-version 2 :to-version 1
               :entries [{:kind :schema-migrate :from 2 :to 1}]}]
    (is (= :checkpoint-version-mismatch (error-of #(cp/restore text2))))
    (is (= :checkpoint-version-mismatch
           (error-of #(cp/restore text2 {:expected-checkpoint-version 1}))))
    (let [r (cp/restore text2 {:expected-checkpoint-version 1
                               :explicit-remap remap})]
      (is (= (dissoc state :ledger :remap-ledger)
             (dissoc r :ledger :remap-ledger)))
      (is (= (inc (count (:ledger state))) (count (:ledger r))))
      (is (= (inc (count (:remap-ledger state))) (count (:remap-ledger r))))
      (is (some #(and (= :schema-migrate (:kind %))
                      (= 2 (:from-version %))
                      (= 1 (:to-version %))
                      (= 1 (:ledger-version %))
                      (= (:observation-epoch state) (:tx-id %)))
                (:ledger r)))
      (is (some #(= :schema-migrate (:kind %)) (:remap-ledger r))))
    (testing "version 0 checkpoint migrates to current with explicit remap"
      (let [v0 (assoc cp :checkpoint-version 0)
            remap0 {:from-version 0 :to-version 1 :entries []}
            r0 (cp/restore (cp/encode v0) {:expected-checkpoint-version 1
                                           :explicit-remap remap0})]
        (is (= (:regions state) (:regions r0)))
        (is (some #(and (= :schema-migrate (:kind %))
                        (= 0 (:from-version %))
                        (= 1 (:to-version %)))
                  (:ledger r0)))))))

(deftest checkpoint-nonnumeric-version-mismatch
  (let [s0 (st/make-state {:seed 33 :initial-columns (fx/cols 1)})
        cp (cp/checkpoint s0)]
    (doseq [bad ["2" :two nil 2.5 [] {}]]
      (let [err (error-of #(cp/restore (cp/encode (assoc cp :checkpoint-version bad))))]
        (is (= :checkpoint-version-mismatch err)
            (str "nonnumeric/invalid version " (pr-str bad) " -> " (pr-str err)))))))

