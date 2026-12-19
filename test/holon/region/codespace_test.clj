(ns holon.region.codespace-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.codespace :as cs]
            [holon.region.checkpoint :as cp]
            [holon.region.input :as input]
            [holon.bench.s1c-c0-fixtures :as fx]))

(defn- error-of [f]
  (try (f) nil (catch Throwable e (or (:error (ex-data e)) (ex-message e)))))

(defn- support-bits [cs slot]
  (set (filter #(>= (long %) 17) (cs/slot-bits cs slot))))

(defn- meta-bits [cs slot]
  (set (filter #(<= (long %) 16) (cs/slot-bits cs slot))))

(deftest seed319-slot-layout-and-k-multiblock-mapping
  (let [{:keys [state slots meta codespace]} (fx/code-slots)]
    (is (= 0 meta))
    (is (= [1 2] (get slots :ch0-k16)))
    (is (= [3 4 5] (get slots :ch1-k31)))
    (is (= [6] (get slots :ch2-k1)))
    (is (= 7 (count (:slots codespace))) "meta + 2 + 3 + 1 slots")
    (is (= [1 2] (get-in state [:regions (fx/reg 0) :channel-slots :ch0-k16])))
    (is (= [3 4 5] (get-in state [:regions (fx/reg 0) :channel-slots :ch1-k31])))
    (is (= [6] (get-in state [:regions (fx/reg 0) :channel-slots :ch2-k1])))
    (is (= 1 (cs/block-count 1)))
    (is (= 1 (cs/block-count 15)))
    (is (= 2 (cs/block-count 16)))
    (is (= 2 (cs/block-count 30)))
    (is (= 3 (cs/block-count 31)))
    (testing "outcome mapping block=floor(k/15), bit=17+(k mod 15)"
      (is (= {:slot 1 :block 0 :bit 31} (cs/outcome-slot codespace (fx/reg 0) :ch0-k16 16 14)))
      (is (= {:slot 2 :block 1 :bit 17} (cs/outcome-slot codespace (fx/reg 0) :ch0-k16 16 15)))
      (is (= {:slot 3 :block 0 :bit 31} (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 14)))
      (is (= {:slot 4 :block 1 :bit 17} (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 15)))
      (is (= {:slot 4 :block 1 :bit 31} (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 29)))
      (is (= {:slot 5 :block 2 :bit 17} (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 30)))
      (is (= {:slot 6 :block 0 :bit 17} (cs/outcome-slot codespace (fx/reg 0) :ch2-k1 1 0)))
      (doseq [k (range 31)]
        (let [{:keys [slot block bit]} (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 k)]
          (is (= (quot k 15) block) (str "k " k))
          (is (= (+ 3 block) slot) (str "slot k " k))
          (is (= (+ 17 (mod k 15)) bit) (str "bit k " k))))
      (is (thrown? Exception (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 -1)))
      (is (thrown? Exception (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 31)))
      (is (thrown? Exception (cs/outcome-slot codespace (fx/reg 0) :ch2-k1 1 1))))))

(deftest metadata-one-hot-replication-and-support-hysteresis
  (let [{:keys [codespace]} (fx/code-slots)]
    (testing "metadata bit layout one-hot blocks 1-4,5-8,9-12,13-16, active bit0"
      (doseq [active? [false true]
              conf [0.49 0.5 0.69 0.7 0.89 0.9 0.99]
              spr [0.6 0.5 0.21 0.2 0.06 0.05 0.01]
              regime [:stable :rising :falling :shock]
              family [:count :binary :categorical :continuous :binned]]
        (let [bits (cs/metadata-bits {:active? active? :confidence conf
                                      :surprise spr :regime regime :family family})]
          (is (= active? (contains? bits 0)))
          (is (= 1 (count (filter #(<= 1 % 4) bits))))
          (is (= 1 (count (filter #(<= 5 % 8) bits))))
          (is (= 1 (count (filter #(<= 9 % 12) bits))))
          (is (= 1 (count (filter #(<= 13 % 16) bits))))
          (is (every? #(<= 0 % 16) bits)))))
    (let [conf-bit (fn [c] (first (filter #(<= 1 % 4)
                                          (cs/metadata-bits {:confidence c}))))
          spr-bit (fn [s] (first (filter #(<= 5 % 8)
                                         (cs/metadata-bits {:surprise s}))))
          reg-bit (fn [r] (first (filter #(<= 9 % 12)
                                         (cs/metadata-bits {:regime r}))))
          fam-bit (fn [f] (first (filter #(<= 13 % 16)
                                         (cs/metadata-bits {:family f}))))]
      (is (= [1 2 3 4] (mapv conf-bit [0.49 0.5 0.7 0.9])))
      (is (= [5 6 7 8] (mapv spr-bit [0.6 0.5 0.2 0.05])))
      (is (= [9 10 11 12] (mapv reg-bit [:stable :rising :falling :shock])))
      (is (= [13 14 15 16] (mapv fam-bit [:count :binary :categorical :continuous])))
      (is (= (fam-bit :continuous) (fam-bit :binned))))
    (testing "metadata bits 0-16 replicate across all block slots of a channel"
      (let [m {:active? true :confidence 0.8 :surprise 0.1 :regime :rising :family :categorical}
            expected (cs/metadata-bits m)
            ;; updating one block slot of a multi-block channel replicates metadata
            c1 (cs/update-slot-meta codespace 3 m)
            b3 (meta-bits c1 3) b4 (meta-bits c1 4) b5 (meta-bits c1 5)]
        (is (= expected b3))
        (is (= b3 b4 b5))
        (is (= expected (meta-bits (cs/update-slot-meta codespace 2 m) 2))))
    (testing "slot-bits / slot-mask combine metadata and declared support bits"
      (let [c1 (cs/update-slot-meta codespace 1 {:active? true :confidence 0.8
                                                 :surprise 0.3 :regime :stable
                                                 :family :categorical})
            bits (cs/slot-bits c1 1)
            mask (cs/slot-mask c1 1)]
        (is (seq bits))
        (is (every? #(not (zero? (bit-and mask (bit-shift-left 1 (long %))))) bits))
        (is (= mask (reduce (fn [m bit] (bit-or (long m) (bit-shift-left 1 (long bit))))
                            0 bits)))
        (is (empty? (cs/slot-bits c1 999)))
        (is (= 0 (cs/slot-mask c1 999)))))
    (testing "support hysteresis .15 enter / .05 exit per declared bin"
      (let [m0 (vec (repeat 16 0.0))
            m14 (assoc m0 0 0.14)
            m16 (assoc m0 0 0.16)
            m06 (assoc m0 0 0.06)
            m04 (assoc m0 0 0.04)
            m15 (assoc m0 0 0.15)
            m05 (assoc m0 0 0.05)
            c0 codespace
            c1 (cs/update-support c0 (fx/reg 0) :ch0-k16 16 m14)
            c2 (cs/update-support c1 (fx/reg 0) :ch0-k16 16 m16)
            c3 (cs/update-support c2 (fx/reg 0) :ch0-k16 16 m06)
            c4 (cs/update-support c3 (fx/reg 0) :ch0-k16 16 m04)
            c5 (cs/update-support c4 (fx/reg 0) :ch0-k16 16 m15)
            c6 (cs/update-support c5 (fx/reg 0) :ch0-k16 16 m05)]
        (is (not (contains? (support-bits c1 1) 17)))
        (is (contains? (support-bits c2 1) 17))
        (is (contains? (support-bits c3 1) 17))
        (is (not (contains? (support-bits c4 1) 17)))
        (is (contains? (support-bits c5 1) 17))
        (is (not (contains? (support-bits c6 1) 17)))
        (is (not (contains? (support-bits c2 2) 17)))
        (is (not (contains? (support-bits c6 3) 17)))))
    (testing "K=31 category 30 maps to block2 slot5 bit17 only"
      (let [m (assoc (vec (repeat 31 0.0)) 30 0.16)
            c1 (cs/update-support codespace (fx/reg 0) :ch1-k31 31 m)]
        (is (contains? (support-bits c1 5) 17))
        (is (empty? (support-bits c1 4)))
        (is (empty? (support-bits c1 3)))))
    (testing "K=1 count declared bin updates slot6"
      (let [c1 (cs/update-support codespace (fx/reg 0) :ch2-k1 1 [0.16])
            c2 (cs/update-support c1 (fx/reg 0) :ch2-k1 1 [0.04])]
        (is (contains? (support-bits c1 6) 17))
        (is (not (contains? (support-bits c2 6) 17))))))))

(deftest deterministic-allocation-dedup-and-never-reuse
  (let [cs0 (cs/make-codespace {:capacity 8})
        reqs [{:kind :channel :region-id :region:0 :channel-id :b :block-index 1}
              {:kind :meta :region-id :region:1}
              {:kind :channel :region-id :region:0 :channel-id :b :block-index 0}
              {:kind :meta :region-id :region:0}
              {:kind :channel :region-id :region:0 :channel-id :a :block-index 0}]
        [cs1 allocs] (cs/allocate-requests cs0 reqs)
        by-key (into {} (map (fn [a] [(:key a) (:slot a)]) allocs))]
    (is (= 5 (count allocs)))
    (is (= 0 (get by-key (cs/request-key :meta :region:0 nil 0))))
    (is (= 1 (get by-key (cs/request-key :meta :region:1 nil 0))))
    (is (= 2 (get by-key (cs/request-key :channel :region:0 :a 0))))
    (is (= 3 (get by-key (cs/request-key :channel :region:0 :b 0))))
    (is (= 4 (get by-key (cs/request-key :channel :region:0 :b 1))))
    (is (= [0 1 2 3 4] (mapv :slot allocs)))
    (testing "duplicate request deduplicates without consuming a slot"
      (let [[cs2 a2] (cs/allocate-requests cs1 [{:kind :meta :region-id :region:0}])
            a (first a2)]
        (is (= 0 (:slot a)))
        (is (true? (:dedup? a)))
        (is (= cs1 cs2) "no new slot allocated")
        (is (= 5 (count (:slots cs2))))))
    (testing "tombstoned slots are never reused within a version"
      (let [cs2 (cs/tombstone-slot cs1 1 :kind :slot-retire)
            cs2b (cs/tombstone-slot cs2 1 :kind :slot-retire)
            [cs3 a3] (cs/allocate-requests cs2b [{:kind :meta :region-id :region:2}])]
        (is (true? (get-in cs2 [:slots 1 :tombstoned?])))
        (is (nil? (get-in cs2 [:owners (cs/request-key :meta :region:1 nil 0)])))
        (is (= (cs/request-key :meta :region:1 nil 0) (get-in cs2 [:tombstones 1])))
        (is (= cs2 cs2b))
        (is (= 5 (:slot (first a3))))
        (is (= 6 (count (:slots cs3))))))))

(deftest seed320-exhaustion-rollback-and-versioned-expansion
  (let [{:keys [state exhaustion]} (fx/code-exhaustion)
        cs0 (:codespace state)]
    (is (false? (:ok? exhaustion)))
    (is (= :region-code-space-exhausted (:error exhaustion)))
    (is (= 4 (:capacity cs0) ))
    (is (= 1 (:version cs0)))
    (is (= 4 (count (:slots cs0))))
    (is (= #{0 1 2 3} (set (keys (:slots cs0)))))
    (is (= 4 (count (:owners cs0))))
    (is (empty? (:tombstones cs0)))
    (let [{:keys [rollback expanded repair-error state-unchanged]} (fx/code-exhaustion)]
      (is (false? (:ok? rollback)))
      (is (= :region-code-space-exhausted (:error rollback)))
      (is (true? state-unchanged))
      (is (= :explicit-version-required (:error repair-error)))
      (is (true? (:threw? repair-error)))
      (let [es expanded]
        (is (map? es))
        (is (= 2 (get-in es [:codespace :version])))
        (is (= 8 (get-in es [:codespace :capacity])))
        (is (= 1 (:output-epoch es)))
        (is (every? #(get-in es [:codespace :slots % :tombstoned?]) [0 1 2 3]))
        (is (= #{4} (set (vals (get-in es [:codespace :owners])))))
        (is (= 1 (count (get-in es [:codespace :owners]))))
        (is (some #(and (= :code-space-expand (:kind %))
                        (= 1 (:tx-id %))
                        (= 2 (:code-space-version %))
                        (= {:code-space-version 1} (:from %))
                        (= {:code-space-version 2} (:to %))) (:ledger es)))
        (is (some #(and (= :slot-alloc (:kind %))
                        (= :ch3 (get-in % [:to :channel-id]))
                        (= 4 (get-in % [:to :slot]))) (:ledger es)))
        (is (some #(= :code-space-expand (:kind %)) (:remap-ledger es)))))
    (testing "expansion requires explicit strictly newer version"
      (is (= :invalid-code-space-version
             (error-of #(cs/expand-codespace cs0 {:capacity 8 :from-version 1
                                                  :requests [{:kind :channel :region-id (fx/reg 0)
                                                              :channel-id :ch3 :block-index 0}]}))))
      (is (= :invalid-code-space-version
             (error-of #(cs/expand-codespace cs0 {:version 1 :capacity 8 :from-version 1}))))
      (is (= :code-space-version-mismatch
             (error-of #(cs/expand-codespace cs0 {:version 2 :capacity 8 :from-version 0}))))
      (is (= :explicit-version-required
             (error-of #(cs/repair-without-version cs0 {})))))
    (testing "versioned expansion tombstones old slots and allocates new-version slots"
      (let [[cs' allocs] (cs/expand-codespace
                          cs0
                          {:version 2 :capacity 8 :from-version 1
                           :requests [{:kind :channel :region-id (fx/reg 0)
                                       :channel-id :ch3 :block-index 0}]})
            exp-entries (filter #(= :code-space-expand (:kind %)) (:ledger cs'))]
        (is (= 2 (:version cs')))
        (is (= 8 (:capacity cs')))
        (is (= 1 (count allocs)))
        (is (= 4 (:slot (first allocs))))
        (is (= 2 (get-in cs' [:slots 4 :version])))
        (is (= #{0 1 2 3} (set (keys (:tombstones cs')))))
        (is (every? #(= 1 (get-in cs' [:slots % :version])) [0 1 2 3]))
        (is (every? #(true? (get-in cs' [:slots % :tombstoned?])) [0 1 2 3]))
        (is (= #{4} (set (vals (:owners cs')))))
        (is (= 1 (count (:owners cs'))))
        (is (seq exp-entries))
        (is (some #(and (= {:code-space-version 1} (:from %))
                        (= {:code-space-version 2} (:to %))
                        (= 1 (:ledger-version %))
                        (= 2 (:code-space-version %)))
                  exp-entries))
        (testing "expanded state allocates further new version slot deterministically"
          (let [[cs'' a2] (cs/allocate-requests cs' [{:kind :meta :region-id :region:1}])]
            (is (= 5 (:slot (first a2))))
            (is (= 2 (get-in cs'' [:slots 5 :version])))))))))

(deftest tombstone-key-metadata-replication-and-declared-schema-errors
  (let [{:keys [codespace metadata metadata-codespace]} (fx/code-slots)
        expected (cs/metadata-bits metadata)]
    (testing "fixture metadata update replicates identically across multi-block slots"
      (is (= expected (meta-bits metadata-codespace 1)))
      (is (= expected (meta-bits metadata-codespace 2))
          "slot1 and slot2 are both blocks of ch0-k16")
      (is (= (meta-bits codespace 3) (meta-bits metadata-codespace 3))
          "other channel blocks are unaffected by ch0 update")
      (let [c1 (cs/update-slot-meta codespace 4 metadata)]
        (is (= expected (meta-bits c1 3)))
        (is (= expected (meta-bits c1 4)))
        (is (= expected (meta-bits c1 5)))
        (is (= (meta-bits codespace 1) (meta-bits c1 1))
            "ch0 blocks unaffected by ch1 update")))
    (testing "tombstone-key returns slot and records ledger/removes owner"
      (let [key (cs/request-key :channel (fx/reg 0) :ch0-k16 0)
            [cs1 slot] (cs/tombstone-key codespace key {:kind :slot-retire})
            [cs2 slot2] (cs/tombstone-key cs1 key {:kind :slot-retire})]
        (is (= 1 slot))
        (is (true? (get-in cs1 [:slots 1 :tombstoned?])))
        (is (nil? (get-in cs1 [:owners key])))
        (is (= key (get-in cs1 [:tombstones 1])))
        (is (some #(and (= :slot-retire (:kind %))
                        (= 1 (get-in % [:from :slot])))
                  (:ledger cs1)))
        (is (= cs1 cs2))
        (is (nil? slot2)))
      (let [[cs1 slot] (cs/tombstone-key codespace
                                         (cs/request-key :meta :missing nil 0)
                                         {:kind :slot-retire})]
        (is (nil? slot))
        (is (= codespace cs1))))
    (testing "declared schema validation rejects invalid K/missing support bins"
      (is (= :invalid-input
             (error-of #(input/validate-channel-schema
                         {:channel-id :bad :type :categorical :K 0
                          :prior [1.0] :support-bins [{:outcome 0}]}))))
      (is (= :invalid-input
             (error-of #(input/validate-channel-schema
                         {:channel-id :bad :type :categorical :K -3
                          :prior [1.0] :support-bins [{:outcome 0}]}))))
      (is (= :invalid-input
             (error-of #(input/validate-channel-schema
                         {:channel-id :bad :type :categorical :K 2
                          :prior [1.0 1.0]}))))
      (is (thrown? Exception (cs/outcome-slot codespace (fx/reg 0) :ch0-k16 16 16)))
      (is (map? (input/validate-channel-schema
                 {:channel-id :ok :type :count :K 1
                  :prior {:alpha 1.0 :beta 1.0}
                  :support-bins [{:lo 0 :hi :inf}]}))))))

(deftest codespace-cursor-index-and-restore-parity
  (let [cs0 (cs/make-codespace {:capacity 16})
        reqs (vec (for [i (range 4)]
                    {:kind :channel :region-id :region:0
                     :channel-id (keyword (str "ch" i)) :block-index 0}))
        [cs1 allocs] (cs/allocate-requests cs0 reqs)
        cs2 (cs/tombstone-slot cs1 1 :kind :slot-retire)
        [cs3 a3] (cs/allocate-requests cs2
                                       [{:kind :channel :region-id :region:0
                                         :channel-id :ch-new :block-index 0}])]
    (is (= [0 1 2 3] (mapv :slot allocs)))
    (is (= 4 (:slot (first a3))) "monotonic cursor skips tombstoned slots")
    ;; sparse externally reserved slot must not be skipped by cursor startup
    (let [sparse (assoc-in (assoc-in cs0 [:slots 5]
                                     {:slot 5 :key (cs/request-key :channel :region:9 :x 0)
                                      :version 1 :tombstoned? false})
                           [:owners (cs/request-key :channel :region:9 :x 0)] 5)
          [_ sp-allocs] (cs/allocate-requests sparse
                                               [{:kind :channel :region-id :region:0
                                                 :channel-id :ch0 :block-index 0}])]
      (is (= 0 (:slot (first sp-allocs))) "lowest-free semantics preserved"))
    ;; metadata index updates only affected channel blocks and survives restore
    (let [many (reduce (fn [cs i]
                         (let [[cs' _] (cs/allocate-requests
                                        cs [{:kind :channel :region-id (fx/reg i)
                                             :channel-id (keyword (str "c" i)) :block-index 0}
                                            {:kind :channel :region-id (fx/reg i)
                                             :channel-id (keyword (str "c" i)) :block-index 1}])]
                           cs'))
                       (cs/make-codespace {:capacity 128}) (range 30))
          slot (get-in many [:owners (cs/request-key :channel (fx/reg 3) (keyword "c3") 0)])
          m {:active? true :confidence 0.75 :surprise 0.25 :regime :rising :family :categorical}
          updated (cs/update-slot-meta many slot m)
          header (meta updated)
          restored (cp/roundtrip updated)
          restored-updated (cs/update-slot-meta restored slot m)]
      (is (= (meta-bits updated slot) (cs/metadata-bits m)))
      (is (some? header))
      (is (= (meta-bits updated (inc slot)) (cs/metadata-bits m)))
      (is (not (contains? (meta-bits updated (+ slot 2)) 0)))
      (is (= (:slots updated) (:slots restored)))
      (is (= (meta-bits restored-updated slot) (cs/metadata-bits m)))
      (is (= (meta-bits restored-updated (inc slot)) (cs/metadata-bits m))))))
