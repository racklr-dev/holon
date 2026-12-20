(ns holon.columns.connections-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.connections :as conn]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(deftest cell-query-helpers-accept-unsorted-long-arrays
  (testing "filter-segments-by-cell sorts and dedupes long-array cells"
    (let [c {:seg-cell (long-array [17 2 0 17 2 17])}
          ids (long-array [5 4 3 2 1 0])]
      (is (= [0 1 2 3 4 5]
             (vec (conn/filter-segments-by-cell c ids (long-array [17 2 0])))))
      (is (= [0 2 3 5]
             (vec (conn/filter-segments-by-cell c ids (long-array [17 17 0])))))
      (is (= [0 1 2 3 4 5]
             (vec (conn/filter-segments-by-cell c ids [17 2 0]))))))
  (testing "choose-best-segment-per-cell is order-independent"
    (let [c {:seg-cell (long-array [2 0 2 0])}]
      (is (= [1 2]
             (vec (conn/choose-best-segment-per-cell
                   c (long-array [2 0]) (long-array [0 1 2 3]) (long-array [1 5 3 4])))))))
  (testing "choose-best-segment-per-column is order-independent"
    (let [c {:seg-cell (long-array [2 0 2 0])}]
      (is (= [1 2]
             (vec (conn/choose-best-segment-per-column
                   c (long-array [2 0]) (long-array [0 1 2 3])
                   (long-array [1 5 3 4]) 2))))))
  (testing "cells-with-fewest-segments sorts long-array dead-cells"
    (let [c {:cell-seg-count (long-array [9 0 0 2])}]
      (is (= [3]
             (vec (conn/cells-with-fewest-segments
                   c (rng/make-rng 1) (long-array [0]) 4 (long-array [2 1]))))))))

(deftest map-segments-to-cells-skips-invalid-segment-ids
  (let [c {:seg-cell (long-array [5 6 -1 7])}]
    (is (= [5]
           (vec (conn/map-segments-to-cells c (long-array [-3 0 2 9])))))
    (is (= []
           (vec (conn/map-segments-to-cells c (long-array [])))))))

(deftest add-synapses-dedupes-presynaptic-bits-within-call
  (let [[c ids] (conn/create-segments (conn/empty-connections 2 16) [0])
        seg (aget ^longs ids 0)
        c (conn/add-synapses c seg [1 2 2 3 1] [0.5 0.5 0.6 0.7 0.8])
        cnt (fn [c s] (get (conn/map-segments-to-synapse-counts c [s]) s))]
    (is (= 3 (cnt c seg)) "duplicates within one call create one synapse each")
    (is (= 3 (aget ^longs (:potential (conn/activity c (long-array [1 2 3]) 0.0)) seg)))
    (let [c (conn/add-synapses c seg [2 4] [0.9 0.9])]
      (is (= 4 (cnt c seg)) "existing presynaptic bits are still skipped")
      (is (= 4 (aget ^longs (:potential (conn/activity c (long-array [1 2 3 4]) 0.0)) seg))))))

(deftest recycled-synapse-slots-avoid-capacity-growth
  (let [churned (fn []
                  (let [[c ids] (conn/create-segments (conn/empty-connections 2 2048) [0 1])
                        seg0 (aget ^longs ids 0)
                        seg1 (aget ^longs ids 1)
                        c (conn/add-synapses c seg0 (vec (range 1024))
                                             (vec (repeat 1024 0.6)))]
                    (is (= 1024 (:syn-cap c)))
                    (is (= 1024 (:syn-count c)))
                    ;; destroying seg0 frees all 1024 synapses onto the free list
                    [(conn/destroy-segment c seg0) seg1]))
        add-pre (vec (range 100 110))]
    (testing "add-synapses reuses free slots without doubling arrays"
      (let [[c seg1] (churned)
            c-add (conn/add-synapses c seg1 add-pre (vec (repeat 10 0.75)))]
        (is (= 1024 (:syn-cap c-add))
            "recycled slots should not force synapse array doubling")
        (is (= 1024 (:syn-count c-add))
            "reusing free slots keeps the high-water syn-count")
        (is (= 10 (get (conn/map-segments-to-synapse-counts c-add [seg1]) seg1)))
        (let [act (conn/activity c-add (long-array add-pre) 0.0)]
          (is (= 10 (aget ^longs (:potential act) seg1)))
          (is (= 10 (aget ^longs (:connected act) seg1))))))
    (testing "grow-synapses-to-sample reuses free slots without doubling arrays"
      (let [[c seg1] (churned)
            c-grow (conn/grow-synapses-to-sample
                    c (rng/make-rng 1) (long-array [seg1]) add-pre 10 0.5)]
        (is (= 1024 (:syn-cap c-grow))
            "grow-one reuses free slots without doubling")
        (is (= 1024 (:syn-count c-grow)))
        (is (= 10 (get (conn/map-segments-to-synapse-counts c-grow [seg1]) seg1)))))))

(defn- segment-synapses
  "Synapse ids on segment `seg` in list order, plus a count check."
  [c seg]
  (let [^longs sn (:syn-next c)
        ^longs sc (:seg-cell c)]
    (when (and (>= (long seg) 0) (< (long seg) (alength sc)) (>= (aget sc seg) 0))
      (let [cap (long (:syn-cap c))]
        (loop [e (aget ^longs (:seg-head c) seg) steps 0 acc [] seen #{}]
          (cond
            (< e 0) {:ids acc :count-check (= (count acc) (aget ^longs (:seg-syn-count c) seg))}
            (or (>= steps cap) (contains? seen e)) {:cycle true :ids acc}
            :else (recur (aget sn e) (inc steps) (conj acc e) (conj seen e))))))))

(defn- posting-list
  "Synapse ids in pre bit `pre`'s posting list in head-to-tail order."
  [c pre]
  (let [^longs spn (:syn-pre-next c)
        cap (long (:syn-cap c))]
    (loop [e (aget ^longs (:pre-head c) pre) steps 0 acc [] seen #{}]
      (cond
        (< e 0) acc
        (or (>= steps cap) (contains? seen e)) (throw (ex-info "cycle in posting list" {:pre pre :ids acc}))
        :else (recur (aget spn e) (inc steps) (conj acc e) (conj seen e))))))

(defn- derived-prev
  "The derived syn-pre-prev cache array for `c`."
  ^longs [c]
  ((ns-resolve 'holon.columns.connections 'pre-prev-array) c))

(defn- check-posting-invariants!
  "Assert segment lists, posting lists, and derived syn-pre-prev agree with
  every live synapse, and that every synapse is reachable exactly once from
  both."
  [c]
  (let [^longs sc (:seg-cell c)
        ^longs sp (:syn-pre c)
        ^longs spp (derived-prev c)
        ^longs sh (:seg-head c)
        ^longs sseg (:syn-seg c)
        seg-count (long (:seg-count c))
        syn-cap (long (:syn-cap c))
        syn-count (long (:syn-count c))
        ^longs phead (:pre-head c)
        phead-len (alength phead)]
    (is (some? spp) "derived syn-pre-prev is available")
    (is (= (alength spp) syn-cap) "syn-pre-prev matches syn-cap")
    (let [seg-entries (for [s (range seg-count)
                            :when (>= (aget sc s) 0)]
                        [s (segment-synapses c s)])
          live-ids (into #{}
                         (for [[_ m] seg-entries
                               e (:ids m)]
                           e))]
      (doseq [[s m] seg-entries]
        (is (not (:cycle m)) "segment synapse list has no cycle")
        (is (:count-check m) "seg-syn-count matches segment list length")
        (is (or (empty? (:ids m)) (= (aget sh s) (first (:ids m))))
            "seg-head is the first segment-list synapse")
        (doseq [e (:ids m)]
          (is (and (>= e 0) (< e syn-cap)) "segment synapse id in range")
          (is (< e syn-count) "live synapse below syn-count high-water mark")
          (is (= s (aget sseg e)) "syn-seg agrees with owning segment")
          (is (> (aget ^doubles (:syn-perm c) e) 0.0) "live synapse has positive permanence")))
      (let [posting-by-pre (loop [b 0 acc {}]
                             (if (< b phead-len)
                               (let [ids (posting-list c b)]
                                 (loop [xs ids prev -1]
                                   (when (seq xs)
                                     (let [e (first xs)]
                                       (is (= b (aget sp e)) "posting list presynaptic id")
                                       (is (= prev (aget spp e)) "syn-pre-prev matches previous link")
                                       (is (>= (aget sseg e) 0) "posting list holds only live synapses")
                                       (when (next xs)
                                         (is (= e (aget spp (second xs)))
                                             "next synapse's syn-pre-prev points back"))
                                       (recur (next xs) e))))
                                 (when (seq ids)
                                   (is (= (first ids) (aget phead b))
                                       "pre-head points to posting-list head")
                                   (is (= -1 (aget spp (first ids)))
                                       "posting-list head has no predecessor"))
                                 (recur (inc b) (assoc acc b (set ids))))
                               acc))
            posting-all (reduce into #{} (vals posting-by-pre))]
        (is (= live-ids posting-all) "every live synapse is in exactly one posting list")
        (is (= (count posting-all) (reduce + (map count (vals posting-by-pre))))
            "no synapse appears in more than one posting list")
        (doseq [e live-ids]
          (is (contains? (get posting-by-pre (aget sp e) #{}) e)
              "syn-pre points to the posting list that owns it"))))))

(deftest posting-lists-stay-consistent-and-rebuild-from-legacy-conn
  (testing "grow, adjust, destroy, and reuse preserve segment and posting lists"
    (let [c0 (conn/empty-connections 8 16)
          [c1 ids] (conn/create-segments c0 [0 1 2 3])
          all-ids (long-array (vec ids))
          c2 (conn/grow-synapses-to-sample c1 (rng/make-rng 5) all-ids
                                           (long-array [0 1 2 3 4 5]) 3 0.5)
          _ (check-posting-invariants! c2)
          c3 (conn/adjust-synapses c2 all-ids (long-array [0 1]) 0.1 -1.0)
          _ (check-posting-invariants! c3)
          c4 (conn/destroy-segment c3 (aget ^longs ids 1))
          _ (check-posting-invariants! c4)
          c5 (conn/grow-synapses-to-sample c4 (rng/make-rng 6) all-ids (long-array [0 2 4 6]) 2 0.3)
          _ (check-posting-invariants! c5)
          c6 (conn/adjust-active-synapses c5 all-ids (long-array [0]) -0.9)
          _ (check-posting-invariants! c6)]
      ;; after removals, destroyed slots are reusable and lists stay valid
      (is (<= (long (:syn-count c6)) (long (:syn-cap c6))))
      (is (pos? (count (segment-synapses c6 0))))))
  (testing "a connection with no cached reverse links unlinks identically"
    (let [build (fn []
                  (let [[c ids] (conn/create-segments (conn/empty-connections 8 16) [0 1 2 3 4])
                        c (reduce (fn [c i]
                                    (conn/add-synapses c i [0 (+ 1 i)] [0.5 0.5]))
                                  c (vec ids))]
                    [c (long-array (vec ids))]))
          [fresh segs] (build)
          [legacy _] (build)
          active (long-array [0])
          op (fn [c]
               (let [c1 (conn/adjust-synapses c segs active 0.1 -0.7)
                     c2 (conn/adjust-active-synapses c1 segs (long-array [0 1]) -0.6)
                     c3 (conn/destroy-segment c2 2)
                     c4 (conn/grow-synapses-to-sample c3 (rng/make-rng 9) segs
                                                      (long-array [0 2 3 4 5]) 2 0.4)]
                 c4))
          a (op fresh)
          b (op legacy)]
      (check-posting-invariants! b)
      (is (= (vec (derived-prev a)) (vec (derived-prev b))))
      (doseq [k [:seg-count :syn-count :syn-cap :syn-free-head :pre-head
                 :seg-cell :seg-head :seg-syn-count :syn-pre :syn-perm :syn-next
                 :syn-seg :syn-pre-next]]
        (let [va (get a k) vb (get b k)]
          (is (= (if (number? va) va (vec va))
                 (if (number? vb) vb (vec vb)))
              (str "legacy rebuild matches fresh for " k))))
      (let [aa (conn/activity a (long-array [0 1 2 3 4 5]) 0.5)
            bb (conn/activity b (long-array [0 1 2 3 4 5]) 0.5)]
        (is (= (vec (:potential aa)) (vec (:potential bb))))
        (is (= (vec (:connected aa)) (vec (:connected bb))))))))

(deftest grow-one-matches-reference-selection-and-restores-mask-stamp
  (let [[c1 ids] (conn/create-segments (conn/empty-connections 8 32) [0 1 2])
        seg0 (aget ^longs ids 0)
        seg1 (aget ^longs ids 1)
        seg2 (aget ^longs ids 2)
        c2 (-> c1
               (conn/add-synapses seg0 [1 3 5] [0.4 0.4 0.4])
               (conn/add-synapses seg1 [2] [0.4]))
        cands (long-array [0 2 3 4 5 6 7 8])
        max-news {seg0 4 seg1 5 seg2 3}
        segs (long-array [seg0 seg1 seg2])
        r-expect (rng/make-rng 17)
        r-actual (rng/make-rng 17)
        existing (fn [c seg]
                   (set (map (fn [e] (aget ^longs (:syn-pre c) e))
                             (:ids (segment-synapses c seg)))))
        ref-pick (fn [c seg max-new]
                   (let [have (existing c seg)
                         cand-vec (vec cands)
                         avail (filterv (fn [pre] (not (contains? have (long pre)))) cand-vec)]
                     (rng/sample-vector r-expect avail (min max-new (count avail)))))
        p0 (ref-pick c2 seg0 4)
        p1 (ref-pick c2 seg1 5)
        p2 (ref-pick c2 seg2 3)
        mask-before (vec (:mask c2))
        stamp-before (vec (:stamp c2))
        c3 (conn/grow-synapses-to-sample c2 r-actual segs cands max-news 0.3)]
    (is (= mask-before (vec (:mask c3)))
        "grow-one restores the exact mask scratch contents")
    (is (= stamp-before (vec (:stamp c3)))
        "grow-one leaves the stamp counter untouched")
    (is (= (rng/state r-expect) (rng/state r-actual)))
    (letfn [(pre-list [c seg]
              (mapv (fn [e] (aget ^longs (:syn-pre c) e))
                    (:ids (segment-synapses c seg))))
            (expected-list [old-list pick]
              (vec (concat (reverse pick) old-list)))]
      (is (= (expected-list [5 3 1] p0) (pre-list c3 seg0)))
      (is (= (expected-list [2] p1) (pre-list c3 seg1)))
      (is (= (expected-list [] p2) (pre-list c3 seg2))))
    (check-posting-invariants! c3)
    ;; native activity still accepts the mask after grow-one touched it
    (let [act (conn/activity c3 cands 0.3)]
      (is (= (alength ^longs (:potential act)) (long (:seg-count c3)))))))

(deftest remove-synapse-unlinks-head-middle-and-tail-o1
  (let [build (fn []
                (let [[c ids] (conn/create-segments (conn/empty-connections 8 16) [0 1 2 3])
                      c (reduce (fn [c i]
                                  ;; two synapses per segment: shared pre=0 and a unique pre
                                  (conn/add-synapses c i [0 (+ i 1)] [0.5 0.5]))
                                c (vec ids))]
                  [c (long-array (vec ids))]))
        posting0 (fn [c] (posting-list c 0))]
    (testing "interior segment removal unlinks a middle posting-list synapse"
      (let [[c ids] (build)]
        (is (= 4 (count (posting0 c))))
        (let [c1 (conn/destroy-segment c (aget ids 1))]
          (check-posting-invariants! c1)
          (is (= 3 (count (posting0 c1)))))))
    (testing "newest segment removal unlinks the posting-list head"
      (let [[c ids] (build)
            c1 (conn/destroy-segment c (aget ids 3))]
        (check-posting-invariants! c1)
        (is (= 3 (count (posting0 c1))))
        (is (= (aget ids 3) (aget ids 3)))))
    (testing "oldest segment removal unlinks the posting-list tail"
      (let [[c ids] (build)
            c1 (conn/destroy-segment c (aget ids 0))]
        (check-posting-invariants! c1)
        (is (= 3 (count (posting0 c1))))))
    (testing "adjust-active unlinks synapses on the removal path"
      (let [[c _] (build)
            c1 (conn/adjust-active-synapses c (long-array [0 2]) (long-array [0 1 2]) -0.9)]
        (check-posting-invariants! c1)
        (is (= 2 (count (posting0 c1))))))
    (testing "adding a synapse updates head and old head's prev link"
      (let [[c ids] (build)
            c1 (conn/destroy-segment c (aget ids 1))
            [c1b ids2] (conn/create-segments c1 [4])
            seg4 (aget ^longs ids2 0)
            c2 (conn/add-synapses c1b seg4 [0] [0.6])]
        (check-posting-invariants! c2)
        (is (= 4 (count (posting0 c2))))
        (is (= (aget ^longs (:seg-head c2) seg4) (first (posting0 c2)))
            "new synapse becomes posting-list head")))))

;; --- microbench probe ------------------------------------------------------------------------

(defn- bench-us [f warm n]
  (dotimes [_ warm] (f))
  (let [ts (double-array n)]
    (dotimes [i n]
      (let [t0 (System/nanoTime)]
        (f)
        (aset ts i (/ (double (- (System/nanoTime) t0)) 1000.0))))
    (let [s (java.util.Arrays/copyOf ts (int n))]
      (java.util.Arrays/sort s)
      {:min-us (aget s 0) :median-us (aget s (quot n 2))})))

(defn bench-grow-remove
  "Opt-in microbench probe for grow-one and O(1) posting-list unlink.
  Not part of the test run; call from the REPL or via -e."
  []
  (let [nc 256
        inp 64
        build-grow-state (fn []
                           (let [[c1 ids] (conn/create-segments (conn/empty-connections nc inp) (range nc))]
                             (reduce (fn [c id]
                                       (conn/add-synapses c id (range 0 inp 2) (vec (repeat 32 0.5))))
                                     c1 (vec ids))))
        states (vec (repeatedly 12 build-grow-state))
        idx (atom 0)
        grow-cands (long-array (range inp))
        segs (long-array (range nc))
        grow-time (bench-us
                   (fn []
                     (let [i (mod (swap! idx inc) (count states))]
                       (conn/grow-synapses-to-sample (nth states i) (rng/make-rng 3)
                                                     segs grow-cands 8 0.3)))
                   2 10)
        [skip-c1 skip-ids] (conn/create-segments (conn/empty-connections nc inp) (range nc))
        skip-c2 (reduce (fn [c id]
                          (conn/add-synapses c id (range inp) (vec (repeat inp 0.5))))
                        skip-c1 (vec skip-ids))
        skip-time (bench-us
                   (fn [] (conn/grow-synapses-to-sample skip-c2 (rng/make-rng 3)
                                                        segs grow-cands 8 0.3))
                   20 100)
        build-remove-state (fn []
                             (let [n 1000
                                   [c1 ids] (conn/create-segments (conn/empty-connections n 8) (range n))
                                   c (reduce (fn [c id]
                                               (conn/add-synapses c id [0] [0.5]))
                                             c1 (vec ids))]
                               [c (long-array (vec ids))]))
        remove-states (vec (repeatedly 9 build-remove-state))
        ridx (atom 0)
        remove-time (bench-us
                     (fn []
                       (let [[c rs] (nth remove-states (mod (swap! ridx inc) 9))]
                         (conn/adjust-synapses c rs (long-array [7]) 0.1 -1.0)))
                     1 8)
        destroy-states (vec (repeatedly 9 #(first (build-remove-state))))
        didx (atom 0)
        destroy-time (bench-us
                      (fn []
                        (let [c (nth destroy-states (mod (swap! didx inc) 9))]
                          (conn/destroy-segments-for-cells c (range 1000))))
                      1 8)]
    {:grow grow-time
     :grow-skip-existing skip-time
     :remove-adjust remove-time
     :remove-destroy destroy-time}))

(deftest syn-capacity-growth-initializes-new-pre-prev-tail-to-minus-one
  (let [[c ids] (conn/create-segments (conn/empty-connections 2 2048) [0])
        seg (aget ^longs ids 0)
        c (conn/add-synapses c seg (vec (range 1025))
                             (vec (repeat 1025 0.6)))
        ^longs spp (derived-prev c)]
    (is (= 2048 (:syn-cap c)))
    (is (every? #(= -1 (aget spp %)) (range 1025 2048))
        "grown syn-pre-prev tail slots initialize to the -1 sentinel")
    (is (= -1 (aget spp 1024)))))

(deftest grow-synapses-duplicate-seg-ids-keeps-unique-synapses
  (let [[c ids] (conn/create-segments (conn/empty-connections 2 16) [0])
        seg (aget ^longs ids 0)
        c1 (conn/add-synapses c seg [1 2] [0.5 0.5])
        c2 (conn/grow-synapses-to-sample c1 (rng/make-rng 1)
                                         (long-array [seg seg])
                                         (long-array [1 2 3 4]) 2 0.5)
        pre-list (mapv (fn [e] (aget ^longs (:syn-pre c2) e))
                       (:ids (segment-synapses c2 seg)))]
    (is (= 4 (count pre-list)) "duplicate seg-ids do not add duplicate synapses")
    (is (= 4 (count (set pre-list))))
    (is (= #{1 2 3 4} (set pre-list)))
    (check-posting-invariants! c2)))

(deftest grow-one-skips-out-of-range-candidates
  (let [c0 (conn/empty-connections 1 4)
        [c1 segs] (conn/create-segments c0 [0])
        c2 (conn/grow-synapses-to-sample c1 (rng/make-rng 2) segs
                                         (long-array [-5 1 9 2]) 4 0.3)
        pres (for [e (range (:syn-count c2))]
               (aget ^longs (:syn-pre c2) (long e)))]
    (is (= #{1 2} (set pres))
        "out-of-range candidates are skipped, in-range unseen kept")
    (is (= 2 (:syn-count c2))))
  (let [c0 (conn/empty-connections 1 4)
        [c1 segs] (conn/create-segments c0 [0])
        c2 (conn/grow-synapses-to-sample c1 (rng/make-rng 2) segs
                                         (long-array [-1 4 100]) 4 0.3)]
    (is (= 0 (:syn-count c2)))
    (is (= -1 (aget ^longs (:seg-head c2) (long (first segs)))))))

(deftest segment-cap-lru-pruning
  (let [c0 (conn/empty-connections 2 4)
        [c1 ids] (conn/create-segments c0 [0 0 0 1])
        [s0 s1 s2 s3] (vec ids)
        c2 (-> c1
               (conn/touch-segments! [s0] 5)
               (conn/touch-segments! [s1] 1)
               (conn/touch-segments! [s2] 3)
               (conn/touch-segments! [s3] 2))
        [c3 ev1] (conn/prune-segments-per-cell c2 2 [0])]
    (is (= [s1] ev1) "least-recently-used segment on cell 0 evicted")
    (is (= 2 (aget ^longs (:cell-seg-count c3) 0)))
    (is (= 1 (aget ^longs (:cell-seg-count c3) 1)))
    (is (= -1 (aget ^longs (:seg-cell c3) (long s1))))
    (is (>= (aget ^longs (:seg-cell c3) (long s0)) 0))
    (let [[c4 ev2] (conn/prune-segments-per-cell c3 1)]
      (is (= [s2] ev2) "next LRU on cell 0 evicted; cell 1 keeps only segment")
      (is (= 1 (aget ^longs (:cell-seg-count c4) 0)))
      (is (= 1 (aget ^longs (:cell-seg-count c4) 1)))
      (is (= -1 (aget ^longs (:seg-cell c4) (long s2)))))))


(defn- segment-link-errors
  "Check segment free-list, per-cell doubly linked lists and counts agree
  with seg-cell for all live/dead segments below seg-count."
  [c]
  (let [n (long (:seg-count c))
        sc (:seg-cell c)
        sh (:seg-head c)
        fh (:seg-free-head c)
        csh (:cell-seg-head c)
        scp (:seg-cell-prev c)
        scn (:seg-cell-next c)
        ncell (long (:num-cells c))
        csc (:cell-seg-count c)
        errs (atom [])
        err (fn [label data] (swap! errs conj [label data]))]
    (when-not (and fh (= 1 (alength ^longs fh)))
      (err :seg-free-head fh))
    (when-not (and csh (= ncell (alength ^longs csh)))
      (err :cell-seg-head (some-> csh alength)))
    (when-not (and scp (= (alength ^longs scp) (alength ^longs sc))
                   scn (= (alength ^longs scn) (alength ^longs sc)))
      (err :cell-link-arrays (some-> scp alength)))
    (let [dead (set (for [i (range n) :when (< (aget ^longs sc i) 0)] i))]
      (let [free (loop [id (long (if fh (aget ^longs fh 0) -1))
                        seen #{} steps 0]
                   (cond
                     (= id -1) {:seen seen :bad? false}
                     (or (< id -1) (>= id n) (>= steps n) (contains? seen id))
                     {:seen seen :bad? true :id id}
                     (< (aget ^longs sc id) 0)
                     (recur (long (aget ^longs sh id)) (conj seen id) (inc steps))
                     :else {:seen seen :bad? true :live id}))]
      (when (or (:bad? free) (not= dead (:seen free)))
        (err :free-list {:dead (sort dead) :free (sort (:seen free))
                         :bad? (:bad? free)}))))
    (let [live (set (for [i (range n) :when (>= (aget ^longs sc i) 0)] i))
          visited (atom #{})]
      (doseq [cell (range ncell)]
        (let [walk (loop [id (aget ^longs csh cell) prev -1 seen [] steps 0]
                     (if (< (long id) 0)
                       {:seen seen :ok? true}
                       (if (or (>= (long steps) (inc n))
                               (contains? @visited (long id)))
                         {:seen seen :ok? false :id id}
                         (do
                           (swap! visited conj (long id))
                           (if (or (>= (long id) n)
                                   (not= (aget ^longs sc (long id)) cell)
                                   (not= (aget ^longs scp (long id)) prev))
                             {:seen seen :ok? false :id id :cell cell :prev prev}
                             (recur (aget ^longs scn (long id)) (long id)
                                    (conj seen (long id)) (inc steps)))))))]
          (when-not (:ok? walk) (err :cell-walk {:cell cell :walk walk}))
          (when (not= (long (aget ^longs csc cell)) (count (:seen walk)))
            (err :cell-count {:cell cell :count (aget ^longs csc cell)
                              :seen (count (:seen walk))}))))
      (when (not= live @visited)
        (err :live-coverage {:missing (sort (remove @visited live))
                             :extra (sort (remove live @visited))})))
    @errs))

(deftest segment-free-list-reuses-slots-and-tracks-cell-links
  (let [c0 (conn/empty-connections 2 8)
        [c1 ids] (conn/create-segments c0 [0 0 1])
        [s0 s1 s2] (vec ids)
        c2 (conn/destroy-segment c1 s1)]
    (is (= [] (segment-link-errors c1)))
    (is (= [] (segment-link-errors c2)))
    (is (= -1 (aget ^longs (:seg-cell c2) (long s1))))
    (let [[c3 ids2] (conn/create-segments c2 [0])
          re (aget ^longs ids2 0)]
      (is (= s1 re) "destroyed segment slot is reused from the free list")
      (is (= 3 (long (:seg-count c3))) "slot reuse does not grow seg-count")
      (is (= [] (segment-link-errors c3))
          "reused segment is linked back into its cell list")
      (is (= [s1 s0] (vec (loop [id (aget ^longs (:cell-seg-head c3) 0) out []]
                            (if (>= id 0)
                              (recur (aget ^longs (:seg-cell-next c3) id) (conj out id))
                              out))))
          "cell list holds every live segment on that cell once"))
    (let [c4 (-> (conn/destroy-segment c2 s0)
                 (conn/destroy-segment s2))
          [c5 ids3] (conn/create-segments c4 [1 0])]
      (is (= #{s0 s2} (set (vec ids3))))
      (is (= 3 (long (:seg-count c5))))
      (is (= [] (segment-link-errors c5))))))

(deftest segment-cap-prune-uses-free-list-and-per-cell-lists
  (let [c0 (conn/empty-connections 2 8)
        [c1 ids] (conn/create-segments c0 [0 0 0 1 1])
        [s0 s1 s2 s3 s4] (vec ids)
        c2 (-> c1
               (conn/touch-segments! [s0] 5)
               (conn/touch-segments! [s1] 1)
               (conn/touch-segments! [s2] 3)
               (conn/touch-segments! [s3] 4)
               (conn/touch-segments! [s4] 2))
        [c3 ev] (conn/prune-segments-per-cell c2 1)]
    (is (= [s1 s2 s4] (sort ev)) "per-cell LRU victims")
    (is (= [] (segment-link-errors c3)))
    (is (every? #(= -1 (aget ^longs (:seg-cell c3) (long %))) ev))
    (is (= 1 (aget ^longs (:cell-seg-count c3) 0)))
    (is (= 1 (aget ^longs (:cell-seg-count c3) 1)))
    (let [[c4 ids2] (conn/create-segments c3 [0 1])]
      (is (= 5 (long (:seg-count c4)))
          "evicted slots are reused without growing seg-count")
      (is (every? #(contains? (set ev) (long %)) (vec ids2)))
      (is (= [] (segment-link-errors c4))))))

(deftest segment-free-list-long-run-bounds-and-links
  (let [n-cells 8
        cap 2
        c0 (conn/empty-connections n-cells 8)
        c-end (loop [c c0 i 0]
                (if (< i 400)
                  (let [cell (mod i n-cells)
                        cnt (aget ^longs (:cell-seg-count c) cell)
                        c (if (>= cnt cap)
                            (first (conn/prune-segments-per-cell c (dec cap) [cell]))
                            c)
                        [c ids] (conn/create-segments c [cell])
                        c (conn/touch-segments! c ids i)]
                    (recur c (inc i)))
                  c))]
    (is (= [] (segment-link-errors c-end)))
    (is (<= (long (:seg-count c-end)) (* n-cells cap))
        "long-run churn recycles slots instead of growing seg-count")
    (doseq [cell (range n-cells)]
      (is (<= (long (aget ^longs (:cell-seg-count c-end) cell)) cap)))
    (let [c-reused (first (conn/create-segments
                           (conn/destroy-segment
                            c-end (aget ^longs (:cell-seg-head c-end) 0))
                           [0]))]
      (is (= [] (segment-link-errors c-reused))))))


(deftest connections-segment-free-list-perf-hook
  (let [n-cells 512
        c0 (conn/empty-connections n-cells 8)
        c1 (first (conn/create-segments c0 (range n-cells)))
        n 2000
        t0 (System/nanoTime)
        c2 (loop [c c1 i 0]
             (if (< i n)
               (let [cell (mod i n-cells)
                     c (conn/destroy-segment c cell)
                     [c _] (conn/create-segments c [cell])]
                 (recur c (inc i)))
               c))
        per-op (/ (- (System/nanoTime) t0) 1.0e6 (double n))]
    (is (= n-cells (long (:seg-count c2)))
        "destroy+create churn reuses segment slots without growing")
    (println (format "connections segment destroy+create: %.4f ms/op" (double per-op)))
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (< per-op 1.0)
          (str "segment free-list reuse should stay under 1ms/op, was " per-op)))))
