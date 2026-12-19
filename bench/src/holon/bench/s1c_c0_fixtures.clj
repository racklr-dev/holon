(ns holon.bench.s1c-c0-fixtures
  "Frozen C0 fixtures/generators for rows 5b/8b and cross-domain adapters.
  Domain-specific names live only in this bench namespace; engine receives
  generic opaque IDs/values."
  (:require [clojure.edn :as edn]
            [holon.region.state :as st]
            [holon.region.ids :as ids]
            [holon.region.affinity :as aff]
            [holon.region.lifecycle :as life]
            [holon.region.codespace :as cs]
            [holon.region.belief :as belief]
            [holon.region.schema :as schema]
            [holon.region.decision :as decision]
            [holon.region.input :as input]
            [holon.region.provenance :as provenance]
            [holon.region.checkpoint :as checkpoint]
            [holon.region.calibration :as cal]
            [holon.rng :as rng]
            [holon.bench.spatial-eval :as ev]))

(defn col [i] (ids/col-id i))
(defn reg [i] (ids/region-id i))
(defn run-events [state evs] (reduce st/commit state evs))
(defn run-empty [state n] (run-events state (repeat n {})))
(defn cols [n]
  (mapv (fn [i] {:id (col i) :atom (keyword (str "a" i)) :slice [i]}) (range n)))
(defn complete-edges [members a active?]
  (vec (for [i (range (count members)) j (range (inc i) (count members))]
         [(nth members i) (nth members j) {:a a :active? active? :last 1}])))
(defn cross-edges [as bs a active?]
  (vec (for [x as y bs]
         (if (neg? (compare (pr-str x) (pr-str y)))
           [x y {:a a :active? active? :last 1}]
           [y x {:a a :active? active? :last 1}]))))
(defn channel-binary [K]
  {:type :binary :K K :prior {:alpha 1.0 :beta 1.0}
   :support-bins (mapv (fn [i] {:outcome i}) (range K))})
(defn channel-count [K]
  {:type :count :K (or K 1) :prior {:alpha 1.0 :beta 1.0}
   :support-bins [{:lo 0 :hi :inf}]})

;; --- Row 5b ----------------------------------------------------------------

(defn col-window-boundary-events []
  (concat
   [{:observations (mapv (fn [i] {:entity-id (nth [:a0 :a1 :a2 :a3 :a4] i) :features [i]})
                         (range 5))}]
   (repeat 18 {})
   [{:observations [{:entity-id :a0 :features [0]}
                    {:entity-id :a1 :features [1]}
                    {:entity-id :a3 :features [3]}]}
    {:observations [{:entity-id :a2 :features [2]}
                    {:entity-id :a4 :features [4]}]}
    {:observations [{:entity-id :a2 :features [2]}]}]
   (repeat 238 {})))

(defn col-window-boundary []
  (let [states (reductions st/commit (st/make-state {:seed 101}) (col-window-boundary-events))]
    {:states states
     :at (fn [t] (nth states t))}))

(defn col-property-events [seed]
  (let [r (rng/make-rng seed)
        atoms [:b0 :b1 :b2 :b3 :b4 :b5 :b6 :b7]]
    (concat
     (for [t (range 1 291)]
       (let [k (+ 1 (rng/next-int! r 2))]
         (loop [chosen #{}]
           (if (>= (count chosen) k)
             {:observations (mapv (fn [idx] {:entity-id (nth atoms idx) :features [idx]})
                                  (sort chosen))}
             (let [idx (rng/next-int! r 8)]
               (if (contains? chosen idx) (recur chosen) (recur (conj chosen idx))))))))
     (repeat 210 {}))))

(defn run-col-property [seed]
  (run-events (st/make-state {:seed seed}) (col-property-events seed)))

;; --- Row 8b affinity -------------------------------------------------------

(defn two-cols [] [{:id (col 0) :atom :c0} {:id (col 1) :atom :c1}])

(defn aff-evict []
  (let [s0 (st/make-state {:seed 201 :initial-columns (two-cols)
                           :initial-edges {[(col 0) (col 1)] {:a 0.105 :active? true :last 1}}})
        states (reductions st/commit s0 (repeat 100 {}))]
    {:states states :s68 (nth states 68) :s69 (nth states 69) :s100 (nth states 100)}))

(defn aff-promote []
  (let [s0 (st/make-state {:seed 202 :initial-columns (two-cols)
                           :initial-edges {[(col 0) (col 1)] {:a 0.35 :active? false :last 1}}})
        states (reductions st/commit s0 (repeat 60 {}))]
    {:states states :s19 (nth states 19) :s20 (nth states 20) :s60 (nth states 60)}))

(defn aff-promote-reset []
  (let [s0 (st/make-state {:seed 203 :initial-columns (two-cols)
                           :initial-edges {[(col 0) (col 1)] {:a 0.302 :active? false :last 1}}})
        states (reductions st/commit s0 (repeat 50 {}))]
    {:states states :s7 (nth states 7) :s8 (nth states 8) :s50 (nth states 50)}))

(defn aff-reschedule []
  (let [s0 (st/make-state {:seed 204 :initial-columns (two-cols)
                           :initial-edges {[(col 0) (col 1)] {:a 0.105 :active? true :last 1}}})
        evs (mapv (fn [t] (if (= t 55)
                            {:hints {:affinity {[(col 0) (col 1)] 0.5}}}
                            {}))
                  (range 1 101))
        states (reductions st/commit s0 evs)]
    {:states states :s55 (nth states 55) :s100 (nth states 100)}))

(defn aff-lifecycle-graph []
  (let [cs4 (cols 4)
        edges (complete-edges (mapv col (range 4)) 0.35 false)
        s0 (st/make-state {:seed 205 :initial-columns cs4 :initial-edges edges})
        states (reductions st/commit s0 (repeat 80 {}))]
    {:states states :s19 (nth states 19) :s20 (nth states 20)
     :s68 (nth states 68) :s69 (nth states 69) :s80 (nth states 80)}))

;; --- Row 8b lifecycle ------------------------------------------------------

(defn life-birth-basic []
  (let [c8 (mapv col (range 8))
        e (complete-edges (take 4 c8) 0.9 true)
        s (run-empty (st/make-state {:seed 301 :initial-columns (cols 8) :initial-edges e}) 60)]
    {:state s}))

(defn life-birth-interrupt []
  (let [c4 (mapv col (range 4))
        e (complete-edges c4 0.305 true)
        s (run-empty (st/make-state {:seed 302 :initial-columns (cols 8) :initial-edges e}) 100)]
    {:state s}))

(defn split-edges-303 []
  (let [c8 (mapv col (range 8))]
    (vec (concat (complete-edges (take 4 c8) 0.8 true)
                 (complete-edges (drop 4 c8) 0.8 true)
                 (cross-edges (take 4 c8) (drop 4 c8) 0.10 false)))))

(defn life-split-basic []
  (let [c8 (mapv col (range 8))
        chs {:ch-a (channel-binary 2) :ch-b (channel-binary 2) :ch-c (channel-binary 2)}
        s0 (st/make-state {:seed 303 :initial-columns (cols 8) :initial-edges (split-edges-303)
                           :initial-regions [{:id (reg 0) :members c8 :channels chs
                                              :channel-provenance {:ch-a #{(col 0) (col 1)}
                                                                   :ch-b #{(col 4) (col 5)}
                                                                   :ch-c #{(col 1) (col 4)}}}
                                             ]
                           :initial-split-counters {0 99}})
        states (reductions st/commit s0 (repeat 120 {}))]
    {:states states :s99 (nth states 99) :s100 (nth states 100) :s120 (nth states 120)}))

(defn life-split-k3 []
  (let [c12 (mapv col (range 12))
        e (vec (mapcat (fn [blk] (complete-edges blk 0.8 true))
                       [(take 4 c12) (subvec c12 4 8) (drop 8 c12)]))
        e (into e (for [i (range 12) j (range (inc i) 12)
                        :let [gi (quot i 4) gj (quot j 4)]
                        :when (not= gi gj)]
                    [(col i) (col j) {:a 0.10 :active? false :last 1}]))
        s0 (st/make-state {:seed 304 :initial-columns (cols 12) :initial-edges e
                           :initial-regions [{:id (reg 0) :members c12}]
                           :initial-split-counters {0 99}})
        s (run-empty s0 100)]
    {:state s}))

(defn life-split-ineligible-small []
  (let [c8 (mapv col (range 8))
        e (vec (concat (complete-edges (take 3 c8) 0.8 true)
                       (complete-edges (drop 3 c8) 0.8 true)
                       (cross-edges (take 3 c8) (drop 3 c8) 0.10 false)))
        s0 (st/make-state {:seed 305 :initial-columns (cols 8) :initial-edges e
                           :initial-regions [{:id (reg 0) :members c8}]})]
    {:state (run-empty s0 150)}))

(defn life-merge-basic []
  (let [c8 (mapv col (range 8))
        a (take 4 c8) b (drop 4 c8)
        e (vec (concat (complete-edges a 0.8 true) (complete-edges b 0.8 true)
                       (cross-edges a b 0.6 true)))
        shared (channel-count 1)
        incomp-a {:type :categorical :K 4 :prior [1 1 1 1]
                  :support-bins (mapv (fn [i] {:outcome i}) (range 4))}
        incomp-b {:type :categorical :K 5 :prior [1 1 1 1 1]
                  :support-bins (mapv (fn [i] {:outcome i}) (range 5))}
        head-a (assoc (decision/make-head {:option-values [1.0 0.0] :visits 10})
                      :schema schema/decision-schema)
        head-b (decision/make-head {:option-values [0.0 1.0] :visits 30})
        head-bad-a (decision/make-head
                    {:option-values [1.0 0.0] :visits 5
                     :schema {:schema-version 1 :type :inert-decision-head :options [:o0 :o1]
                              :option-dim 2 :feature-width 40}})
        head-bad-b (decision/make-head
                    {:option-values [0.0 1.0] :visits 7
                     :schema {:schema-version 1 :type :inert-decision-head :options [:o0 :o1]
                              :option-dim 2 :feature-width 41}})
        s0 (st/make-state {:seed 306 :initial-columns (cols 8) :initial-edges e
                           :initial-regions
                           [{:id (reg 0) :members a :decision-head head-a
                             :channels {:ch-shared (merge shared {:sum-counts 3.0 :exposure 2.0})
                                        :ch-incompat incomp-a}}
                            {:id (reg 1) :members b :decision-head head-b
                             :channels {:ch-shared (merge shared {:sum-counts 5.0 :exposure 4.0})
                                        :ch-incompat incomp-b}}]
                           :initial-slots {(reg 0) {:meta 0 :channels {:ch-shared [1] :ch-incompat [2]}}
                                           (reg 1) {:meta 3 :channels {:ch-shared [4] :ch-incompat [5]}}}})
        states (reductions st/commit s0 (repeat 120 {}))]
    {:states states :s99 (nth states 99) :s100 (nth states 100) :s120 (nth states 120)}))

(defn life-merge-transitive []
  (let [a (mapv col (range 0 4)) b (mapv col (range 4 8)) c (mapv col (range 8 12))
        e (vec (concat (complete-edges a 0.8 true) (complete-edges b 0.8 true)
                       (complete-edges c 0.8 true)
                       (cross-edges a b 0.8 true)
                       (cross-edges a c 0.7 true)
                       (cross-edges b c 0.6 true)))
        s0 (st/make-state {:seed 307 :initial-columns (cols 12) :initial-edges e
                           :initial-regions [{:id (reg 0) :members a}
                                             {:id (reg 1) :members b}
                                             {:id (reg 2) :members c}]})
        s (run-empty s0 100)]
    {:state s}))

(defn life-merge-ineligible []
  (let [c8 (mapv col (range 8))
        a (take 4 c8) b (drop 4 c8)
        e (vec (concat (complete-edges a 0.8 true) (complete-edges b 0.8 true)
                       (cross-edges a b 0.34 true)))
        s0 (st/make-state {:seed 308 :initial-columns (cols 8) :initial-edges e
                           :initial-regions [{:id (reg 0) :members a}
                                             {:id (reg 1) :members b}]})]
    {:state (run-empty s0 150)}))

(defn life-death []
  (let [c4 (mapv col (range 4))
        e (complete-edges c4 0.8 true)
        s0 (st/make-state {:seed 309 :initial-columns (cols 4) :initial-edges e
                           :initial-regions [{:id (reg 0) :members c4 :channels {:ch (channel-count 1)}}]})
        s0e (st/make-state {:seed 309 :initial-columns [] :initial-regions [{:id (reg 0) :members []}]})]
    {:state (run-empty s0 210) :empty-state (run-empty s0e 1)}))

(defn life-precedence-conflict []
  (let [c24 (mapv col (range 24))
        edges (vec (concat
                    (complete-edges (mapv col (range 16 20)) 0.8 true)
                    (complete-edges (mapv col (range 0 4)) 0.8 true)
                    (complete-edges (mapv col (range 4 8)) 0.8 true)
                    (cross-edges (mapv col (range 0 4)) (mapv col (range 4 8)) 0.8 true)
                    (complete-edges (mapv col (range 8 12)) 0.8 true)
                    (complete-edges (mapv col (range 12 16)) 0.8 true)
                    (cross-edges (mapv col (range 8 12)) (mapv col (range 12 16)) 0.10 false)))
        cols
        (vec (for [i (range 24)]
               (let [pos (cond (<= i 7) [1.0 0.0 0.0]
                               (<= i 11) [1.0 0.0 0.0]
                               (<= i 15) [0.0 1.0 0.0]
                               (<= i 19) [0.0 0.0 1.0]
                               :else [0.0 0.0 -1.0])]
                 {:id (col i) :atom (keyword (str "c" i)) :slice [i]
                  :position pos :inactivity-count (if (>= i 20) 199 0)})))
        shared (channel-binary 2)
        s0 (st/make-state {:seed 310 :initial-columns cols :initial-edges edges
                           :initial-regions
                           [{:id (reg 0) :members (mapv col (range 0 4)) :placement nil
                             :channels {:ch-shared (merge shared {:successes 2 :failures 1})}}
                            {:id (reg 1) :members (mapv col (range 4 8)) :placement nil
                             :channels {:ch-shared (merge shared {:successes 1 :failures 3})}}
                            {:id (reg 2) :members (mapv col (range 8 16)) :placement nil
                             :channels {:ch2 (channel-binary 2)}}
                            {:id (reg 3) :members (mapv col (range 20 24)) :placement nil
                             :inactivity-count 199 :channels {:ch3 (channel-binary 2)}}]
                           :initial-slots
                           {(reg 0) {:meta 0 :channels {:ch-shared [1]}}
                            (reg 1) {:meta 2 :channels {:ch-shared [3]}}
                            (reg 2) {:meta 4 :channels {:ch2 [5]}}
                            (reg 3) {:meta 6 :channels {:ch3 [7]}}}
                           :initial-birth-counters [{:columns (mapv col (range 16 20)) :counter 49}]
                           :initial-merge-counters {[(reg 0) (reg 1)] 99}
                           :initial-split-counters {2 99}})
        s1 (st/commit s0 {})]
    {:state s1}))

(defn life-precedence-defer []
  (let [c9 (mapv col (range 9))
        a (mapv col (range 0 5))
        b (mapv col (range 5 9))
        e (vec (concat (complete-edges a 0.6 true) (complete-edges b 0.6 true)
                       (cross-edges a b 0.6 true)))
        chs (channel-binary 2)
        s0 (st/make-state {:seed 310 :initial-columns
                           (vec (for [i (range 9)]
                                  {:id (col i) :atom (keyword (str "d" i))
                                   :position (if (<= i 4) [1.0 0.0 0.0] [0.0 1.0 0.0])
                                   :inactivity-count (if (= i 4) 199 0)}))
                           :initial-edges e
                           :initial-regions
                           [{:id (reg 0) :members a :channels {:ch-shared chs}
                             :placement {:placement-valid? true :placement-raw-cell 5593470737194156032
                                         :placement-cell 5593470737194156032}}
                            {:id (reg 1) :members b :channels {:ch-shared chs}
                             :placement {:placement-valid? true :placement-raw-cell -6368089873101881344
                                         :placement-cell -6368089873101881344}}]
                           :initial-slots {(reg 0) {:meta 0 :channels {:ch-shared [1]}}
                                           (reg 1) {:meta 2 :channels {:ch-shared [3]}}}
                           :initial-merge-counters {[(reg 0) (reg 1)] 99}})
        s1 (st/commit s0 {}) s2 (st/commit s1 {})]
    {:s1 s1 :s2 s2}))

(defn life-placement-centroid []
  (let [u0 [1.0 0.0 0.0] u1 (life/normalize3 [0.9 0.2 0.0])
        u2 (life/normalize3 [0.9 0.0 0.2]) u3 (life/normalize3 [0.9 0.1 0.1])
        c4 (mapv col (range 4))
        cols [{:id (col 0) :atom :u0 :position u0}
              {:id (col 1) :atom :u1 :position u1}
              {:id (col 2) :atom :u2 :position u2}
              {:id (col 3) :atom :u3 :position u3}]
        s0 (st/make-state {:seed 311 :initial-columns cols
                           :initial-regions
                           [{:id (reg 0) :members c4
                             :placement {:placement-valid? true
                                         :placement-raw-cell 279223176896970752
                                         :placement-cell 279223176896970752}}]})]
    {:states (reductions st/commit s0 (repeat 25 {}))}))

(defn life-placement-dispersed []
  (let [cols [{:id (col 0) :atom :d0 :position [1.0 0.0 0.0]}
              {:id (col 1) :atom :d1 :position [-1.0 0.0 0.0]}
              {:id (col 2) :atom :d2 :position [0.0 1.0 0.0]}
              {:id (col 3) :atom :d3 :position [0.0 -1.0 0.0]}]
        e (vec (for [[a b w] [[0 1 0.5] [0 2 0.4] [0 3 0.3] [1 2 0.2] [1 3 0.1] [2 3 0.1]]]
                 [(col a) (col b) {:a w :active? false :last 1}]))
        s0 (st/make-state {:seed 311 :initial-columns cols :initial-edges e
                           :initial-regions [{:id (reg 0) :members (mapv col (range 4))
                                              :placement {:placement-valid? true
                                                          :placement-raw-cell -5179139571476070400
                                                          :placement-cell -5179139571476070400}}]})]
    {:states (reductions st/commit s0 (repeat 25 {}))}))

(defn life-placement-collision []
  (let [cols (vec (for [i (range 8)]
                    {:id (col i) :atom (keyword (str "k" i)) :position [1.0 0.0 0.0]}))
        s0 (st/make-state {:seed 311 :initial-columns cols
                           :initial-regions
                           [{:id (reg 2) :members (mapv col (range 4))
                             :placement {:placement-valid? true
                                         :placement-raw-cell 279223176896970752
                                         :placement-cell 279223176896970752}}
                            {:id (reg 3) :members (mapv col (range 4 8))
                             :placement {:placement-valid? true
                                         :placement-raw-cell -5179139571476070400
                                         :placement-cell -5179139571476070400}}]})]
    {:states (reductions st/commit s0 (repeat 25 {}))}))

(defn life-placement-invalid []
  (let [u0 [1.0 0.0 0.0] u1 (life/normalize3 [0.9 0.2 0.0])
        u2 (life/normalize3 [0.9 0.0 0.2]) u3 (life/normalize3 [0.9 0.1 0.1])
        cols [{:id (col 0) :atom :u0 :position u0}
              {:id (col 1) :atom :u1 :position u1}
              {:id (col 2) :atom :u2 :position u2}
              {:id (col 3) :atom :u3 :position u3}]
        s0 (st/make-state {:seed 311 :initial-columns cols
                           :initial-regions [{:id (reg 0) :members (mapv col (range 4)) :placement nil}]})]
    {:states (reductions st/commit s0 (repeat 2 {}))}))

(defn hier-chain-cycle []
  (let [p (reduce (fn [p [a b]] (provenance/add-link p a b {}))
                  (provenance/make-provenance)
                  [[(reg 0) (reg 1)] [(reg 0) (reg 2)] [(reg 1) (reg 2)]
                   [(reg 2) (reg 3)] [(reg 3) (reg 4)] [(reg 4) (reg 5)]
                   [(reg 5) (reg 3)] [(reg 3) (reg 6)]])
        regions (mapv #(hash-map :id %) (map reg (range 7)))]
    (provenance/analyze-provenance p (mapv reg (range 7)))))

(defn identity-churn []
  (let [c8 (mapv col (range 8))
        cols (vec (for [i (range 8)]
                    {:id (col i) :atom (keyword (str "i" i))
                     :position (life/normalize3 [(Math/cos (* 2 Math/PI (/ i 8)))
                                                (Math/sin (* 2 Math/PI (/ i 8))) 0.1])}))
        s0 (st/make-state {:seed 313 :initial-columns cols
                           :initial-regions [{:id (reg 0) :members (take 4 c8)}
                                             {:id (reg 1) :members (drop 4 c8)}]
                           :position-schedule
                           (vec (for [k (range 1 7)
                                      :let [t (* 50 k)
                                            ang (* (/ Math/PI 3.0) k)]]
                                  {:at t :positions
                                   (vec (for [i (range 8)
                                              :let [th (+ (* 2 Math/PI (/ i 8)) ang)]]
                                          [(col i) [(Math/cos th) (Math/sin th) 0.1]]))}))})
        evs (for [t (range 1 301)]
              {:observations (mapv (fn [i] {:entity-id (col i)})
                                   (if (even? t) (range 0 4) (range 4 8)))})]
    {:state (run-events s0 evs)}))

(defn stationary-input []
  (let [atoms [:s0 :s1 :s2 :s3 :s4 :s5 :s6 :s7]
        idx (into {} (map-indexed (fn [i a] [a i]) atoms))
        groups [[:s0 :s1 :s2 :s3] [:s4 :s5 :s6 :s7]]
        evs (for [t (range 1 1001)]
              {:observations (mapv (fn [a] {:entity-id a :features [(get idx a)]})
                                   (nth groups (if (even? t) 0 1)))})]
    {:state (run-events (st/make-state {:seed 314}) evs)}))

(defn scope-mapping []
  (let [s0 (st/make-state {:seed 315 :initial-columns (cols 3)
                           :initial-regions [{:id (reg 0) :members (mapv col (range 3))}]})
        s1 (ids/add-scope-mapping s0 :scope/f1 {:columns [(col 0)] :regions [(reg 0)] :provenance []})
        s2 (ids/add-scope-mapping s1 :scope/c1 {:columns [(col 1)] :regions [(reg 0)] :provenance []})]
    {:state s2}))

(defn code-slots []
  (let [c0 (channel-binary 16)
        c1 (channel-binary 31)
        c2 (channel-count 1)
        s0 (st/make-state {:seed 319 :initial-columns (cols 2)
                           :initial-regions [{:id (reg 0) :members (mapv col (range 2))
                                              :channels {:ch0-k16 c0 :ch1-k31 c1 :ch2-k1 c2}}]})
        cs0 (:codespace s0)]
    {:state s0
     :slots (into {} (for [[cid node] (get-in s0 [:regions (reg 0) :channels])]
                       [cid (get-in s0 [:regions (reg 0) :channel-slots cid])]))
     :meta (get-in s0 [:regions (reg 0) :meta-slot])
     :codespace cs0}))

(defn code-exhaustion []
  (let [c0 (channel-binary 2)
        s0 (st/make-state {:seed 320 :region-code-slots 4 :initial-columns (cols 2)
                           :initial-regions [{:id (reg 0) :members (mapv col (range 2))
                                              :channels {:ch0 c0 :ch1 c0 :ch2 c0}}]})
        res (try (let [[st _] (cs/allocate-channel (:codespace s0) (reg 0) :ch3 2)]
                   {:ok? true :state st})
                 (catch Throwable e {:ok? false :error (or (:error (ex-data e)) (ex-message e))}))]
    {:state s0 :exhaustion res}))

(defn schema-incompat []
  (let [a (belief/make-channel-node {:channel-id :ch :type :categorical :K 4
                                     :prior [1 1 1 1]
                                     :support-bins (mapv (fn [i] {:outcome i}) (range 4))})
        b (belief/make-channel-node {:channel-id :ch :type :categorical :K 5
                                     :prior [1 1 1 1 1]
                                     :support-bins (mapv (fn [i] {:outcome i}) (range 5))})]
    {:a a :b b :combine (belief/combine-nodes a b)}))

;; --- Cross-domain adapters (labels only in bench metadata) -----------------

(defn doom-like
  "Seed 401 synthetic 16 entities; group coactivity; variants."
  [variant]
  (let [variant (or variant :full)
        groups (mapv (fn [g] (mapv #(keyword (str "e" (+ (* g 4) %))) (range 4))) (range 4))
        action-vals (mapv (fn [t] (if (zero? (mod t 3)) :a1 :a0)) (range 1 201))
        eff-vals (mapv (fn [t] (if (zero? (mod t 5)) :e1 :e0)) (range 1 201))
        swap? (= variant :swapped-action-efference)
        withheld-ch? (= variant :withheld-channel-ids)
        akey (if withheld-ch? :ch-0 :action)
        ekey (if withheld-ch? :ch-1 :efference)
        vary (fn [c] (if withheld-ch? (if (= c :a1) :v1 :v0) c))
        events
        (vec (for [t (range 1 201)
                   :let [g (mod (dec t) 4)
                         grp (nth groups g)
                         old-a (nth action-vals (dec t))
                         old-e (nth eff-vals (dec t))
                         new-a (if swap? old-e old-a)
                         new-e (if swap? old-a old-e)
                         hints (if (contains? #{:withheld-all-hints :withheld-modality-anchors :shuffled-anchors} variant)
                                 {} {:groups grp})]]
               {:observations (mapv (fn [e] {:entity-id e :features [0]}) grp)
                :channels {akey (vary new-a) ekey (vary new-e)}
                :hints hints}))]
    {:variant variant :events events :groups groups
     :state (run-events (st/make-state {:seed 401}) events)}))

(defn bnm-like
  "Seed 402 synthetic 12 cities/3 blocks; macro labels evaluation-only."
  [variant]
  (let [variant (or variant :full)
        groups (mapv (fn [g] (mapv #(keyword (str "c" (+ (* g 4) %))) (range 4))) (range 3))
        events
        (vec (for [t (range 1 301)
                   :let [g (mod (dec t) 3)
                         grp (nth groups g)
                         hints (if (contains? #{:withheld-all-hints :withheld-modality-anchors :shuffled-anchors} variant)
                                 {} {:groups grp})]]
               {:observations (mapv (fn [c] {:entity-id c :features [0]}) grp)
                :channels (into {} (for [m (range 6)]
                                     [(keyword (str "series-" m))
                                      (Math/sin (* 2.0 Math/PI (/ (+ t m) 37.0)))]))
                :hints hints}))]
    {:variant variant :events events :groups groups
     :state (run-events (st/make-state {:seed 402}) (if (= variant :withheld-channel-ids)
                                                      (mapv #(update % :channels (fn [cs] (into {} (map-indexed (fn [i [_ v]] [(keyword (str "ch-" i)) v]) cs)))) events)
                                                      events))}))

(defn network-like
  [variant]
  (let [variant (or variant :full)
        groups [(vec (map #(keyword (str "h" %)) (range 0 4)))
                (vec (map #(keyword (str "h" %)) (range 4 8)))]
        events
        (vec (for [t (range 1 301)
                   :let [g (mod (dec t) 2) grp (nth groups g)
                         hints (if (contains? #{:withheld-all-hints :withheld-modality-anchors :shuffled-anchors} variant)
                                 {} {:groups grp})]]
               {:observations (mapv (fn [h] {:entity-id h :features [0]}) grp)
                :channels {:flow-size (+ 100 (mod (* t 37) 900))
                           :anomaly (if (contains? #{47 113 211 277} t) 1 0)}
                :hints hints}))]
    {:variant variant :events events :groups groups
     :state (run-events (st/make-state {:seed 403}) events)}))

(defn tokenized-adapter
  "Repo-token E3 adapter wrapping the existing frozen dataset fixture.
  Returns generic opaque tokens/relations/events + exact counts."
  ([] (tokenized-adapter nil))
  ([variant]
   (let [sources (edn/read-string (slurp "bench/fixtures/holon_567f563_src_holon.edn"))
         ds (ev/e3-dataset sources)
         original-ids (:ids ds)
         idx (into {} (map-indexed (fn [i id] [id i]) original-ids))
         n (count original-ids)
         tok (fn [i] (keyword (str "e3-t" i)))
         rels (vec (for [{:keys [a b weight]} (get-in ds [:hints :relations])]
                     {:a (tok (get idx a)) :b (tok (get idx b)) :weight (double weight)}))
         groups (vec (for [[k members] (:groups ds)]
                       {:id k :members (mapv #(tok (get idx %)) members)}))
         hier (vec (for [[k members] (:hierarchy ds)]
                     {:id k :members (mapv #(tok (get idx %)) members)}))
         walk (:walk ds)
         events (vec (for [t (range 1 (inc (count walk)))
                           :let [node (nth walk (dec t))]]
                       {:observations [{:entity-id (tok (get idx node)) :features [0]}]
                        :actions {:action :act-0 :efference :act-0}}))
         entities (vec (for [i (range n)] {:id (tok i) :token (tok i)}))
         input {:entities entities :events events
                :channel-schemas {}
                :hints {:relations (if (= variant :withheld-all-hints) [] rels)
                        :groups (if (= variant :withheld-all-hints) [] groups)
                        :hierarchy (if (= variant :withheld-all-hints) [] hier)}}]
     {:input (input/validate-input input)
      :counts {:paths (count sources) :entities n
               :calls (count (:calls ds)) :held (count (:held ds))
               :non-held (count (:non-held ds))
               :groups (count groups) :hierarchy (count hier)
               :relations (count rels) :events (count events)
               :walk (count walk)}
      :first-walk (:walk ds) :last-walk (last walk)})))

(defn direct-parity []
  (let [c12 (mapv col (range 12))
        blocks [(vec (range 0 4)) (vec (range 4 8)) (vec (range 8 12))]
        e (vec (concat
                (mapcat (fn [b] (complete-edges (mapv col b) 0.8 true)) blocks)
                (for [i (range 12) j (range (inc i) 12)
                      :let [bi (quot i 4) bj (quot j 4)]
                      :when (not= bi bj)]
                  [(col i) (col j) {:a 0.10 :active? false :last 1}])))
        s0 (st/make-state {:seed 405 :initial-columns (cols 12) :initial-edges e})
        states (reductions st/commit s0 (repeat 100 {}))]
    {:states states :s50 (nth states 50) :s100 (nth states 100) :blocks blocks}))
