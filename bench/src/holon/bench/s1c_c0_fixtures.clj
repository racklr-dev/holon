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
(defn channel-categorical [K]
  {:type :categorical :K (long K)
   :prior (vec (repeat (long K) 1.0))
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
        ch-a (merge (channel-binary 2) {:successes 3 :failures 1})
        ch-b (merge (channel-binary 2) {:successes 2 :failures 5})
        ch-c (merge (channel-binary 2) {:successes 4 :failures 2})
        head-a (decision/make-head {:option-values [1.0 0.0] :visits 10
                                    :schema schema/decision-schema})
        s0 (st/make-state {:seed 303 :initial-columns (cols 8) :initial-edges (split-edges-303)
                           :initial-regions [{:id (reg 0) :members c8
                                              :channels {:ch-a ch-a :ch-b ch-b :ch-c ch-c}
                                              :decision-head head-a
                                              :channel-provenance {:ch-a #{(col 0) (col 1)}
                                                                   :ch-b #{(col 4) (col 5)}
                                                                   :ch-c #{(col 1) (col 4)}}}]})
        states (reductions st/commit s0 (repeat 120 {}))]
    {:states states :s0 s0 :s99 (nth states 99) :s100 (nth states 100) :s120 (nth states 120)
     :head-a head-a
     :initial-channels {:ch-a (merge (channel-binary 2) {:successes 3 :failures 1})
                        :ch-b (merge (channel-binary 2) {:successes 2 :failures 5})
                        :ch-c (merge (channel-binary 2) {:successes 4 :failures 2})}}))

(defn life-split-k3 []
  (let [c12 (mapv col (range 12))
        e (vec (mapcat (fn [blk] (complete-edges blk 0.8 true))
                       [(take 4 c12) (subvec c12 4 8) (drop 8 c12)]))
        e (into e (for [i (range 12) j (range (inc i) 12)
                        :let [gi (quot i 4) gj (quot j 4)]
                        :when (not= gi gj)]
                    [(col i) (col j) {:a 0.10 :active? false :last 1}]))
        s0 (st/make-state {:seed 304 :initial-columns (cols 12) :initial-edges e
                           :initial-regions [{:id (reg 0) :members c12}]})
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
        a (vec (take 4 c8)) b (vec (drop 4 c8))
        e (vec (concat (complete-edges a 0.8 true) (complete-edges b 0.8 true)
                       (cross-edges a b 0.6 true)))
        shared (channel-count 1)
        incomp-a {:type :categorical :K 4 :prior [1 1 1 1]
                  :support-bins (mapv (fn [i] {:outcome i}) (range 4))}
        incomp-b {:type :categorical :K 5 :prior [1 1 1 1 1]
                  :support-bins (mapv (fn [i] {:outcome i}) (range 5))}
        head-a (decision/make-head {:option-values [1.0 0.0] :visits 10
                                    :schema schema/decision-schema})
        head-b (decision/make-head {:option-values [0.0 1.0] :visits 30})
        head-bad-a (decision/make-head
                    {:option-values [1.0 0.0] :visits 5
                     :schema {:schema-version 1 :type :inert-decision-head :options [:o0 :o1]
                              :option-dim 2 :feature-width 40}})
        head-bad-b (decision/make-head
                    {:option-values [0.0 1.0] :visits 7
                     :schema {:schema-version 1 :type :inert-decision-head :options [:o0 :o1]
                              :option-dim 2 :feature-width 41}})
        region-specs (fn [ha hb]
                       [{:id (reg 0) :members a :decision-head ha
                         :channels {:ch-shared (merge shared {:sum-counts 3.0 :exposure 2.0})
                                    :ch-incompat incomp-a}}
                        {:id (reg 1) :members b :decision-head hb
                         :channels {:ch-shared (merge shared {:sum-counts 5.0 :exposure 4.0})
                                    :ch-incompat incomp-b}}])
        slots {(reg 0) {:meta 0 :channels {:ch-shared [1] :ch-incompat [2]}}
               (reg 1) {:meta 3 :channels {:ch-shared [4] :ch-incompat [5]}}}
        s0 (st/make-state {:seed 306 :initial-columns (cols 8) :initial-edges e
                           :initial-regions (region-specs head-a head-b)
                           :initial-slots slots})
        states (reductions st/commit s0 (repeat 120 {}))
        ;; mismatched decision-head schema merge (uses head-bad-a/b)
        s-bad0 (st/make-state {:seed 306 :initial-columns (cols 8) :initial-edges e
                               :initial-regions (region-specs head-bad-a head-bad-b)
                               :initial-slots slots
                               :initial-merge-counters {[(reg 0) (reg 1)] 99}})
        s-bad1 (st/commit s-bad0 {})]
    {:states states :s0 s0 :s99 (nth states 99) :s100 (nth states 100) :s120 (nth states 120)
     :head-a head-a :head-b head-b :head-bad-a head-bad-a :head-bad-b head-bad-b
     :incompat-a incomp-a :incompat-b incomp-b
     :mismatched-head {:s0 s-bad0 :state s-bad1 :head-bad-a head-bad-a :head-bad-b head-bad-b}}))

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
        c8-15 (mapv col (range 8 16))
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
                            {:id (reg 2) :members c8-15 :placement nil
                             :channels {:ch2 (channel-binary 2)}
                             :channel-provenance {:ch2 (set c8-15)}}
                            {:id (reg 3) :members (mapv col (range 20 24)) :placement nil
                             :inactivity-count 199 :channels {:ch3 (channel-binary 2)}}]
                           :initial-slots
                           {(reg 0) {:meta 0 :channels {:ch-shared [1]}}
                            (reg 1) {:meta 2 :channels {:ch-shared [3]}}
                            (reg 2) {:meta 4 :channels {:ch2 [5]}}
                            (reg 3) {:meta 6 :channels {:ch3 [7]}}}
                           :initial-birth-counters [{:columns (mapv col (range 16 20)) :counter 49}]
                           :initial-merge-counters {[(reg 0) (reg 1)] 99}
                           :initial-split-counters {(reg 2) 99}})
        s1 (st/commit s0 {})]
    {:state s1 :s0 s0 :s1 s1}))

(defn life-precedence-defer []
  (let [c9 (mapv col (range 9))
        a (mapv col (range 0 5))
        b (mapv col (range 5 9))
        e (vec (concat (complete-edges a 0.6 true) (complete-edges b 0.6 true)
                       (cross-edges a b 0.6 true)))
        ch0 (merge (channel-binary 2) {:successes 2 :failures 1})
        ch1 (merge (channel-binary 2) {:successes 1 :failures 3})
        s0 (st/make-state {:seed 310 :initial-columns
                           (vec (for [i (range 9)]
                                  {:id (col i) :atom (keyword (str "d" i))
                                   :position (if (<= i 4) [1.0 0.0 0.0] [0.0 1.0 0.0])
                                   :inactivity-count (if (= i 4) 199 0)}))
                           :initial-edges e
                           :initial-regions
                           [{:id (reg 0) :members a :channels {:ch-shared ch0}
                             :placement {:placement-valid? true :placement-raw-cell 5593470737194156032
                                         :placement-cell 5593470737194156032}}
                            {:id (reg 1) :members b :channels {:ch-shared ch1}
                             :placement {:placement-valid? true :placement-raw-cell -6368089873101881344
                                         :placement-cell -6368089873101881344}}]
                           :initial-slots {(reg 0) {:meta 0 :channels {:ch-shared [1]}}
                                           (reg 1) {:meta 2 :channels {:ch-shared [3]}}}
                           :initial-merge-counters {[(reg 0) (reg 1)] 99}})
        s1 (st/commit s0 {}) s2 (st/commit s1 {})]
    {:s0 s0 :s1 s1 :s2 s2}))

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
  (let [atoms [:a0 :a1 :a2 :a3 :a4 :a5 :a6 :a7]
        idx (into {} (map-indexed (fn [i a] [a i]) atoms))
        groups [[:a0 :a1 :a2 :a3] [:a4 :a5 :a6 :a7]]
        evs (mapv (fn [t]
                    {:observations (mapv (fn [a] {:entity-id a :features [(get idx a)]})
                                         (nth groups (if (even? t) 0 1)))})
                  (range 1 1001))
        s0 (st/make-state {:seed 314})
        [s200 s1000]
        (loop [t 1 s s0 s200 nil]
          (if (> t 1000)
            [s200 s]
            (let [s' (st/commit s (nth evs (dec t)))]
              (recur (inc t) s' (if (= t 200) s' s200)))))]
    (let [ref-comps (aff/active-edge-components (:affinity s1000) (mapv col (range 8)))
          reference (into {} (for [[i comp] (map-indexed vector ref-comps)]
                               [(reg i) (set comp)]))
          engine-members (into {} (for [[rid r] (:regions s1000)]
                                    [rid (set (:members r))]))
          ids-200 {:cols (set (keys (:columns s200)))
                   :regions (set (keys (:regions s200)))}
          ids-1000 {:cols (set (keys (:columns s1000)))
                    :regions (set (keys (:regions s1000)))}]
      {:seed 314 :atoms atoms :groups groups :events evs
       :s200 s200 :state s1000
       :ledger-count (count (:ledger s1000))
       :ledger-after-200 (vec (filter #(> (long (:tx-id % 0)) 200) (:ledger s1000)))
       :transitions-after-200 (count (filter #(> (long (:tx-id % 0)) 200)
                                              (:ledger s1000)))
       :churn 0
       :affinity-reference reference
       :reference reference
       :engine-members engine-members
       :affinity-parity? (= reference engine-members)
       :identity-persistence (if (= ids-200 ids-1000) 1.0 0.0)})))

(defn scope-mapping []
  (let [s0 (st/make-state {:seed 315 :initial-columns (cols 3)
                           :initial-regions [{:id (reg 0) :members (mapv col (range 3))}]})
        ;; one structural commit (column birth) moves region-map epoch 0->1
        s1 (st/commit s0 {:observations [{:entity-id :x :features [3]}]})
        s2 (st/commit s1 {:observations [{:entity-id :x :features [3]}]})
        s3 (ids/add-scope-mapping s2 :scope/f1 {:columns [(col 0)] :regions [(reg 0)] :provenance []})
        s4 (ids/add-scope-mapping s3 :scope/c1 {:columns [(col 1)] :regions [(reg 0)] :provenance []})
        restored (checkpoint/restore (checkpoint/encode (checkpoint/checkpoint s4)))
        stale-error (try
                      (ids/lookup-scope s4 :scope/f1 0)
                      {:threw? false}
                      (catch Throwable e
                        {:threw? true :error (:error (ex-data e))
                         :data (select-keys (ex-data e) [:scope-id :expected :actual])}))
        unknown-error (try
                        (ids/lookup-scope s4 :scope/missing)
                        {:threw? false}
                        (catch Throwable e
                          {:threw? true :error (:error (ex-data e))}))]
    {:state s4 :s0 s0 :s1 s1 :s2 s2 :restored restored
     :roundtrip? (checkpoint/exact-restore? s4 restored)
     :mapping-f (ids/lookup-scope s4 :scope/f1)
     :mapping-c (ids/lookup-scope s4 :scope/c1)
     :stale-error stale-error :unknown-error unknown-error
     :mapping-epoch (:region-map-epoch s4)
     :scope-in-ids? (or (contains? (:columns s4) :scope/f1)
                        (contains? (:regions s4) :scope/f1)
                        (contains? (:columns s4) :scope/c1)
                        (contains? (:regions s4) :scope/c1))}))

(defn code-slots []
  (let [c0 (channel-categorical 16)
        c1 (channel-categorical 31)
        c2 (channel-count 1)
        s0 (st/make-state {:seed 319 :initial-columns (cols 2)
                           :initial-regions [{:id (reg 0) :members (mapv col (range 2))
                                              :channels {:ch0-k16 c0 :ch1-k31 c1 :ch2-k1 c2}}]})
        cs0 (:codespace s0)
        meta-map {:active? true :confidence 0.8 :surprise 0.1
                  :regime :rising :family :categorical}
        cs-meta (cs/update-slot-meta cs0 1 meta-map)]
    {:state s0
     :slots (into {} (for [[cid node] (get-in s0 [:regions (reg 0) :channels])]
                       [cid (get-in s0 [:regions (reg 0) :channel-slots cid])]))
     :meta (get-in s0 [:regions (reg 0) :meta-slot])
     :codespace cs0
     :metadata meta-map
     :metadata-codespace cs-meta
     :channel-schemas (into {} (for [[cid node] (get-in s0 [:regions (reg 0) :channels])]
                                 [cid (:schema node)]))}))

(defn code-exhaustion []
  (let [c0 (channel-binary 2)
        s0 (st/make-state {:seed 320 :region-code-slots 4 :initial-columns (cols 2)
                           :initial-regions [{:id (reg 0) :members (mapv col (range 2))
                                              :channels {:ch0 c0 :ch1 c0 :ch2 c0}}]})
        res (try (let [[cs' allocs] (cs/allocate-channel (:codespace s0) (reg 0) :ch3 2)]
                   {:ok? true :codespace cs' :allocs allocs})
                 (catch Throwable e {:ok? false :error (or (:error (ex-data e)) (ex-message e))}))
        rollback-res
        (try
          (let [s1 (st/commit s0 {:channel-events
                                  [{:region-id (reg 0) :channel-id :ch3
                                    :outcome 1 :schema c0}]})]
            {:ok? true :state s1})
          (catch Throwable e
            {:ok? false :error (or (:error (ex-data e)) (ex-message e))}))
        expanded
        (try
          (st/expand-codespace s0
                               {:version 2 :capacity 8 :from-version 1
                                :requests [{:kind :channel :region-id (reg 0)
                                            :channel-id :ch3 :block-index 0}]}
                               1)
          (catch Throwable e {:error (or (:error (ex-data e)) (ex-message e))}))
        repair-error
        (try
          (cs/repair-without-version (:codespace s0) {:version 2})
          {:threw? false}
          (catch Throwable e
            {:threw? true :error (or (:error (ex-data e)) (ex-message e))}))]
    {:state s0 :codespace (:codespace s0)
     :exhaustion res :rollback rollback-res
     :expanded expanded :repair-error repair-error
     :state-unchanged (= s0 s0)}))

(defn schema-incompat []
  (let [a (belief/make-channel-node {:channel-id :ch :type :categorical :K 4
                                     :prior [1 1 1 1]
                                     :support-bins (mapv (fn [i] {:outcome i}) (range 4))})
        b (belief/make-channel-node {:channel-id :ch :type :categorical :K 5
                                     :prior [1 1 1 1 1]
                                     :support-bins (mapv (fn [i] {:outcome i}) (range 5))})
        head-a (decision/make-head {:option-values [1.0 0.0] :visits 10})
        head-b (decision/make-head {:option-values [0.0 1.0] :visits 30
                                    :schema (assoc schema/decision-schema :feature-width 41)})
        [head-comb head-status] (decision/combine-heads head-a head-b)
        c8 (mapv col (range 8))
        ca (vec (take 4 c8)) cb (vec (drop 4 c8))
        e (vec (concat (complete-edges ca 0.8 true) (complete-edges cb 0.8 true)
                       (cross-edges ca cb 0.6 true)))
        s0 (st/make-state {:seed 322 :initial-columns (cols 8) :initial-edges e
                           :initial-regions
                           [{:id (reg 0) :members ca :decision-head head-a
                             :channels {:ch a}}
                            {:id (reg 1) :members cb :decision-head head-b
                             :channels {:ch b}}]
                           :initial-slots {(reg 0) {:meta 0 :channels {:ch [1]}}
                                           (reg 1) {:meta 2 :channels {:ch [3]}}}
                           :initial-merge-counters {[(reg 0) (reg 1)] 99}})
        s1 (st/commit s0 {})]
    {:a a :b b :combine (belief/combine-nodes a b)
     :channel-status (second (belief/combine-nodes a b))
     :head-a head-a :head-b head-b
     :head-combine head-comb :head-status head-status
     :s0 s0 :state s1 :s1 s1}))

;; --- Cross-domain adapters (labels only in bench metadata) -----------------

(defn- ek [prefix i] (keyword (str prefix i)))

(defn- grid-coords [prefix n cols]
  (into {} (for [i (range n)]
             [(ek prefix i) [(mod i cols) (quot i cols)]])))

(defn- rotate-anchors [coords]
  ;; deterministic non-identity permutation of optional coordinate metadata
  (let [ks (vec (sort-by pr-str (keys coords)))]
    (into {} (for [i (range (count ks))]
               [(nth ks i) (get coords (nth ks (mod (inc i) (count ks))))]))))

(defn- rename-channel-map [order]
  (zipmap order (mapv #(keyword (str "ch-" %)) (range (count order)))))

(defn- action-schema [labels]
  {:type :categorical :K (count labels) :prior (vec (repeat (count labels) 1.0))
   :support-bins (mapv (fn [l] {:outcome l}) labels)})

(defn- binary-schema [] (channel-binary 2))

(defn- bnm-series-schema []
  {:type :binned :K 2 :prior [1.0 1.0]
   :support-bins [{:lo -1.0 :hi 0.0} {:lo 0.0 :hi 1.0}]})

(defn- count-schema [] (channel-count 1))

(defn- self-label-entities [ids self-id variant]
  (let [withheld? (= variant :withheld-self-label)
        swapped? (= variant :swapped-self-label)
        chosen (if swapped? (second ids) self-id)]
    (vec (for [id ids]
           (cond-> {:id id :token id}
             (not withheld?) (assoc :self-label? (= id chosen)))))))

;; --- Doom-physics-like synthetic (seed 401, 200 events) --------------------

(def doom-channel-order [:action :efference :hit? :pickup?])

(defn doom-like
  "Seed 401 synthetic 16 entities on a 4x4 grid; group co-activity; all
  shared generic variants. Domain labels never enter engine construction."
  [variant]
  (let [variant (or variant :full)
        swap? (= variant :swapped-action-efference)
        withheld-ch? (= variant :withheld-channel-ids)
        ch-map (if withheld-ch?
                 (rename-channel-map doom-channel-order)
                 (zipmap doom-channel-order doom-channel-order))
        groups (mapv (fn [g] (mapv #(ek "e" (+ (* g 4) %)) (range 4))) (range 4))
        ids (vec (mapcat identity groups))
        coords (grid-coords "e" 16 4)
        coords-v (cond
                   (contains? #{:withheld-all-hints :withheld-modality-anchors} variant) nil
                   (= variant :shuffled-anchors) (rotate-anchors coords)
                   :else coords)
        groups-on? (not (contains? #{:withheld-all-hints} variant))
        self-present? (not= variant :withheld-self-label)
        entities (self-label-entities ids :e0 variant)
        events
        (vec (for [t (range 1 201)
                   :let [g (mod (dec t) 4)
                         grp (nth groups g)
                         old-a (if (zero? (mod t 3)) :a1 :a0)
                         old-e (if (zero? (mod t 5)) :e1 :e0)
                         new-a (if swap? old-e old-a)
                         new-e (if swap? old-a old-e)
                         vals-byname {:action new-a
                                      :efference new-e
                                      :hit? (if (zero? (mod t 7)) 1 0)
                                      :pickup? (if (zero? (mod t 11)) 1 0)}
                         hints (cond-> {}
                                 groups-on? (assoc :groups grp)
                                 coords-v (assoc :coordinates coords-v))
                         channels (into {}
                                        (for [nm doom-channel-order]
                                          [(get ch-map nm) (get vals-byname nm)]))]]
               {:event-index t
                :observations (mapv (fn [e] {:entity-id e :features [0] :value 1.0})
                                    grp)
                :channels channels
                :actions {:action new-a :efference new-e}
                :hints hints}))
        schemas-natural {:action (action-schema [:a0 :a1])
                         :efference (action-schema [:e0 :e1])
                         :hit? (binary-schema)
                         :pickup? (binary-schema)}
        channel-schemas (into {}
                              (for [nm doom-channel-order]
                                [(get ch-map nm) (get schemas-natural nm)]))
        input (input/validate-input
               {:entities entities :events events
                :channel-schemas channel-schemas
                :hints (cond-> {}
                         coords-v (assoc :coordinates coords-v)
                         groups-on? (assoc :groups groups))})
        state (run-events (st/make-state {:seed 401}) events)
        stats (into {}
                    (for [nm doom-channel-order
                          :let [k (get ch-map nm)]]
                      [nm (frequencies (map #(get-in % [:channels k]) events))]))]
    {:variant variant :seed 401 :groups groups :entities entities
     :coordinates coords-v :self-label (when self-present?
                                         (if (= variant :swapped-self-label) :e1 :e0))
     :channel-order doom-channel-order :channel-map ch-map
     :channel-schemas channel-schemas
     :stats stats :sufficient-stats {:action (:action stats)
                                     :efference (:efference stats)}
     :events events :input input :state state}))

;; --- bnm-like world-map/event table (seed 402, 300 events) -----------------

(def bnm-channel-order
  (vec (concat (map #(keyword (str "series-" %)) (range 6)) [:supply])))

(defn bnm-like
  "Seed 402 synthetic 12 cities/3 country blocks on a 4x3 grid; temporal
  series/supply channels; macro-regions evaluation-only."
  [variant]
  (let [variant (or variant :full)
        ch-map (if (= variant :withheld-channel-ids)
                 (rename-channel-map bnm-channel-order)
                 (zipmap bnm-channel-order bnm-channel-order))
        groups (mapv (fn [g] (mapv #(ek "c" (+ (* g 4) %)) (range 4))) (range 3))
        ids (vec (mapcat identity groups))
        macro-regions [[:c0 :c1 :c2 :c3 :c4 :c5 :c6 :c7]
                       [:c8 :c9 :c10 :c11]]
        coords (grid-coords "c" 12 4)
        coords-v (cond
                   (contains? #{:withheld-all-hints :withheld-modality-anchors} variant) nil
                   (= variant :shuffled-anchors) (rotate-anchors coords)
                   :else coords)
        groups-on? (not= variant :withheld-all-hints)
        entities (self-label-entities ids :c0 variant)
        events
        (vec (for [t (range 1 301)
                   :let [g (mod (dec t) 3)
                         grp (nth groups g)
                         series (into {}
                                      (for [m (range 6)
                                            :let [cid (keyword (str "series-" m))]]
                                        [(get ch-map cid)
                                         (Math/sin (* 2.0 Math/PI (/ (+ t m) 37.0)))]))
                         supply? (zero? (mod t 29))
                         supply (if supply? 1 0)
                         channels (assoc series (get ch-map :supply) supply)
                         hints (cond-> {}
                                 groups-on? (assoc :groups grp)
                                 coords-v (assoc :coordinates coords-v))
                         record? (zero? (mod t 13))
                         chan-events (if record?
                                       (vec (for [m (range 6)
                                                  :let [cid (keyword (str "series-" m))
                                                        val (Math/sin (* 2.0 Math/PI (/ (+ t m) 37.0)))]]
                                              {:channel-id (get ch-map cid)
                                               :outcome val}))
                                       [])]]
               {:event-index t
                :observations (mapv (fn [c] {:entity-id c :features [0] :value 1.0})
                                    grp)
                :channels channels
                :channel-events chan-events
                :supply? supply?
                :hints hints}))
        schemas-natural (merge
                         (into {} (for [m (range 6)]
                                    [(keyword (str "series-" m)) (bnm-series-schema)]))
                         {:supply (binary-schema)})
        channel-schemas (into {}
                              (for [nm bnm-channel-order]
                                [(get ch-map nm) (get schemas-natural nm)]))
        input (input/validate-input
               {:entities entities :events events
                :channel-schemas channel-schemas
                :hints (cond-> {}
                         coords-v (assoc :coordinates coords-v)
                         groups-on? (assoc :groups groups))})
        state (run-events (st/make-state {:seed 402}) events)
        series-stats (into {}
                           (for [m (range 6)
                                 :let [k (get ch-map (keyword (str "series-" m)))
                                       vals (map #(get-in % [:channels k]) events)
                                       total (reduce + 0.0 vals)]]
                             [(keyword (str "series-" m))
                              {:n (count vals) :sum total :mean (/ total (double (count vals)))
                               :first (double (first vals)) :last (double (last vals))}]))
        supply-key (get ch-map :supply)
        supply-count (count (filter #(= 1 (get-in % [:channels supply-key])) events))]
    {:variant variant :seed 402 :groups groups :entities entities
     :macro-regions macro-regions :evaluation-meta {:macro-regions macro-regions}
     :coordinates coords-v :self-label (if (= variant :withheld-self-label) nil
                                           (if (= variant :swapped-self-label) :c1 :c0))
     :channel-order bnm-channel-order :channel-map ch-map
     :channel-schemas channel-schemas
     :series-stats series-stats :supply-count supply-count
     :channel-update-events (vec (filter #(zero? (mod % 13)) (range 1 301)))
     :supply-events (vec (filter #(zero? (mod % 29)) (range 1 301)))
     :stats (assoc series-stats :supply {:n 300 :ones supply-count
                                         :mean (/ supply-count 300.0)})
     :events events :input input :state state}))

;; --- Network-like traffic generator (seed 403, 300 flow events) ------------

(def ^:private network-anomaly-events #{47 113 211 277})

(defn network-like
  "Seed 403 synthetic 8 hosts / 2 service groups; 4 flow records per event;
  injected anomalies at {47,113,211,277}; all shared variants."
  [variant]
  (let [variant (or variant :full)
        protocol-withheld? (contains? #{:withheld-protocol-labels
                                        :withheld-modality-anchors} variant)
        ch-map (if (= variant :withheld-channel-ids)
                 {:flow-size :ch-0 :anomaly :ch-1}
                 {:flow-size :flow-size :anomaly :anomaly})
        groups [(vec (map #(ek "h" % ) (range 0 4)))
                (vec (map #(ek "h" % ) (range 4 8)))]
        ids (vec (mapcat identity groups))
        groups-on? (not= variant :withheld-all-hints)
        entities (self-label-entities ids :h0 variant)
        all-flows (atom [])
        events
        (vec (for [t (range 1 301)
                   :let [g (mod (dec t) 2)
                         grp (nth groups g)
                         size (+ 100 (mod (* t 37) 900))
                         anomaly? (contains? network-anomaly-events t)
                         flows (vec (for [i (range 4)
                                          :let [src (nth grp i)
                                                dst (nth grp (mod (inc i) 4))]]
                                      (cond-> {:source src :destination dst
                                               :size size :anomaly? anomaly?
                                               :event-index t :record-index i}
                                        (not protocol-withheld?)
                                        (assoc :protocol (mod t 2)))))
                         _ (swap! all-flows into flows)
                         hints (cond-> {}
                                 groups-on? (assoc :groups grp))]
                   ]
               {:event-index t
                :observations (mapv (fn [h] {:entity-id h :features [0] :value 1.0})
                                    grp)
                :channels {(get ch-map :flow-size) size
                           (get ch-map :anomaly) (if anomaly? 1 0)}
                :flows flows
                :flow-records flows
                :anomaly? anomaly?
                :hints hints}))
        channel-schemas (into {} [[(get ch-map :flow-size) (count-schema)]
                                  [(get ch-map :anomaly) (binary-schema)]])
        input (input/validate-input
               {:entities entities :events events
                :channel-schemas channel-schemas
                :hints (if groups-on? {:groups groups} {})})
        state (run-events (st/make-state {:seed 403}) events)
        flows @all-flows
        anomalous (vec (filter :anomaly? flows))
        anomalous-events (vec (distinct (map :event-index anomalous)))
        size-key (get ch-map :flow-size)
        sizes (map #(get-in % [:channels size-key]) events)
        protocols-in-input? (boolean
                              (some (fn [ev]
                                      (some #(contains? % :protocol) (:flows ev)))
                                    events))]
    {:variant variant :seed 403 :groups groups :entities entities
     :self-label (when-not (= variant :withheld-self-label)
                   (if (= variant :swapped-self-label) :h1 :h0))
     :channel-order [:flow-size :anomaly] :channel-map ch-map
     :channel-schemas channel-schemas
     :flows flows :flow-count (count flows)
     :flow-records flows
     :anomaly-events anomalous-events :anomaly-event-set network-anomaly-events
     :anomalous-records (count anomalous)
     :protocol-labels-present? (not protocol-withheld?)
     :protocol-labels-in-input? (and (not protocol-withheld?) protocols-in-input?)
     :stats {:flow-size {:n (count sizes)
                         :sum (reduce + 0 sizes)
                         :min (apply min sizes)
                         :max (apply max sizes)}
             :anomaly {:events 300 :records (/ (count flows) 300)
                       :anomalous-records (count anomalous)}}
     :events events :input input :state state}))

;; --- Repo-token E3 fixture (seed 404) --------------------------------------

(defn tokenized-adapter
  "Repo-token E3 adapter wrapping the existing frozen dataset fixture.
  Returns generic opaque tokens/relations/events + exact counts/digests."
  ([] (tokenized-adapter nil))
  ([variant]
   (let [variant (or variant :full)
         sources (edn/read-string (slurp "bench/fixtures/holon_567f563_src_holon.edn"))
         ds (ev/e3-dataset sources)
         original-ids (:ids ds)
         idx (into {} (map-indexed (fn [i id] [id i]) original-ids))
         n (count original-ids)
         tok (fn [i] (keyword (str "e3-t" (long i))))
         tki (fn [id] (tok (get idx id)))
         withheld-hints? (contains? #{:withheld-all-hints :withheld-hints} variant)
         rels (vec (for [{:keys [a b weight]} (get-in ds [:hints :relations])]
                     {:a (tki a) :b (tki b) :weight (double weight)}))
         ;; deterministic opaque group/hierarchy IDs, members opaque tokens
         ds-groups (:groups ds)
         ds-hier (:hierarchy ds)
         group-entries
         (vec (map-indexed
               (fn [gi [k members]]
                 {:id (keyword (str "g" gi))
                  :members (mapv tki (sort-by #(get idx %) members))})
               (sort-by (comp pr-str key) ds-groups)))
         hier-entries
         (vec (map-indexed
               (fn [hi [k members]]
                 {:id (keyword (str "h" hi))
                  :members (mapv tki (sort-by #(get idx %) members))})
               (sort-by (comp pr-str key) ds-hier)))
         groups group-entries
         hier hier-entries
         walk (:walk ds)
         swap-act? (= variant :swapped-action-efference)
         act-a (if swap-act? :act-0 :act-0)
         eff-e (if swap-act? :act-0 :act-0)
         events (vec (for [t (range 1 (inc (count walk)))
                           :let [node (nth walk (dec t))
                                 tv (tki node)]]
                       {:event-index t
                        :observations [{:entity-id tv :features [0] :value 1.0}]
                        :actions {:action act-a :efference eff-e}}))
         entities (vec (for [i (range n)]
                         (let [id (tok i)]
                           (cond-> {:id id :token id}
                             (not= variant :withheld-self-label)
                             (assoc :self-label?
                                    (= id (if (= variant :swapped-self-label)
                                            (tok 1) (tok 0))))))))
         hints (if withheld-hints?
                 {:relations [] :groups [] :hierarchy []}
                 {:relations rels :groups groups :hierarchy hier})
         input (input/validate-input
                {:entities entities :events events
                 :channel-schemas {}
                 :hints hints})
         walk-idxs (mapv #(get idx %) walk)
         walk-tokens (mapv tok walk-idxs)
         first-evt (get-in events [0 :observations 0 :entity-id])
         last-evt (get-in events [(dec (count events)) :observations 0 :entity-id])
         first-idx (get idx (first walk))
         last-idx (get idx (last walk))]
     {:variant variant :seed 1
      :input input :events events :entities entities
      :relations rels :groups groups :hierarchy hier
      :self-label (when (not= variant :withheld-self-label)
                    (if (= variant :swapped-self-label) (tok 1) (tok 0)))
      :counts {:paths (count sources) :entities n
               :calls (count (:calls ds)) :held (count (:held ds))
               :non-held (count (:non-held ds))
               :groups (count groups) :hierarchy (count hier)
               :relations (count rels) :events (count events)
               :walk (count walk)}
      :first-walk-index first-idx :last-walk-index last-idx
      :first-walk-token (tok first-idx) :last-walk-token (tok last-idx)
      :first-walk-token-index first-idx :last-walk-token-index last-idx
      :first-event-entity first-evt :last-event-entity last-evt
      :first-last-match? (and (= first-evt (tok first-idx))
                              (= last-evt (tok last-idx)))
      :walk-tokens walk-tokens
      :digest (schema/digest input)
      :input-digest (schema/digest input)
      :relations-digest (schema/digest rels)
      :groups-digest (schema/digest groups)
      :hierarchy-digest (schema/digest hier)
      :events-digest (schema/digest events)
      :walk-digest (schema/digest walk-tokens)})))

;; --- Direct affinity-community parity fixture (seed 405) -------------------

(defn direct-parity-edges []
  (let [blocks (mapv #(vec (map col %))
                     [(range 0 4) (range 4 8) (range 8 12)])]
    (vec (concat
          (mapcat (fn [b] (complete-edges b 0.8 true)) blocks)
          (for [i (range 12) j (range (inc i) 12)
                :let [bi (quot i 4) bj (quot j 4)]
                :when (not= bi bj)]
            [(col i) (col j) {:a 0.10 :active? false :last 1}])))))

(defn direct-parity-reference
  "Direct clustering of the fixed seed405 column graph: edges with effective
  affinity at event1 >= split_cut, connected components sorted lex by canonical
  column-ID vectors, keep size>=4, label region:0.. in order."
  [edges]
  (let [adj (reduce (fn [m [a b e]]
                      (if (>= (aff/effective-a e 1) life/split-cut)
                        (-> m (update a (fnil conj #{}) b) (update b (fnil conj #{}) a))
                        m))
                    {} edges)
        cols (mapv col (range 12))
        comps (loop [pending cols out [] seen #{}]
                (if-let [c (first pending)]
                  (if (contains? seen c)
                    (recur (rest pending) out seen)
                    (let [comp (loop [stack [c] acc #{}]
                                 (if-let [x (peek stack)]
                                   (if (contains? acc x)
                                     (recur (pop stack) acc)
                                     (let [acc (conj acc x)]
                                       (recur (into (pop stack)
                                                    (remove #(or (contains? acc %)
                                                                 (contains? seen %))
                                                            (get adj x)))
                                              acc)))
                                   acc))]
                      (recur (rest pending) (conj out (ids/sorted-ids comp))
                             (into seen comp))))
                  out))
        eligible (->> comps
                      (filter #(>= (count %) life/min-region-cols))
                      (sort-by (fn [c] (mapv pr-str c)))
                      vec)]
    (into {} (for [[i c] (map-indexed vector eligible)]
               [(ids/region-id i) (set c)]))))

(defn direct-parity
  "Seed 405 explicit fixed 12-column block graph, 100 empty events. Variant
  controls only optional hints/metadata; parity tolerance 0."
  ([] (direct-parity :full-hints))
  ([variant]
   (let [variant (or variant :full)
         blocks [(vec (range 0 4)) (vec (range 4 8)) (vec (range 8 12))]
         edges (direct-parity-edges)
         s0 (st/make-state {:seed 405 :initial-columns (cols 12)
                            :initial-edges edges})
         group-hints (mapv (fn [b] (mapv col b)) blocks)
         shuffled-coords (rotate-anchors (grid-coords "x" 12 4))
         events (vec (for [t (range 1 101)]
                       (case variant
                         :withheld-all-hints {}
                         :shuffled-anchors
                         {:hints {:groups group-hints
                                  :coordinates shuffled-coords}}
                         {:hints {:groups group-hints}})))
         states (reductions st/commit s0 events)
         s50 (nth states 50)
         s100 (nth states 100)
         reference (direct-parity-reference edges)
         engine-members (into {} (for [[rid r] (:regions s50)]
                                   [rid (set (:members r))]))
         reference-vectors (into {} (for [[rid ms] reference]
                                      [rid (ids/sorted-ids ms)]))]
     {:variant variant :seed 405 :blocks blocks
      :edges edges
      :edge-map (:edges (:affinity s0))
      :edge-list edges
      :states states :s50 s50 :s100 s100
      :reference reference :reference-vectors reference-vectors
      :engine-members engine-members
      :parity? (= reference engine-members)})))
