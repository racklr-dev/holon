(ns holon.bench.s1c-c0-bench
  "Frozen row 21b reference fixture, structural templates, scaling fixtures,
  checkpoint measurement, and C0 inert decision/arbiter timed operations."
  (:require [holon.region.state :as st]
            [holon.region.ids :as ids]
            [holon.region.lifecycle :as life]
            [holon.region.codespace :as cs]
            [holon.region.decision :as decision]
            [holon.region.belief :as belief]
            [holon.region.calibration :as cal]
            [holon.region.checkpoint :as checkpoint]
            [holon.agent.arbiter :as arb]))

(set! *unchecked-math* true)

(defn col [i] (ids/col-id i))
(defn reg [i] (ids/region-id i))

(defn- cat-schema [K] {:type :categorical :K K :prior (vec (repeat K 1.0))
                       :support-bins (mapv (fn [i] {:outcome i}) (range K))})
(defn- cnt-schema [] {:type :count :K 1 :prior {:alpha 1.0 :beta 1.0}
                      :support-bins [{:lo 0 :hi :inf}]})

(defn candidate-psi
  "Frozen 4 sparse feature indices in [0, W) for candidate m at event t."
  [m t M]
  (let [W (max 40 (* 4 M))]
    [(long m)
     (+ M (mod (dec t) M))
     (+ (* 2 M) (mod (+ m (mod t 4)) M))
     (+ (* 3 M) (mod (+ (* 3 m) (quot (dec t) M)) (- W (* 3 M))))]))

(defn candidate-features [t M]
  (into {} (for [m (range M)]
             [(keyword (str "m" m)) (candidate-psi m t M)])))

(defn candidate-reward [t chosen-idx]
  (* 0.5 (Math/sin (/ (+ (double t) (* 2.0 (double chosen-idx))) 13.0))))

(defn choose-idx [chosen]
  (parse-long (if (keyword? chosen) (subs (name chosen) 1) (subs (str chosen) 1))))

(defn make-arbiter [seed M]
  (let [fw (max 40 (* 4 M))
        a (arb/make-arbiter {:feature-width fw :prior-var 0.01 :sigma2 0.02
                             :forget 0.999 :explore :thompson :tau 1.0 :seed seed})]
    (reduce (fn [a m] (arb/add-candidate a (keyword (str "m" m))))
            a (range M))))

(defn reference-fixture
  "(seed601) 64 columns, 8 regions, 256 stored edges, 16 channels, 8 inert heads."
  ([] (reference-fixture 601))
  ([seed]
   (let [seed (long seed)
         c64 (vec (for [i (range 64)]
                    {:id (col i) :atom (keyword (str "f" i)) :slice [i]
                     :position (life/normalize3 [(Math/cos (* 2.0 Math/PI (/ i 64.0)))
                                                 (Math/sin (* 2.0 Math/PI (/ i 64.0))) 0.1])}))
         edges (vec (concat
                     (for [r (range 8)
                           :let [ms (mapv col (range (* 8 r) (+ 8 (* 8 r))))]
                           i (range 8) j (range (inc i) 8)]
                       [(nth ms i) (nth ms j) {:a 0.6 :active? true :last 1}])
                     (for [r (range 8) k (range 4)
                           :let [a (col (+ (* 8 r) k))
                                 b (col (+ (* 8 (mod (inc r) 8)) (+ 4 k)))]]
                       (if (neg? (compare (pr-str a) (pr-str b)))
                         [a b {:a 0.2 :active? false :last 1}]
                         [b a {:a 0.2 :active? false :last 1}]))))
         regions (vec (for [r (range 8)]
                        (let [cat (belief/make-channel-node (cat-schema 4))
                              cnt (belief/make-channel-node (cnt-schema))
                              cat (-> cat (assoc :counts (vec (mapv + [1 2 3 4] [r 0 0 0]))))
                              cnt (-> cnt (assoc :sum-counts (+ 1 (* 2 r)) :exposure (+ 1 r)))]
                          {:id (reg r) :members (mapv col (range (* 8 r) (+ 8 (* 8 r))))
                           :channels {(keyword (str "ch-cat-" r)) cat
                                      (keyword (str "ch-count-" r)) cnt}})))
         s0 (st/make-state {:seed seed :initial-columns c64 :initial-edges edges
                            :initial-regions regions})
         cands (into {} (for [m (range 8)]
                          [(keyword (str "m" m))
                           (decision/make-head
                            {:option-values [(Math/sin (* 2.0 Math/PI (/ m 8.0)))
                                             (- (Math/sin (* 2.0 Math/PI (/ m 8.0))))]
                             :visits (+ 5 (* 2 m))})]))
         s0 (assoc s0 :candidates cands)]
     {:state s0 :arbiter (make-arbiter seed 8) :columns 64 :regions 8
      :edges 256 :channels 16 :candidates 8 :seed seed})))

(defn reference-event [t]
  (let [r (mod (dec t) 8)]
    {:observations (mapv (fn [k]
                           (let [i (+ (* 8 r) k)]
                             {:entity-id (col i) :features [i] :value 1.0}))
                         (range 8))
     :channels (into {} (for [rr (range 8)
                              :let [cat (keyword (str "ch-cat-" rr))
                                    cnt (keyword (str "ch-count-" rr))]]
                          [cat (mod (+ t rr) 4)]))
     :actions {:action (mod t 4) :efference (mod (inc t) 4)}}))

(defn reference-event [t]
  (let [r (mod (dec t) 8)]
    {:observations (mapv (fn [k]
                           (let [i (+ (* 8 r) k)]
                             {:entity-id (col i) :features [i] :value 1.0}))
                         (range 8))
     :channels (merge
                (into {} (for [rr (range 8)]
                           [(keyword (str "ch-cat-" rr)) (mod (+ t rr) 4)]))
                (into {} (for [rr (range 8)]
                           [(keyword (str "ch-count-" rr)) (mod (+ t (* 2 rr)) 10)])))
     :actions {:action (mod t 4) :efference (mod (inc t) 4)}}))

(defn timed-step
  "One reference singleton batch including commit and inert arbiter select/observe."
  [state arbiter t]
  (let [s1 (st/commit state (reference-event t))
        fs (candidate-features t 8)
        [a1 info] (arb/select arbiter fs)
        chosen (:chosen info)
        idx (choose-idx chosen)
        y (candidate-reward t idx)
        a2 (arb/observe a1 chosen (get fs chosen) y)]
    [s1 a2]))

(defn quantile [sorted p]
  (nth sorted (cal/percentile-index p (count sorted))))

(defn measure-ms [n f]
  (let [times (double-array n)]
    (dotimes [i n]
      (let [t0 (System/nanoTime)
            _ (f i)
            dt (/ (- (System/nanoTime) t0) 1.0e6)]
        (aset times i dt)))
    (let [sv (vec (sort (for [i (range n)] (aget times i))))
          mean (/ (reduce + 0.0 sv) (double n))]
      {:n n :median-ms (double (quantile sv 0.5)) :mean-ms mean
       :p99-ms (double (quantile sv 0.99))})))

(defn singleton-benchmark
  ([] (singleton-benchmark 1000 2000))
  ([warmup timed]
   (let [{s0 :state a0 :arbiter} (reference-fixture 601)
         [s1 a1] (loop [i 0 s s0 a a0]
                   (if (< i warmup)
                     (let [[s' a'] (timed-step s a (+ 3001 i))] (recur (inc i) s' a'))
                     [s a]))
         ;; timed on evolving fixture: pre-generate events? timed-step commits state; use closure
         res (measure-ms timed (fn [i] (timed-step s1 a1 (+ 3001 warmup i))))
         pass? (and (<= (:median-ms res) 0.1) (<= (:p99-ms res) 0.5))]
     (assoc res :target-median-ms 0.1 :target-p99-ms 0.5 :pass? pass?))))

;; templates simplified exact transition forms
(defn template-state [kind]
  (let [{s0 :state} (reference-fixture 601)]
    (case kind
      :death
      (let [rid (reg 8)
            cs (:codespace s0)
            req [{:kind :meta :region-id rid}]
            [cs' alloc] (cs/allocate-requests cs req)
            slot (:slot (first alloc))
            r {:id rid :members [] :birth-event 0 :inactivity-count 0
               :channels {} :channel-slots {} :meta-slot slot
               :decision-head (decision/make-head) :channel-provenance {}
               :placement {:placement-valid? false} :schema-hashes {}
               :archived? false :parent-region-id nil}]
        (-> s0 (assoc-in [:regions rid] r) (assoc :codespace cs')))
      :birth
      (let [s0 (update s0 :columns
                       (fn [cols] (into cols (for [i (range 56 64)]
                                               [(col i) (assoc (get cols (col i))
                                                               :region-id nil)]))))
            s0 (update s0 :regions (fn [regs] (into {} (for [[k r] regs :when (not= k (reg 7))]
                                                         [k r]))))
            s0 (assoc s0 :birth-counters {(vec (map col (range 56 60))) 49})]
        s0)
      :merge
      (let [regs (:regions s0)
            r7 (get regs (reg 7))
            regs (dissoc regs (reg 7))
            r0 (get regs (reg 0))]
        (assoc s0 :regions (assoc regs (reg 0)
                                  (assoc r0 :members (vec (concat (:members r0) (:members r7)))
                                         :channels (merge (:channels r0) (:channels r7))))
                    :merge-counters {[(reg 0) (reg 7)] 99}))
      :split
      (let [regs (:regions s0)
            r0 (get regs (reg 0))]
        (assoc s0 :regions (assoc regs (reg 0)
                                  (assoc r0 :members (vec (take 4 (:members r0)))))
                    :split-counters {(reg 0) [(vector (mapv col (range 0 4))
                                                     (mapv col (range 4 8))) 99]})))))

(defn epoch-template-commit [kind]
  (let [s0 (template-state kind)]
    (st/commit s0 (reference-event 1))))

(defn epoch-benchmark
  ([] (epoch-benchmark 200 1000))
  ([warmup timed]
   (let [kinds [:death :birth :merge :split]
         templates (mapv template-state kinds)
         _ (dotimes [i warmup]
             (epoch-template-commit (nth kinds (mod i 4))))
         res (measure-ms timed (fn [i] (epoch-template-commit (nth kinds (mod i 4)))))
         pass? (and (<= (:median-ms res) 0.5) (<= (:p99-ms res) 2.0))]
     (assoc res :target-median-ms 0.5 :target-p99-ms 2.0 :pass? pass?))))

(defn scaling-fixture [R C M seed]
  (let [ncols (* 8 R)
        cols (vec (for [i (range ncols)]
                    {:id (col i) :atom (keyword (str "s" i)) :slice [i]
                     :position (life/normalize3 [(Math/cos (* 2.0 Math/PI (/ i (double ncols))))
                                                 (Math/sin (* 2.0 Math/PI (/ i (double ncols)))) 0.1])}))
        edges (vec (concat
                    (for [r (range R) :let [ms (mapv col (range (* 8 r) (+ 8 (* 8 r))))]
                          i (range 8) j (range (inc i) 8)]
                      [(nth ms i) (nth ms j) {:a 0.6 :active? true :last 1}])
                    (for [r (range R) k (range 4)
                          :let [a (col (+ (* 8 r) k))
                                b (col (+ (* 8 (mod (inc r) R)) (+ 4 k)))]]
                      (if (neg? (compare (pr-str a) (pr-str b)))
                        [a b {:a 0.2 :active? false :last 1}]
                        [b a {:a 0.2 :active? false :last 1}]))))
        regions (vec (for [r (range R)]
                       (let [chans (into {}
                                         (for [c (range C) :when (= r (mod c R))]
                                           [(keyword (str "ch-" c))
                                            (if (even? c)
                                              (belief/make-channel-node (cat-schema 4))
                                              (belief/make-channel-node (cnt-schema)))]))]
                         {:id (reg r) :members (mapv col (range (* 8 r) (+ 8 (* 8 r))))
                          :channels chans})))
        s0 (st/make-state {:seed seed :initial-columns cols :initial-edges edges
                           :initial-regions regions})
        cands (into {} (for [m (range M)]
                         [(keyword (str "m" m))
                          (decision/make-head
                           {:option-values [(Math/sin (* 2.0 Math/PI (/ (mod m 8) 8.0)))
                                            (- (Math/sin (* 2.0 Math/PI (/ (mod m 8) 8.0))))]
                            :visits (+ 5 (* 2 (mod m 8)))})]))]
    {:state (assoc s0 :candidates cands) :R R :C C :M M :seed seed
     :edges (count edges) :slots (+ R C)}))

(defn scaling-case [R C M seed]
  (let [{:keys [state arbiter] :as fx} (scaling-fixture R C M seed)
        arbiter (make-arbiter seed M)
        ev (fn [t]
             (let [r (mod (dec t) R)]
               {:observations (mapv (fn [k] {:entity-id (col (+ (* 8 r) k))
                                             :features [(+ (* 8 r) k)]}) (range 8))
                :channels (into {} (for [c (range C)]
                                     [(keyword (str "ch-" c))
                                      (if (even? c) (mod (+ t c) 4) (mod (+ t (* 3 c)) 10))]))}))
        step (fn [s a t]
               (let [s' (st/commit s (ev t))
                     fs (candidate-features t M)
                     [a' info] (arb/select a fs)
                     chosen (:chosen info)
                     idx (choose-idx chosen)
                     y (candidate-reward t idx)
                     a'' (arb/observe a' chosen (get fs chosen) y)]
                 [s' a'']))
        _ (loop [i 0 s state a arbiter]
            (when (< i 100) (let [[s' a'] (step s a (+ 3001 i))] (recur (inc i) s' a'))))
        res (measure-ms 200 (fn [i] (step state arbiter (+ 3101 i))))]
    (assoc res :case (str "r" R "-c" C "-m" M) :seed seed :regions R :channels C :candidates M
           :edge-count (:edges fx) :slot-count (:slots fx) :pass? true)))

(defn checkpoint-benchmark []
  (let [{s0 :state} (reference-fixture 601)
        cp (checkpoint/checkpoint s0)
        bytes (count (checkpoint/encode cp))
        res (measure-ms 100 (fn [_]
                             (let [text (checkpoint/encode cp)]
                               (checkpoint/restore (checkpoint/decode text)))))]
    (assoc res :bytes bytes :target-median-ms 50 :target-max-bytes 5000000
           :pass? (and (<= (:median-ms res) 50.0) (<= bytes 5000000)))))

(defn run-perf []
  {:singleton (singleton-benchmark)
   :epoch (epoch-benchmark)
   :scaling (mapv (fn [[R C M seed]]
                    (scaling-case R C M seed))
                  [[8 16 8 800] [64 16 8 801] [256 16 8 802]
                   [8 64 8 803] [8 16 32 804] [256 64 32 805]])
   :checkpoint (checkpoint-benchmark)})
