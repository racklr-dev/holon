(ns holon.columns.spatial-pooler-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.connections :as conn]
            [holon.columns.spatial-pooler :as sp]
            [holon.rng :as rng]
            [holon.sdr :as sdr]
            [holon.store :as store]))

(def numb-bits 127)
(def numb-on-bits 21)
(def numb-max 100)
(def n-in-items 5)
(def bit-width (* numb-bits n-in-items))

(def params
  {:column-dimensions [1000]
   :input-size bit-width
   :ff-potential-radius 0.5
   :duty-cycle-period 600
   :depth 1
   :distal {:max-segments 1}
   :lateral-synapses? false})

(defn- linear-bits [offset x]
  (let [x (max 0.0 (min (double numb-max) (double x)))
        z (/ x (double numb-max))
        i (long (* z (- numb-bits numb-on-bits)))]
    (map #(+ (long offset) (long %)) (range i (+ i numb-on-bits)))))

(defn- encode-input [values]
  (sdr/sdr
   (mapcat (fn [j v] (linear-bits (* j numb-bits) v)) (range) values)))

(defn- input-seq [n]
  (let [r (rng/make-rng 42)]
    (vec (for [_ (range n)]
           (vec (for [_ (range n-in-items)] (rng/next-int! r numb-max)))))))

(defn- quantile [xs p]
  (let [s (vec (sort xs))]
    (nth s (long (* (double p) (dec (count s)))))))

(defn- connected-count [sp col]
  (let [sg (:proximal-sg sp)
        pcon (double (get-in (:params sp) [:proximal :perm-connected]))
        ^longs sh (:seg-head sg)
        ^longs spv (:syn-pre sg)
        ^longs sn (:syn-next sg)
        ^doubles sper (:syn-perm sg)]
    (loop [e (aget sh (long col)) c 0]
      (if (>= e 0)
        (recur (aget sn e) (if (>= (aget sper e) pcon) (inc c) c))
        c))))

(deftest spatial-pooling-comportex-acceptance
  (let [inputs (input-seq 500)
        [htm1 actives]
        (reduce (fn [[p acts] vals]
                  (let [[p' info] (sp/step! p (encode-input vals))]
                    [p' (conj acts (vec (:active-columns info)))]))
                [(sp/make-sp params) []]
                inputs)
        n-cols (:n-columns htm1)
        duty (vec (:active-duty-cycles htm1))
        boosts (vec (:boosts htm1))]
    (testing "Column activation is distributed and moderated."
      (is (pos? (count (last actives))) "Some columns are active.")
      (is (pos? (quantile duty 0.9))
          "At least 10% of columns have been active.")
      (let [nactive-ts (map count (subvec actives 400 500))]
        (is (every? #(< (long %) (* n-cols 0.20)) nactive-ts)
            "Inhibition limits active columns in each time step."))
      (let [nsyns (map #(connected-count htm1 %) (range n-cols))]
        (is (>= (apply min nsyns) 1)
            "All columns have at least one connected input synapse."))
      (is (== 1.0 (quantile boosts 0.1))
          "At least 10% of columns are unboosted."))
    (testing "Column activation acts as a Locality Sensitive Hashing function."
      (let [base [50 50 50 50 50]
            run (fn [delta]
                  (let [[_ info] (sp/step! htm1 (encode-input (mapv #(+ % delta) base)) false)]
                    (set (vec (:active-columns info)))))
            m (into {} (map (fn [[k d]] [k (run d)])
                            [[:orig 0] [:near 2] [:mid 8] [:far 25]]))
            inter (fn [a b] (count (clojure.set/intersection (m a) (m b))))]
        (is (> (inter :orig :near) (* 0.5 (count (m :orig)))))
        (is (< (inter :orig :mid) (inter :orig :near)))
        (is (< (inter :orig :far) (inter :orig :mid)))))))

(deftest spatial-pooler-determinism-and-checkpoint
  (let [inputs (take 40 (input-seq 40))
        run (fn [p n]
              (reduce (fn [[p acts] vals]
                        (let [[p' info] (sp/step! p (encode-input vals))]
                          [p' (conj acts (vec (:active-columns info)))]))
                      [p []] (take n inputs)))
        [p-a acts-a] (run (sp/make-sp params) 40)
        [p-b acts-b] (run (sp/make-sp params) 40)]
    (is (= acts-a acts-b) "same seed and inputs give identical active columns")
    (is (= (vec (:boosts p-a)) (vec (:boosts p-b))))
    (is (= (vec (:active-duty-cycles p-a)) (vec (:active-duty-cycles p-b))))
    (let [[p-mid _] (run (sp/make-sp params) 20)
          {:keys [meta data]} (sp/encode-sp p-mid)
          restored (sp/decode-sp meta data)
          st (store/memory-store)
          _ (sp/save-sp! st "sp-row" p-mid)
          loaded (sp/load-sp st "sp-row")
          [orig next-a] (run p-mid 20)
          [rebuilt next-b] (run restored 20)
          [_ next-c] (run loaded 20)]
      (is (= next-a next-b) "restored pooler continues identically")
      (is (= next-a next-c) "store save/load continues identically")
      (is (= (vec (:active-duty-cycles orig)) (vec (:active-duty-cycles rebuilt))))
      (is (= (vec (:overlap-duty-cycles orig)) (vec (:overlap-duty-cycles rebuilt))))
      (is (= (vec (:boosts orig)) (vec (:boosts rebuilt))))
      (is (= (vec (get-in orig [:proximal-sg :syn-perm]))
             (vec (get-in rebuilt [:proximal-sg :syn-perm]))))
      (is (thrown? Exception (sp/decode-sp (assoc meta :version 99) data))))))

(deftest topography-inhibition-and-homeostasis-helpers
  (let [t1 (sp/make-topography [10])
        t2 (sp/make-topography [3 2])]
    (is (= [10] (sp/dimensions t1)))
    (is (= 10 (sp/topo-size t1)))
    (is (= 4 (sp/index-of-coordinates t1 4)))
    (is (= [2 1] (sp/coordinates-of-index t2 5)))
    (is (= 5 (sp/index-of-coordinates t2 [2 1])))
    (is (= 2.0 (sp/coord-distance t1 1 3)))
    (is (= 2.0 (sp/coord-distance t2 [0 0] [2 1])))
    (is (= #{2 4} (set (sp/neighbours-indices t1 3 1 0))))
    (is (= #{0 2} (set (sp/neighbours-indices t1 1 1 0))))
    (is (= #{1 3 4} (set (sp/neighbours-indices t2 0 1 0))))
    (is (= [0 1 2] (sp/neighbours-indices t1 0 2 -1))))
  (testing "global and local inhibition"
    (let [exc {0 5.0 1 4.0 2 3.0 3 2.0 4 1.0}]
      (is (= [0 1] (sp/inhibit-globally exc 2)))
      (is (= [0 1] (sp/inhibit-globally {0 5.0 1 5.0} 2)))
      (let [sel (sp/inhibit-locally exc (sp/make-topography [5]) 1 1 2)]
        (is (= 2 (count sel)))
        (is (= 0 (first sel)))
        (is (not (contains? (set sel) 1)) "neighbor 1 is inhibited by 0"))))
  (testing "boosting, duty cycles and adjustment helpers"
    (is (== 1.5 (sp/boost-factor 0.0 1.0 0.5 1.5)))
    (is (== 1.0 (sp/boost-factor 0.5 1.0 0.5 1.5)))
    (is (== 1.0 (sp/boost-factor 1.0 1.0 0.5 1.5)))
    (let [bf (sp/boost-factors-global [0.0 0.5 1.0] {:boost-active-duty-ratio 0.5
                                                      :max-boost 1.5})]
      (is (== 1.5 (double (nth bf 0))))
      (is (== 1.0 (double (nth bf 2)))))
    (is (= [0.55 0.45] (mapv #(/ (Math/round (* 100.0 %)) 100.0)
                              (sp/update-duty-cycles [0.5 0.5] [0] 10))))
    (is (= [0.45 0.45] (sp/update-duty-cycles [0.5 0.5] [] 10)))))

(deftest spatial-pooler-local-inhibition-boosting-and-growth
  (let [p0 (sp/make-sp {:column-dimensions [24]
                        :input-size 40
                        :ff-potential-radius 1.0
                        :ff-init-frac 0.5
                        :activation-level 0.25
                        :spatial-pooling :local-inhibition
                        :max-boost 1.5
                        :boost-active-duty-ratio 0.95
                        :boost-active-every 5
                        :adjust-overlap-duty-ratio 0.5
                        :adjust-overlap-every 5
                        :float-overlap-duty-ratio 0.5
                        :float-overlap-every 5
                        :inh-radius-every 5
                        :proximal {:stimulus-threshold 1 :learn-threshold 1
                                   :max-synapse-count 12 :new-synapse-count 4
                                   :grow? true :punish? true}})
        ins (vec (for [i (range 20)]
                   (long-array (range (mod (* i 3) 30) (+ (mod (* i 3) 30) 10)))))
        [p1 infos] (reduce (fn [[p is] x]
                             (let [[p' info] (sp/step! p x)]
                               [p' (conj is info)]))
                           [p0 []] ins)]
    (is (every? #(<= 1 (count (:active-columns %)) 6) infos)
        "local inhibition respects activation level")
    (is (every? #(apply < (vec (:active-columns %))) infos)
        "active column SDR is sorted")
    (is (some #(> (double %) 1.0) (vec (:boosts p1)))
        "periodic boost raises under-active columns")
    (is (every? #(<= 1.0 (double %) 1.5) (vec (:boosts p1))))
    (is (pos? (:timestep p1)))))

(deftest spatial-pooler-bench
  (let [bit-width 635
        p0 (sp/make-sp params)
        r (rng/make-rng 7)
        inputs (vec (for [_ (range 130)]
                      (encode-input (vec (for [_ (range n-in-items)]
                                           (rng/next-int! r 100))))))
        p (loop [p p0 xs (take 30 inputs)]
            (if (seq xs)
              (recur (first (sp/step! p (first xs))) (rest xs))
              p))
        test-inputs (subvec inputs 30 130)
        t0 (System/nanoTime)]
    (doseq [x test-inputs] (sp/step! p x))
    (let [ms (/ (- (System/nanoTime) t0) 1e6)
          per-step (/ ms (count test-inputs))]
      (is (< per-step 5.0)
          (str "1000 columns / 635 bits step should be under 5ms, was " per-step))
      (println (format "spatial-pooler bench: %.3f ms/step (1000 cols, 635 bits, 105 active)" per-step)))))


(deftest spatial-pooler-validates-compatibility-limits
  (doseq [opts [{:proximal {:max-segments 2}}
                {:distal {:max-segments 2}}
                {:proximal {:learn-threshold -1}}
                {:proximal {:learn-threshold 1.5}}
                {:proximal {:perm-stable-inc -0.1}}
                {:proximal {:perm-stable-inc Double/NaN}}]]
    (is (thrown? Exception (sp/make-sp opts))
        (str "unsupported inert option should be rejected: " opts)))
  (is (map? (sp/make-sp {:proximal {:learn-threshold 7
                                    :perm-stable-inc 0.15}})))
  (testing "decode-sp rejects malformed meta, scalar counts, lengths and data"
    (let [p (sp/make-sp {:column-dimensions [16] :input-size 24})
          {:keys [meta data]} (sp/encode-sp p)]
      (is (thrown? Exception (sp/decode-sp meta "not-bytes")))
      (is (thrown? Exception (sp/decode-sp (assoc meta :conn-scalars nil) data)))
      (is (thrown? Exception (sp/decode-sp (assoc meta :version 99) data)))
      (is (thrown? Exception (sp/decode-sp meta (byte-array 0))))
      (is (thrown? Exception
                   (sp/decode-sp (assoc meta :conn-scalars
                                        (assoc (:conn-scalars meta) :seg-cap 999))
                                 data)))
      (is (thrown? Exception
                   (sp/decode-sp (assoc meta :conn-scalars
                                        (assoc (:conn-scalars meta) :syn-count -1))
                                 data)))
      (is (thrown? Exception (sp/decode-sp (assoc meta :n-columns 0) data)))
      (is (thrown? Exception (sp/decode-sp (assoc meta :rng []) data)))
      (is (thrown? Exception (sp/decode-sp (assoc-in meta [:params :proximal :max-segments] 2)
                                      data))))))

(deftest stale-sp-handle-fails-fast
  (let [opts {:column-dimensions [64] :input-dimensions [256] :random-seed 7
              :proximal {:grow? true :max-synapse-count 300 :new-synapse-count 12}}
        gen (fn [seed] (long-array (vec (rng/sample-indices (rng/make-rng seed) 256 20))))
        p0 (sp/make-sp opts)
        [p1 _] (sp/step! p0 (gen 1) true)]
    (is (thrown-with-msg? Exception #"stale connection handle"
                          (sp/step! p0 (gen 2) true))
        "learning through a stale SP handle throws instead of hanging")
    (is (some? (first (sp/step! p1 (gen 2) true)))
        "the returned handle keeps learning")
    (is (some? (sp/active-columns p0 (gen 3)))
        "inference reads through the old handle remain allowed")))
