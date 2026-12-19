(ns holon.replay-equivalence-test
  "Split-run equivalence tests: run the first half of a stream, checkpoint /
  snapshot, restore fresh, run the second half, and assert the result is
  bit-exact with an uninterrupted run over the whole stream."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.bench.s1c-c0-fixtures :as fx]
            [holon.columns.checkpoint :as cols-ck]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.lattice.model :as lat]
            [holon.lattice.store :as lst]
            [holon.memory.gla :as gla]
            [holon.region.checkpoint :as cp]
            [holon.region.decision :as decision]
            [holon.region.ids :as ids]
            [holon.region.provenance :as prov]
            [holon.region.schema :as schema]
            [holon.region.state :as st]
            [holon.rng :as rng]
            [holon.scope.discover :as scope]
            [holon.scope.runtime :as rt]
            [holon.spatial.online :as online]
            [holon.store :as store]))

(def ^:private double-array-class (Class/forName "[D"))
(def ^:private long-array-class (Class/forName "[J"))
(def ^:private int-array-class (Class/forName "[I"))
(def ^:private byte-array-class (Class/forName "[B"))

(defn- double-array-bits [^doubles a]
  (mapv #(Double/doubleToLongBits (aget a %)) (range (alength a))))

(defn- long-array-vals [^longs a]
  (mapv #(aget a %) (range (alength a))))

(defn- int-array-vals [^ints a]
  (mapv #(aget a %) (range (alength a))))

(defn- byte-array-vals [^bytes a]
  (mapv #(aget a %) (range (alength a))))

(defn bit-exact?
  "Recursive bit-exact equality over maps/vectors/primitive arrays. Doubles
  compare by doubleToLongBits so signed zero and NaN payloads matter too."
  [a b]
  (cond
    (and (nil? a) (nil? b)) true
    (or (nil? a) (nil? b)) false
    (and (instance? double-array-class a) (instance? double-array-class b))
    (= (double-array-bits a) (double-array-bits b))
    (or (instance? double-array-class a) (instance? double-array-class b)) false
    (and (instance? long-array-class a) (instance? long-array-class b))
    (= (long-array-vals a) (long-array-vals b))
    (or (instance? long-array-class a) (instance? long-array-class b)) false
    (and (instance? int-array-class a) (instance? int-array-class b))
    (= (int-array-vals a) (int-array-vals b))
    (or (instance? int-array-class a) (instance? int-array-class b)) false
    (and (instance? byte-array-class a) (instance? byte-array-class b))
    (= (byte-array-vals a) (byte-array-vals b))
    (or (instance? byte-array-class a) (instance? byte-array-class b)) false
    (and (map? a) (map? b))
    (and (= (set (keys a)) (set (keys b)))
         (every? (fn [k] (bit-exact? (get a k) (get b k))) (keys a)))
    (and (set? a) (set? b)) (= a b)
    (and (sequential? a) (sequential? b))
    (and (= (count a) (count b))
         (every? true? (map bit-exact? a b)))
    :else (= a b)))

;; --- 1. region/state -------------------------------------------------------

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

(defn- split-s0 []
  (let [c8 (mapv fx/col (range 8))
        ch-a (merge (fx/channel-binary 2) {:successes 3 :failures 1})
        ch-b (merge (fx/channel-binary 2) {:successes 2 :failures 5})
        ch-c (merge (fx/channel-binary 2) {:successes 4 :failures 2})
        head-a (decision/make-head {:option-values [1.0 0.0] :visits 10
                                    :schema schema/decision-schema})]
    (add-prov-scope
     (st/make-state
      {:seed 316 :initial-columns (fx/cols 8) :initial-edges (fx/split-edges-303)
       :initial-regions
       [{:id (fx/reg 0) :members c8
         :channels {:ch-a ch-a :ch-b ch-b :ch-c ch-c}
         :decision-head head-a
         :channel-provenance {:ch-a #{(fx/col 0) (fx/col 1)}
                              :ch-b #{(fx/col 4) (fx/col 5)}
                              :ch-c #{(fx/col 1) (fx/col 4)}}}]}))))

(defn- merge-s0 []
  (let [c8 (mapv fx/col (range 8))
        a (vec (take 4 c8)) b (vec (drop 4 c8))
        shared (fx/channel-count 1)
        incomp-a {:type :categorical :K 4 :prior [1 1 1 1]
                  :support-bins (mapv (fn [i] {:outcome i}) (range 4))}
        incomp-b {:type :categorical :K 5 :prior [1 1 1 1 1]
                  :support-bins (mapv (fn [i] {:outcome i}) (range 5))}
        head-a (decision/make-head {:option-values [1.0 0.0] :visits 10
                                    :schema schema/decision-schema})
        head-b (decision/make-head {:option-values [0.0 1.0] :visits 30})]
    (add-prov-scope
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
                       (fx/reg 1) {:meta 3 :channels {:ch-shared [4] :ch-incompat [5]}}}}))))

(defn- death-s0 []
  (let [c4 (mapv fx/col (range 4))]
    (add-prov-scope
     (st/make-state
      {:seed 318 :initial-columns (fx/cols 4)
       :initial-edges (fx/complete-edges c4 0.8 true)
       :initial-regions [{:id (fx/reg 0) :members c4
                          :channels {:ch (fx/channel-count 1)}}]}))))

(defn- run-region-events [state evs]
  (reduce st/commit state evs))

(defn- region-split-run [s0 evs split-at]
  (let [first-half (take split-at evs)
        second-half (drop split-at evs)
        mid-live (run-region-events s0 first-half)
        cp-text (cp/encode (cp/checkpoint mid-live))
        restored (cp/restore cp-text)
        final-live (run-region-events mid-live second-half)
        final-restored (run-region-events restored second-half)
        final-fresh (run-region-events (run-region-events s0 first-half) second-half)
        ;; one additional event after the split boundary to catch hidden
        ;; post-restore state divergence (ledgers/caches/epochs/rng).
        extra-live (run-region-events final-live (repeat 5 {}))
        extra-restored (run-region-events final-restored (repeat 5 {}))]
    {:mid mid-live
     :restored restored
     :final final-live
     :final-restored final-restored
     :extra extra-live
     :extra-restored extra-restored
     :mid-cp cp-text
     :restored-cp (cp/encode (cp/checkpoint restored))
     :final-cp (cp/encode (cp/checkpoint final-live))
     :final-restored-cp (cp/encode (cp/checkpoint final-restored))
     :final-fresh-cp (cp/encode (cp/checkpoint final-fresh))
     :extra-cp (cp/encode (cp/checkpoint extra-live))
     :extra-restored-cp (cp/encode (cp/checkpoint extra-restored))}))

(deftest region-checkpoint-split-run-bit-exact
  (testing "split lifecycle: second half contains the split event"
    (let [r (region-split-run (split-s0) (repeat 120 {}) 60)
          mid (:mid r) final (:final r)]
      (is (= #{:region:0} (set (keys (:regions mid)))))
      (is (= #{:region:0 :region:1} (set (keys (:regions final)))))
      (is (seq (:remap-ledger final)))
      (is (= 2 (count (:regions final))))
      (is (= (:mid-cp r) (:restored-cp r)) "checkpoint text round-trips exactly")
      (is (= (:final-cp r) (:final-restored-cp r))
          "split-run final state is bit-exact with uninterrupted run")
      (is (= (:final-cp r) (:final-fresh-cp r)))
      (is (= (:extra-cp r) (:extra-restored-cp r))
          "post-restore continuation remains bit-exact")))
  (testing "merge lifecycle: second half contains the merge event"
    (let [r (region-split-run (merge-s0) (repeat 120 {}) 60)
          mid (:mid r) final (:final r)]
      (is (= #{:region:0 :region:1} (set (keys (:regions mid)))))
      (is (= #{:region:0} (set (keys (:regions final)))))
      (is (= {:region:1 :region:0} (:consumer-remap final)))
      (is (seq (:remap-ledger final)))
      (is (= (:mid-cp r) (:restored-cp r)))
      (is (= (:final-cp r) (:final-restored-cp r)))
      (is (= (:final-cp r) (:final-fresh-cp r)))
      (is (= (:extra-cp r) (:extra-restored-cp r)))))
  (testing "death lifecycle: second half contains the death event"
    (let [r (region-split-run (death-s0) (repeat 210 {}) 100)
          mid (:mid r) final (:final r)]
      (is (= #{:region:0} (set (keys (:regions mid)))))
      (is (empty? (:regions final)))
      (is (empty? (:columns final)))
      (is (= #{:col:0 :col:1 :col:2 :col:3}
             (get-in final [:ids :tombstones :columns])))
      (is (= (:mid-cp r) (:restored-cp r)))
      (is (= (:final-cp r) (:final-restored-cp r)))
      (is (= (:final-cp r) (:final-fresh-cp r)))
      (is (= (:extra-cp r) (:extra-restored-cp r))))))

(deftest region-checkpoint-rng-state-split-run
  (let [r (rng/make-rng 901)
        _ (dotimes [_ 3] (rng/next-long! r))
        c2 (mapv fx/col (range 2))
        s0 (-> (st/make-state {:seed 901
                               :initial-columns (fx/cols 2)
                               :initial-regions [{:id (fx/reg 0) :members c2}]})
               (assoc-in [:rng-registry :sampling :state] r))
        mid (reduce st/commit s0 (repeat 12 {}))
        cp-text (cp/encode (cp/checkpoint mid))
        restored (cp/restore cp-text)
        expected (rng/next-long! r)
        restored-rng (get-in restored [:rng-registry :sampling :state])
        got (rng/next-long! restored-rng)]
    (is (= (type r) (type restored-rng)))
    (is (= expected got) "RNG stream continues bit-exactly after restore")
    (is (= (cp/encode (cp/checkpoint mid))
           (cp/encode (cp/checkpoint restored)))
        "RNG long-array state is serialized back exactly")
    (let [evs (repeat 8 {})
          live (reduce st/commit mid evs)
          fresh (reduce st/commit restored evs)]
      (is (= (cp/encode (cp/checkpoint live))
             (cp/encode (cp/checkpoint fresh)))))))

;; --- 2a. columns temporal memory -------------------------------------------

(defn- pair-data [n]
  (let [r (rng/make-rng 77)]
    (vec (for [_ (range n)]
           [(vec (sort (rng/sample-indices r 64 6)))
            (vec (sort (rng/sample-indices r 64 5)))
            (vec (sort (rng/sample-indices r 64 5)))]))))

(def ^:private pair-opts
  {:column-count 64 :basal-input-size 64 :apical-input-size 64
   :cells-per-column 4 :min-threshold 3 :activation-threshold 3
   :reduced-basal-threshold 3 :sample-size 5
   :initial-permanence 0.5 :connected-permanence 0.6
   :permanence-increment 0.1 :permanence-decrement 0.02
   :seed 11})

(defn- run-pair [m data]
  (reduce (fn [m [c b a]] (tm/compute-pair m c b a nil nil true)) m data))

(deftest temporal-memory-pair-split-run-bit-exact
  (let [data (pair-data 12)
        first-half (take 6 data)
        second-half (drop 6 data)
        mid (run-pair (tm/pair-memory pair-opts) first-half)
        {:keys [meta data]} (cols-ck/encode-tm mid)
        restored (cols-ck/decode-tm meta data)
        store-obj (store/memory-store)
        _ (cols-ck/save-tm! store-obj "tm-pair-mid" mid)
        loaded (cols-ck/load-tm store-obj "tm-pair-mid")
        mid-restores? (bit-exact? mid restored)
        mid-loads? (bit-exact? mid loaded)
        live-final (run-pair mid second-half)
        restored-final (run-pair restored second-half)
        loaded-final (run-pair loaded second-half)
        fresh-final (run-pair (run-pair (tm/pair-memory pair-opts) first-half)
                              second-half)]
    (is mid-restores? "encoded pair memory restores bit-exact")
    (is mid-loads? "stored pair memory loads bit-exact")
    (is (bit-exact? live-final restored-final)
        "pair memory split-run final state is bit-exact")
    (is (bit-exact? live-final loaded-final)
        "pair memory store split-run final state is bit-exact")
    (is (bit-exact? fresh-final restored-final)
        "split-run matches uninterrupted run from initial state")))

(def ^:private seq-opts
  {:column-count 64 :apical-input-size 64
   :cells-per-column 4 :min-threshold 3 :activation-threshold 3
   :reduced-basal-threshold 3 :sample-size 5
   :initial-permanence 0.5 :connected-permanence 0.6
   :permanence-increment 0.1 :permanence-decrement 0.02
   :seed 12})

(defn- seq-patterns [n]
  (let [r (rng/make-rng 78)]
    (vec (repeatedly n #(vec (sort (rng/sample-indices r 64 6)))))))

(defn- run-seq [m pats]
  (reduce (fn [m p] (tm/compute m p nil nil true)) m pats))

(deftest temporal-memory-sequence-split-run-bit-exact
  (let [pats (seq-patterns 18)
        first-half (take 9 pats)
        second-half (drop 9 pats)
        mid (tm/kill-cells! (run-seq (tm/sequence-memory seq-opts) first-half) 0.1)
        {:keys [meta data]} (cols-ck/encode-tm mid)
        restored (cols-ck/decode-tm meta data)
        store-obj (store/memory-store)
        _ (cols-ck/save-tm! store-obj "tm-seq-mid" mid)
        loaded (cols-ck/load-tm store-obj "tm-seq-mid")
        has-zombie? (some? (:zombie-permutation mid))
        has-dead? (boolean (seq (:dead mid)))
        mid-restores? (bit-exact? mid restored)
        mid-loads? (bit-exact? mid loaded)
        live-final (run-seq mid second-half)
        restored-final (run-seq restored second-half)
        loaded-final (run-seq loaded second-half)
        fresh-mid (tm/kill-cells!
                   (run-seq (tm/sequence-memory seq-opts) first-half) 0.1)
        fresh-final (run-seq fresh-mid second-half)]
    (is has-zombie?)
    (is has-dead?)
    (is mid-restores?
        "sequence memory with dead cells restores bit-exact")
    (is mid-loads?
        "sequence memory with dead cells loads bit-exact")
    (is (bit-exact? live-final restored-final)
        "sequence memory split-run final state is bit-exact")
    (is (bit-exact? live-final loaded-final)
        "sequence memory store split-run final state is bit-exact")
    (is (bit-exact? fresh-final restored-final)
        "split-run matches uninterrupted run from initial state")))

;; --- 2b. columns spatial pooler --------------------------------------------

(def ^:private sp-test-params
  {:column-dimensions [64]
   :input-size 128
   :activation-level 0.125
   :ff-potential-radius 0.5
   :ff-init-frac 0.25
   :duty-cycle-period 40
   :boost-active-duty-ratio 0.5
   :boost-active-every 5
   :max-boost 1.5
   :adjust-overlap-duty-ratio 0.5
   :adjust-overlap-every 7
   :float-overlap-duty-ratio 0.5
   :float-overlap-every 9
   :float-overlap-duty-ratio-hi 20.0
   :inh-radius-every 11
   :proximal {:max-segments 1
              :max-synapse-count 24
              :new-synapse-count 8
              :stimulus-threshold 2
              :perm-inc 0.04
              :perm-dec 0.01
              :perm-connected 0.2
              :perm-init 0.25
              :learn? true
              :punish? false
              :grow? true}
   :distal {:max-segments 1}})

(defn- sp-inputs [n]
  (let [r (rng/make-rng 424)]
    (vec (for [_ (range n)]
           (vec (sort (rng/sample-indices r 128 16)))))))

(defn- run-sp [spv inputs]
  (reduce (fn [[spv infos] bits]
            (let [[sp' info] (sp/step! spv bits true)]
              [sp' (conj infos {:active (vec (:active-columns info))
                                :overlaps (vec (:overlaps info))
                                :boosts (vec (:boosts info))})]))
          [spv []] inputs))

(deftest spatial-pooler-split-run-bit-exact
  (let [inputs (sp-inputs 24)
        first-half (take 12 inputs)
        second-half (drop 12 inputs)
        [mid mid-infos] (run-sp (sp/make-sp sp-test-params) first-half)
        {:keys [meta data]} (sp/encode-sp mid)
        restored (sp/decode-sp meta data)
        store-obj (store/memory-store)
        _ (sp/save-sp! store-obj "sp-mid" mid)
        loaded (sp/load-sp store-obj "sp-mid")
        mid-restores? (bit-exact? mid restored)
        mid-loads? (bit-exact? mid loaded)
        [live-final live-infos] (run-sp mid second-half)
        [restored-final restored-infos] (run-sp restored second-half)
        [loaded-final loaded-infos] (run-sp loaded second-half)
        [fresh-final fresh-infos] (run-sp (sp/make-sp sp-test-params) inputs)]
    (is mid-restores? "encoded pooler restores bit-exact")
    (is mid-loads? "stored pooler loads bit-exact")
    (is (bit-exact? live-infos restored-infos)
        "spatial pooler split-run per-step outputs are bit-exact")
    (is (bit-exact? live-infos loaded-infos)
        "spatial pooler store split-run per-step outputs are bit-exact")
    (is (bit-exact? live-final restored-final)
        "spatial pooler split-run final state is bit-exact")
    (is (bit-exact? live-final loaded-final)
        "spatial pooler store split-run final state is bit-exact")
    (is (bit-exact? (concat mid-infos live-infos) fresh-infos))
    (is (bit-exact? fresh-final live-final)
        "split-run matches uninterrupted run from initial state")))

;; --- 3. lattice model/store -------------------------------------------------

(defn- lattice-structure []
  {:nodes [{:id "p" :kind :country :level 1 :children ["c1" "c2"] :neighbors []}
           {:id "c1" :kind :dyad :level 0 :neighbors ["c2"]}
           {:id "c2" :kind :dyad :level 0 :neighbors ["c1"]}]})

(defn- lattice-obs [t]
  {"p" (double-array [(+ 0.5 (double (mod t 3)))
                      (+ 1.0 (double (mod t 4)))
                      (if (zero? (mod t 5)) 2.0 0.5)
                      0.0 1.0 2.0])
   "c1" (double-array [(double (inc (mod t 2))) 0.0 0.0 0.0 0.0 0.5])
   "c2" (double-array [(double (mod t 3)) (double (inc (mod t 3)))
                       0.0 0.0 0.0 1.0])})

(defn- run-lattice [m bins]
  (reduce (fn [mm t] (lat/observe! mm t (lattice-obs t))) m bins))

(defn- model-state [m]
  (select-keys m [:config :bin :stats :unit :pool :nodes :order :index :rank]))

(defn- models-bit-exact? [a b]
  (bit-exact? (model-state a) (model-state b)))

(defn- rates-bit-exact? [a b]
  (bit-exact? a b))

(def ^:private lattice-cfg
  {:channels 6 :cusum-enabled true :cusum-h 2.0 :cusum-disp-power 0.0})

(deftest lattice-model-store-split-run-bit-exact
  (let [m0 (lat/create (lattice-structure) lattice-cfg)
        mid (run-lattice m0 (range 21))
        store-obj (store/memory-store)
        _ (lst/save-model! store-obj mid)
        loaded (lst/load-model store-obj)
        fc-opts {:sims 16 :seed 7 :horizon 3 :samples? true :paths? true}
        rates-mid (lat/predict-rates mid)
        rates-loaded (lat/predict-rates loaded)
        fc-mid (lat/forecast mid fc-opts)
        fc-loaded (lat/forecast loaded fc-opts)
        mid-loads? (models-bit-exact? mid loaded)
        rates-match? (rates-bit-exact? rates-mid rates-loaded)
        forecasts-match? (bit-exact? fc-mid fc-loaded)
        live-final (run-lattice mid (range 21 42))
        loaded-final (run-lattice loaded (range 21 42))
        fresh-final (run-lattice (lat/create (lattice-structure) lattice-cfg)
                                 (range 42))
        fc-live (lat/forecast live-final fc-opts)
        fc-loaded-final (lat/forecast loaded-final fc-opts)
        fc-fresh (lat/forecast fresh-final fc-opts)]
    (is mid-loads?
        "lattice model saved/loaded state is bit-exact")
    (is rates-match?
        "predict-rates is bit-exact after load")
    (is forecasts-match?
        "forecast from loaded model is bit-exact")
    (is (models-bit-exact? live-final loaded-final)
        "lattice split-run continuation is bit-exact")
    (is (rates-bit-exact? (lat/predict-rates live-final)
                          (lat/predict-rates loaded-final)))
    (is (bit-exact? fc-live fc-loaded-final)
        "post-continuation forecast is bit-exact")
    (is (models-bit-exact? fresh-final loaded-final)
        "split-run matches uninterrupted run from initial model")
    (is (bit-exact? fc-fresh fc-loaded-final))))

(deftest lattice-model-store-per-channel-split-run-bit-exact
  (let [cfg (assoc lattice-cfg :forecast-mode :per-channel)
        m0 (lat/create (lattice-structure) cfg)
        mid (run-lattice m0 (range 14))
        store-obj (store/memory-store)
        _ (lst/save-model! store-obj mid)
        loaded (lst/load-model store-obj)
        fc-opts {:sims 16 :seed 5 :horizon 2 :samples? true :paths? true}
        fc-mid (lat/forecast mid fc-opts)
        fc-loaded (lat/forecast loaded fc-opts)
        mid-loads? (models-bit-exact? mid loaded)
        forecasts-match? (bit-exact? fc-mid fc-loaded)
        live-final (run-lattice mid (range 14 28))
        loaded-final (run-lattice loaded (range 14 28))]
    (is mid-loads?)
    (is forecasts-match?
        "per-channel forecast calibration state restores bit-exact")
    (is (models-bit-exact? live-final loaded-final)
        "per-channel continuation is bit-exact")
    (is (bit-exact? (lat/forecast live-final fc-opts)
                    (lat/forecast loaded-final fc-opts)))))

;; --- 4. scope/runtime -------------------------------------------------------

(defn- runtime-cfg []
  {:channels 2 :decays [0.5 0.93] :forget 0.995 :level-discount 0.95
   :prior-weight 6.0
   :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
           :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.08 :neighbor-cross 0.001}
   :scale-split [0.6 0.4] :max-branching 0.95})

(defn- rt-variant [r base noise]
  (let [keep (mapv base (rng/sample-indices r (count base) 12))
        filler (rng/sample-indices r (count noise) 8)
        bits (into (set keep) (map #(nth noise (long %)) filler))]
    (vec (sort bits))))

(defn- runtime-steps []
  (let [r (rng/make-rng 96)
        fam-a (vec (range 0 20))
        fam-b (vec (range 40 60))
        noise (vec (range 80 120))]
    (vec
     (for [i (range 24)]
       (let [fam (if (< i 12)
                   (if (< i 7) :a :b)
                   (if (< (mod i 5) 3) :a :b))
             sdr (rt-variant r (if (= fam :a) fam-a fam-b) noise)
             obs (double-array [(if (= fam :a) 2.0 0.3)
                                (+ 0.5 (double (mod i 4)))])
             opts (when (= i 16) {:force-new? true})]
         [sdr obs opts])))))

(defn- run-runtime [runtime steps]
  (reduce (fn [{:keys [rt infos]} [sdr obs opts]]
            (let [[rt' info] (rt/observe! rt sdr obs opts)]
              {:rt rt' :infos (conj infos info)}))
          {:rt runtime :infos []} steps))

(defn- runtime-state [runtime]
  {:scope (:scope runtime)
   :model (model-state (:model runtime))})

(deftest scope-runtime-split-run-bit-exact
  (let [steps (runtime-steps)
        first-half (take 12 steps)
        second-half (drop 12 steps)
        {:keys [rt infos]} (run-runtime
                            (rt/make-runtime {:n 128 :fine-threshold 0.7
                                              :coarse-threshold 0.25 :alpha 0.1}
                                             (runtime-cfg))
                            first-half)
        infos-mid infos
        snap (rt/snapshot-runtime rt)
        restored (rt/restore-runtime snap)
        snapshot-scope (scope/snapshot-scope (:scope rt))
        restored-scope (scope/restore-scope snapshot-scope)
        rt-mid-state (runtime-state rt)
        restored-mid-state (runtime-state restored)
        restored-mid-snap (rt/snapshot-runtime restored)
        scope-restores? (bit-exact? (:scope rt) restored-scope)
        runtime-restores? (bit-exact? rt-mid-state restored-mid-state)
        observations-match? (= (:observations (:scope rt))
                               (:observations (:scope restored)))
        live (run-runtime rt second-half)
        fresh (run-runtime restored second-half)
        scope-only-restored (assoc (rt/restore-runtime snap)
                                   :scope (scope/restore-scope snapshot-scope))
        fresh-scope-only (run-runtime scope-only-restored second-half)
        restored-again (rt/restore-runtime snap)
        again (run-runtime restored-again second-half)]
    (is scope-restores?
        "scope snapshot/restore preserves primitive arrays bit-exact")
    (is runtime-restores?
        "runtime snapshot/restore is bit-exact")
    (is observations-match?)
    (testing "restored runtime continues bit-exact including force-new growth"
      (is (bit-exact? (:infos live) (:infos fresh))
          "per-step scope paths/created flags are bit-exact")
      (is (bit-exact? (runtime-state (:rt live)) (runtime-state (:rt fresh)))
          "final scope + lattice model state is bit-exact")
      (is (bit-exact? (lat/predict-rates (:model (:rt live)))
                      (lat/predict-rates (:model (:rt fresh)))))
      (is (= 12 (count infos-mid)))
      (is (some true? (mapcat :created (:infos live)))
          "second half still allocates new scopes"))
    (testing "restoring snapshot after the live runtime ran yields a fresh copy"
      (is (bit-exact? (:infos live) (:infos again)))
      (is (bit-exact? (runtime-state (:rt live)) (runtime-state (:rt again))))
      (is (bit-exact? restored-mid-snap
                      (rt/snapshot-runtime (rt/restore-runtime snap)))
          "snapshot is not mutated by live continuation"))
    (testing "scope-only snapshot restore also continues bit-exact"
      (is (bit-exact? (:infos live) (:infos fresh-scope-only)))
      (is (bit-exact? (runtime-state (:rt live)) (runtime-state (:rt fresh-scope-only)))))))

;; --- 5. memory/gla stream state --------------------------------------------

(defn- gla-run [m state tokens]
  (reduce (fn [[state probs] tok]
            (let [st' (gla/stream-advance m state tok)]
              [st' (conj probs (:probs st'))]))
          [state []] tokens))

(deftest gla-stream-state-split-run-bit-exact
  (doseq [[label spec]
          [[:with-swa {:vocab 7 :d-in 3 :d-k 2 :d-v 2 :d-ff 4
                       :swa-window 4 :d-swa 2 :seed 5 :conv-kernel 3}]
           [:without-swa {:vocab 7 :d-in 3 :d-k 2 :d-v 2
                          :seed 7 :conv-kernel 2}]]]
    (testing (name label)
      (let [m (gla/init-model spec)
            tokens [0 1 2 3 4 1 0 2 5 3 4 2 1 0 6 2]
            first-half (take 8 tokens)
            second-half (drop 8 tokens)
            st0 (gla/init-stream-state m)
            [st-mid probs-first] (gla-run m st0 first-half)
            snap (gla/snapshot-stream-state st-mid)
            restored (gla/restore-stream-state snap)
            [st-live probs-live] (gla-run m st-mid second-half)
            [st-restored probs-restored] (gla-run m restored second-half)
            [st-full probs-full] (gla-run m st0 tokens)
            restored-again (gla/restore-stream-state snap)]
        (is (bit-exact? st-mid restored)
            "stream state snapshot/restore is bit-exact")
        (is (= (vec (:recent st-mid)) (vec (:recent restored))))
        (when (= :with-swa label)
          (is (contains? restored :swa-k))
          (is (contains? restored :swa-v))
          (is (= (:swa-n st-mid) (:swa-n restored))))
        (is (bit-exact? (concat probs-first probs-live) probs-full)
            "split-run stream outputs are bit-exact with uninterrupted sequence")
        (is (bit-exact? probs-live probs-restored)
            "restored stream outputs are bit-exact")
        (is (bit-exact? st-live st-restored)
            "final stream state is bit-exact")
        (is (bit-exact? st-full st-restored))
        (testing "snapshot is independent of restored state arrays"
          (aset ^doubles (:S restored) 0 12345.0)
          (aset ^doubles (:probs restored) 0 0.25)
          (is (bit-exact? st-mid restored-again)))
        (testing "stream-advance does not mutate the input state arrays"
          (is (bit-exact? st-mid (gla/restore-stream-state snap))))))))

;; --- 6. spatial/online map ------------------------------------------------

(deftest spatial-online-split-run-bit-exact
  (let [hints {:relations [{:a :a :b :b :weight 1.0 :kind :x}
                           {:a :b :b :c :weight 0.5 :kind :x}]
               :coordinates {:d [1.0 0.0 0.0]}}
        tokens [[:a] [:b] [:c] [:a :b] [:c] [:b] [:a :c] [:d]
                [:b] [:a] [:c :b] [:e] [:e] [:a :e] [:d] [:c]]
        first-half (take 8 tokens)
        second-half (drop 8 tokens)
        m0 (online/make-map {:n-max 16 :hints hints})
        mid (reduce online/step m0 first-half)
        snap (online/snapshot mid)
        restored (online/restore (edn/read-string (pr-str snap)))
        live (reduce online/step mid second-half)
        rest (reduce online/step restored second-half)
        live-sleep (online/consolidate live)
        rest-sleep (online/consolidate rest)]
    (is (contains? snap :occ-version))
    (is (every? #(contains? (get-in snap [:features %]) :raw-valid)
                (keys (:features snap))))
    (is (bit-exact? snap (online/snapshot restored))
        "online snapshot/restore round trips bit-exact")
    (is (bit-exact? (online/snapshot live) (online/snapshot rest))
        "spatial/online split-run stream continuation is bit-exact")
    (is (bit-exact? (online/snapshot live-sleep) (online/snapshot rest-sleep))
        "post-sleep continuation is bit-exact")
    (is (bit-exact? (online/snapshot (online/consolidate live-sleep))
                    (online/snapshot (online/consolidate rest-sleep)))
        "sleep repeat is deterministic")))
