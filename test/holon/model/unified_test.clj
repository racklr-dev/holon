(ns holon.model.unified-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.metrics :as metrics]
            [holon.controller :as ctl]
            [holon.lattice.model :as lat]
            [holon.memory.gla :as gla]
            [holon.model.hybrid :as hybrid]
            [holon.model.unified :as unified]
            [holon.scope.discover :as scope]))

(defn- lattice-cfg []
  {:channels 1 :decays [0.5 0.93] :forget 0.995 :level-discount 0.95 :prior-weight 6.0
   :share {:mu 0.8 :self-same 0.6 :self-cross 0.01 :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.08 :neighbor-cross 0.001}
   :scale-split [0.6 0.4] :max-branching 0.95})

(deftest unified-stream-wires-prediction-scopes-and-routing
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        gla-model (reduce (fn [m _]
                            (reduce (fn [m s]
                                      (:model (gla/train-step! m s {:lr 0.05})))
                                    m seqs))
                          (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
                          (range 300))
        u0 (unified/make-unified
            {:hybrid-opts {:vocab 6 :seed 61 :gla gla-model
                           :controller (ctl/make-controller
                                        {:max-experts 1 :uncertainty-weight 0.0 :cost-weight 0.0})}
             :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
             :lattice-cfg (lattice-cfg)})
        {:keys [unified stats]} (unified/run u0 seqs 12)
        model (get-in unified [:runtime :model])
        sc (get-in unified [:runtime :scope])
        rates (lat/predict-rates model)]
    (testing "token prediction learns while the controller runs one expert per token"
      (is (= 1.0 (:mean-active stats)) (str "mean active " (:mean-active stats)))
      (is (> (:accuracy stats) 0.85) (str "accuracy " (:accuracy stats))))
    (testing "scopes are discovered and lattice nodes created for them at runtime"
      (is (>= (:fine-scopes stats) 6) "six symbols plus any surprise-growth scope")
      (is (<= (:fine-scopes stats) 7))
      (is (>= (:coarse-scopes stats) 1))
      (is (= (+ (:coarse-scopes stats) (:fine-scopes stats)) (:nodes stats)))
      (is (= (set (map :id (:nodes model))) (set (keys rates)))))
    (testing "surprise observations reach the fine scope nodes and feed parents"
      (let [fine (filter #(= 0 (:level %)) (:nodes model))
            coarse (filter #(= 1 (:level %)) (:nodes model))]
        (is (every? #(pos? (aget ^doubles (:ybar % 0) 0)) fine))
        (is (every? #(pos? (aget ^doubles (:ybar % 0) 0)) coarse))
        (is (every? #(seq (:children %)) coarse)))
      (is (seq (lat/emergent-features model))))))

(deftest unified-wires-routing-forecasts-emergent-features-calibration-and-growth
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]]
        controller (ctl/make-controller {:max-experts 4 :uncertainty-weight 0.0 :cost-weight 0.0
                                         :max-sweeps 3 :sweep-threshold 0.1
                                         :surprise-threshold 0.0 :growth-streak 1 :growth-budget 1})
        u0 (unified/make-unified
            {:hybrid-opts {:vocab 6 :seed 61 :controller controller}
             :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
             :lattice-cfg {:channels 2 :decays [0.5 0.93] :forget 0.98 :level-discount 0.95
                           :prior-weight 0.02
                           :share {:mu 0.5 :self-same 0.1 :self-cross 0.01
                                   :parent-same 0.2 :parent-cross 0.002
                                   :neighbor-same 0.4 :neighbor-cross 0.001}
                           :scale-split [0.85 0.15] :max-branching 0.95}})
        {:keys [unified stats]} (unified/run u0 seqs 6)
        u (unified/reset-sequence unified)
        [u1 info] (unified/step! u 0 true)
        [u2 _] (unified/step! u1 1 true)
        model (get-in u2 [:runtime :model])]
    (testing "controller growth policy allocates fresh scopes on persistent surprise"
      (is (= 1 (:growths stats)))
      (is (= 1 (:controller-growths stats)))
      (is (= (:nodes stats) (+ (:coarse-scopes stats) (:fine-scopes stats))))
      (is (every? #(seq (:children %)) (filter #(= 1 (:level %)) (:nodes model)))))
    (testing "routing, forecasts, emergent features and sweeps run in the loop"
      (is (= 1 (count (:lattice-active info)))
          "lattice routing budget defaults to top-1 even when the expert budget is 4")
      (is (<= 1 (:lattice-sweeps info) 3))
      (is (> (:next-mix-temperature info) 1.0)
          "emergent disagreement and outcome surprise feed back into the next token temperature")
      (is (> (:mean-sweeps stats) 1.0))
      (is (map? (:forecast info)))
      (is (contains? (:forecast info) (first (:lattice-active info))))
      (is (map? (:emergent info)))
      (is (pos? (long (:forecast-n stats))))
      (is (number? (:forecast-coverage stats)))
      (is (<= 0.0 (:forecast-coverage stats) 1.0)))
    (testing "calibration, ledger and burst metrics are wired into observations"
      (is (= (* 6 2 12) (:ledger-n stats)))
      (is (number? (:ledger-brier stats)))
      (is (pos? (:calibrator-a stats)))
      (is (<= 1 (:mean-lattice-active stats) 2))
      (is (some #(pos? (aget ^doubles (:ybar %) 1)) (:nodes model))
          "channel 1 receives TM burst-rate observations when channels >= 2")
      (is (number? (:burst-rate (second (unified/step! u2 2 true))))))))


(deftest lattice-temperature-state-changes-token-prediction
  (let [make (fn []
               (let [u0 (unified/make-unified
                         {:hybrid-opts {:vocab 6 :seed 61}
                          :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
                          :lattice-cfg {:channels 1}})
                     trained (hybrid/train (:hybrid u0)
                                           [[0 1 2 3 4 5 0 1 2 3 4 5]
                                            [0 1 2 4 5 3 0 1 2 4 5 3]]
                                           20)
                     advanced (first (hybrid/run-sequence trained [0 1 2 3 4] false))]
                 (assoc u0 :hybrid advanced :prev 4 :ctx [0 1 2 3 4])))
        u1 (make)
        u2 (assoc (make) :mix-temperature 1.9)
        [_ i1] (unified/step! u1 5 false)
        [_ i2] (unified/step! u2 5 false)]
    (is (> (apply max (vec ^doubles (:mix i1))) 0.2)
        "the trained context gives a non-uniform prediction to temper")
    (is (= 1.0 (:input-mix-temperature i1)))
    (is (= 1.9 (:input-mix-temperature i2)))
    (is (not= (vec (:mix i1)) (vec (:mix i2)))
        "the lattice-derived temperature state changes the issued token distribution")
    (is (< (apply max (vec ^doubles (:mix i2)))
           (apply max (vec ^doubles (:mix i1))))
        "higher lattice uncertainty flattens the token prediction")))

(deftest forecast-miss-checks-only-the-current-scope-nodes
  (let [make (fn [] (unified/make-unified
                     {:hybrid-opts {:vocab 6 :seed 61 :controller
                                    (ctl/make-controller {:max-experts 1})}
                      :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
                      :lattice-cfg {:channels 1}}))
        fake {:lo (double-array [-1.0]) :hi (double-array [-1.0]) :mean (double-array [0.0])}
        prep (fn []
               (let [[u0 i0] (unified/step! (make) 0 true)
                     node-id (first (:lattice-active i0))]
                 [u0 node-id]))
        ;; seed the pending forecast on the active node of the first scope
        [u-a node-a] (prep)
        u-a (assoc-in u-a [:pending-forecasts node-a] fake)
        [_ ia] (unified/step! u-a 0 true)
        [u-b _] (prep)
        u-b (assoc-in u-b [:pending-forecasts node-a] fake)
        [_ ib] (unified/step! u-b 1 true)]
    (is (true? (:forecast-miss? ia))
        "revisiting the same scope resolves its pending forecast and detects the miss")
    (is (false? (:forecast-miss? ib))
        "a token in a different scope does not compare against another scope's forecast")
    (is (zero? (long (get-in ib [:forecast-check :total]))))))


(deftest unified-multi-child-coarse-forecast-stays-stable
  (let [tokens [0 1 2 3 4 5 0 1 2 3 4 5 0 1 2 3 4 5 0 1 2 3 4 5]
        u0 (unified/make-unified
            {:hybrid-opts {:vocab 6 :seed 61
                           :controller (ctl/make-controller
                                        {:growth-streak 3 :growth-budget 10
                                         :surprise-threshold 0.99})}
             :scope-opts {:n 128 :fine-threshold 0.7
                          :coarse-threshold 0.0 :alpha 0.1}
             :lattice-cfg {:channels 1 :forget 0.995 :prior-weight 6.0
                           :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                                   :parent-same 0.05 :parent-cross 0.002
                                   :neighbor-same 0.08 :neighbor-cross 0.001}}})
        {:keys [unified]} (unified/run u0 [tokens] 2)
        model (get-in unified [:runtime :model])
        multi (filterv #(and (= 1 (:level %))
                             (> (count (:children %)) 1))
                       (:nodes model))
        growths (long (:growths (:controller unified)))
        nodes0 (count (:nodes model))
        run-pass (fn [u]
                   (loop [i 0 u u infos []]
                     (if (< i (count tokens))
                       (let [[u' info] (unified/step! u (nth tokens i) true)]
                         (recur (inc i) u' (conj infos info)))
                       [u infos])))
        [u1 infos1] (run-pass (unified/reset-sequence unified))
        [u2 infos2] (run-pass (unified/reset-sequence u1))]
    (is (seq multi)
        "coarse-threshold 0.0 groups multiple fine scopes under one parent")
    (is (every? #(seq (:child-coobs %)) multi))
    (is (not-any? :growth? infos1)
        "repeated sequence after warmup does not force-grow on valid forecasts")
    (is (not-any? :growth? infos2))
    (is (= growths (long (:growths (:controller u2))))
        "no new controller growth budget is spent after warmup")
    (is (= nodes0 (count (:nodes (get-in u1 [:runtime :model])))
            (count (:nodes (get-in u2 [:runtime :model]))))
        "stable multi-child coarse forecasts keep node count fixed")
    (is (<= (count (filter :forecast-miss? (concat infos1 infos2))) 4)
        "multi-child coarse parents do not cause systematic false misses")))

(deftest unified-apical-sdr-resets-and-uses-previous-state
  (let [spec {:hybrid-opts {:vocab 6 :seed 61} :apical-input-size 16
              :scope-opts {:n 32 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}}
        mk #(holon.model.unified/make-unified spec)
        advance (fn [u toks]
                  (reduce (fn [u t] (first (holon.model.unified/step! u t true))) u toks))
        ua (advance (mk) [0 1])
        ub (advance (mk) [0 1])
        [ua2 ia] (holon.model.unified/step! ua 2 true)
        [ub2 ib] (holon.model.unified/step! ub 3 true)]
    (is (= [] (vec (:apical-sdr (mk)))) "fresh state starts with empty apical SDR")
    (is (seq (:apical-input ia)) "apical context is active after the prefix")
    (is (= (:apical-input ia) (:apical-input ib))
        "changing the current token does not change the apical cue used at this step")
    (let [ur (holon.model.unified/reset-sequence ua2)
          [_ ir] (holon.model.unified/step! ur 0 true)]
      (is (= [] (vec (:apical-sdr ur))))
      (is (= [] (:apical-input ir)) "reset clears the apical context"))
    (is (seq (vec (:apical-sdr ua2))))))


(defn- max-em-disagreement [info]
  (if-let [d (:disagreement (:emergent info))]
    (let [^doubles d d]
      (loop [c 0 m 0.0]
        (if (< c (alength d)) (recur (inc c) (max m (aget d c))) m)))
    0.0))

(defn- forecast-width [info]
  (if-let [f (and (:forecast info) (get (:forecast info) (first (:lattice-active info))))]
    (let [^doubles lo (:lo f)
          ^doubles hi (:hi f)
          ^doubles mean (:mean f)
          m (Math/max 0.05 (aget mean 0))]
      (/ (Math/abs (- (aget hi 0) (aget lo 0))) (* 2.0 m)))
    0.0))

(deftest temperature-feedback-uses-outcomes-not-forecast-width
  (let [seq [0 1 2 3 4 5 0 1 2 3 4 5 0 1 2 3 4 5 0 1 2 3 4 5]
        u0 (unified/make-unified
            {:hybrid-opts {:vocab 6 :seed 61}
             :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
             :lattice-cfg {:channels 1 :forget 0.995 :prior-weight 6.0
                           :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                                   :parent-same 0.05 :parent-cross 0.002
                                   :neighbor-same 0.08 :neighbor-cross 0.001}}})
        infos (loop [i 0 u (unified/reset-sequence u0) acc []]
                (if (< i (count seq))
                  (let [[u' info] (unified/step! u (nth seq i) true)]
                    (recur (inc i) u' (conj acc info)))
                  acc))
        checked
        (mapv (fn [info]
                (let [em (max-em-disagreement info)
                      ns (double (:normalized-surprise info))
                      grow (if (:growth? info) 0.2 0.0)
                      expected (max 0.75 (min 2.0 (+ 1.0
                                                     (* 0.25 (Math/min 1.0 (Math/max 0.0 em)))
                                                     (* 0.25 (Math/min 1.0 (Math/max 0.0 ns)))
                                                     grow)))
                      width (forecast-width info)
                      with-width (max 0.75 (min 2.0 (+ expected
                                                       (* 0.25 (Math/min 1.0 (Math/max 0.0 width))))))]
                  {:actual (double (:next-mix-temperature info))
                   :expected expected
                   :width width
                   :with-width with-width}))
              infos)
        visible (filterv #(> (double (:width %)) 0.05) checked)]
    (is (pos? (count visible)) "some steps issue a forecast with positive interval width")
    (is (every? true?
                (mapv #(< (Math/abs (- (double (:actual %)) (double (:expected %)))) 1e-12)
                      checked))
        "next temperature follows emergent disagreement, outcome surprise and growth")
    (is (some true? (mapv #(> (- (double (:with-width %)) (double (:actual %))) 0.005)
                          visible))
        "forecast interval width does not enter the next temperature")))


(deftest unified-accepts-optional-spatial-pooler
  (let [u0 (unified/make-unified
            {:hybrid-opts {:vocab 6 :seed 61 :column-count 32 :sym-width 6}
             :spatial-pooler {:ff-potential-radius 1.0 :ff-init-frac 0.5
                              :activation-level 0.15
                              :proximal {:stimulus-threshold 1 :learn-threshold 1}}
             :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
             :lattice-cfg {:channels 1}})
        [u1 info] (unified/step! u0 0 true)]
    (is (seq (:spatial-columns info)))
    (is (every? #(<= 0 (long %) 31) (:spatial-columns info)))
    (is (= 1 (long (:timestep (:spatial-pooler-state (get-in u1 [:hybrid]))))))
    (is (number? (:loss info)))))

(deftest reset-sequence-clears-pending-forecasts
  (let [u0 (unified/make-unified
            {:hybrid-opts {:vocab 6 :seed 61}
             :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
             :lattice-cfg {:channels 1}})
        [u1 i1] (unified/step! u0 0 true)
        _ (is (seq (:pending-forecasts u1)) "learning step issues a pending forecast")
        ur (unified/reset-sequence u1)
        [u2 i2] (unified/step! ur 0 true)]
    (is (empty? (:pending-forecasts ur)) "reset clears pending forecasts")
    (is (zero? (long (get-in i2 [:forecast-check :total])))
        "the next sequence's first token does not resolve a previous forecast")
    (is (map? (:forecast i2)))))

(defn- grow-test-unified [controller]
  (unified/make-unified
   {:hybrid-opts {:vocab 6 :seed 61 :controller controller}
    :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
    :lattice-cfg {:channels 1}}))

(deftest grow-step-observes-scope-once-and-creates-exactly-one-node-pair
  (testing "growing on the first token creates one scope pair and one observation"
    (let [ctrl (ctl/make-controller {:surprise-threshold 0.0 :growth-streak 1
                                     :growth-budget 1})
          [u1 info] (unified/step! (grow-test-unified ctrl) 0 true)
          sc (get-in u1 [:runtime :scope])
          model (get-in u1 [:runtime :model])
          coarse (filter #(= 1 (:level %)) (:nodes model))
          fine (filter #(= 0 (:level %)) (:nodes model))]
      (is (true? (:growth? info)))
      (is (= 1 (long (:observations sc))))
      (is (= 1 (scope/fine-count sc)))
      (is (= 1 (scope/coarse-count sc)))
      (is (= 2 (count (:nodes model))))
      (is (= 1 (count coarse)))
      (is (= 1 (count fine)))
      (is (seq (:children (first coarse))))
      (is (seq (:parents (first fine))))
      (testing "a following non-growing repeat observes once more without extra nodes"
        (let [[u2 info2] (unified/step! u1 0 true)
              sc2 (get-in u2 [:runtime :scope])
              model2 (get-in u2 [:runtime :model])]
          (is (false? (:growth? info2)))
          (is (= 2 (long (:observations sc2))))
          (is (= 1 (scope/fine-count sc2)))
          (is (= 1 (scope/coarse-count sc2)))
          (is (= 2 (count (:nodes model2))))))))
  (testing "growing on a later token does not double-observe the prepared scope"
    (let [ctrl (ctl/make-controller {:surprise-threshold 0.0 :growth-streak 2
                                     :growth-budget 1})
          [u1 i1] (unified/step! (grow-test-unified ctrl) 0 true)
          sc1 (get-in u1 [:runtime :scope])
          [u2 i2] (unified/step! u1 1 true)
          sc2 (get-in u2 [:runtime :scope])
          model2 (get-in u2 [:runtime :model])]
      (is (false? (:growth? i1)))
      (is (= 1 (long (:observations sc1))))
      (is (true? (:growth? i2)))
      (is (= 2 (long (:observations sc2))))
      (is (= 2 (scope/fine-count sc2)))
      (is (= 2 (scope/coarse-count sc2)))
      (is (= 4 (count (:nodes model2))))
      (is (every? #(seq (:children %)) (filter #(= 1 (:level %)) (:nodes model2)))))))

(deftest unified-burst-rate-aligns-with-post-step-tm-state
  (let [mk (fn [] (unified/make-unified
                   {:hybrid-opts {:vocab 6 :seed 61}
                    :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
                    :lattice-cfg {:channels 2}}))
        u0 (mk)
        [u1 i1] (unified/step! u0 0 true)
        post1 (metrics/burst-rate (get-in u1 [:hybrid :tm]))
        [u2 i2] (unified/step! u1 1 true)
        post2 (metrics/burst-rate (get-in u2 [:hybrid :tm]))]
    (is (= 1.0 (:burst-rate i1))
        "first token bursts fully instead of reporting the previous 0.0")
    (is (= post1 (:burst-rate i1)))
    (is (= post2 (:burst-rate i2)))
    (is (number? (:burst-rate i2)))
    (testing "replaying the same tokens yields the same burst alignment"
      (let [v0 (mk)
            [v1 j1] (unified/step! v0 0 true)
            [v2 j2] (unified/step! v1 1 true)]
        (is (= [(:burst-rate i1) (:burst-rate i2)]
               [(:burst-rate j1) (:burst-rate j2)]))
        (is (= (:burst-rate j2) (metrics/burst-rate (get-in v2 [:hybrid :tm]))))))))

(defn- scope-sig [s]
  {:fine (vec (:flat (:fine s)))
   :coarse (vec (:flat (:coarse s)))
   :f (scope/fine-count s)
   :c (scope/coarse-count s)})

(deftest unified-scope-discovery-uses-spatial-columns-when-pooler-enabled
  (let [scope-opts {:n 32 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
        u0 (unified/make-unified
            {:hybrid-opts {:vocab 6 :seed 61 :column-count 32 :sym-width 6}
             :spatial-pooler {:ff-potential-radius 1.0 :ff-init-frac 0.5
                              :activation-level 0.15
                              :proximal {:stimulus-threshold 1 :learn-threshold 1}}
             :scope-opts scope-opts
             :lattice-cfg {:channels 1}})
        [u1 info] (unified/step! u0 0 true)
        cols (:spatial-columns info)
        sym (nth (get-in u1 [:hybrid :symbols]) 0)
        sc (get-in u1 [:runtime :scope])
        expected (first (scope/observe! (scope/make-scope scope-opts) cols))
        wrong (first (scope/observe! (scope/make-scope scope-opts) sym))]
    (is (seq cols))
    (is (= (scope-sig expected) (scope-sig sc))
        "scope discovery observes the spatial-pooler active columns")
    (is (not= (scope-sig wrong) (scope-sig sc))
        "raw symbol SDRs are not used when the spatial pooler is enabled")))

(deftest unified-forecast-default-draws-and-configuration
  (let [mk (fn [overrides]
             (unified/make-unified
              (merge {:hybrid-opts {:vocab 6 :seed 61}
                      :scope-opts {:n 128 :fine-threshold 0.7
                                   :coarse-threshold 0.25 :alpha 0.1}
                      :lattice-cfg {:channels 1}}
                     overrides)))]
    (let [[_ info] (unified/step! (mk {}) 0 true)]
      (is (= (* 64 (long (:lattice-sweeps info)))
             (long (:forecast-sims info)))
          "default forecast uses 64 draws per sweep instead of 8")
      (is (> (long (:forecast-sims info)) 10)))
    (let [[_ info] (unified/step! (mk {:forecast-sims-per-sweep 128}) 0 true)]
      (is (>= (long (:forecast-sims info)) 128)))
    (is (thrown? Exception (mk {:forecast-sims-per-sweep 0})))
    (is (thrown? Exception (mk {:forecast-sims-per-sweep 1.5})))))
