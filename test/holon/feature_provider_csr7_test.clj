(ns holon.feature-provider-csr7-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.features.providers :as providers]
            [holon.lattice.model :as lat]
            [holon.memory.gla :as gla]
            [holon.model.hybrid :as hybrid]
            [holon.model.unified :as unified]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- synthetic-opts []
  (let [f (var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))]
    (f)))

(defn- tiny-gla []
  (gla/init-model {:vocab 6 :d-in 8 :d-k 4 :d-v 4 :seed 5
                   :conv-kernel 2 :swa-window 2 :d-swa 3}))

(deftest feature-provider-unit-validation-and-determinism
  (let [p (providers/make-adaptive-provider
           {:width 64 :k 3.0
            :vector-fn (fn [_] [0.0 0.0 0.0 40.0 0.0 0.0 0.0 0.0])})
        r1 ((:provide p) {})
        r2 ((:provide p) {})]
    (is (= :adaptive (:source p)))
    (is (= 64 (:width p)))
    (is (= :adaptive (:source r1)))
    (is (= 64 (:width r1)))
    (is (= (vec (:bits r1)) (vec (:bits r2))))
    (is (seq (vec (:bits r1))))
    (is (every? #(and (<= 0 (long %)) (< (long %) 64)) (vec (:bits r1))))
    (is (every? #(= % (double %)) (vals (select-keys (:diagnostics r1)
                                                     [:vth :sparsity :bit-sparsity]))))
    (is (true? (:burst? (:diagnostics r1)))))
  (let [p (providers/make-adaptive-provider {:width 16 :k 2.0})
        r ((:provide p) {:sensory-observation {:scalars {:a 0.1 :b 0.9 :c 0.2}}})]
    (is (= 16 (:width r)))
    (is (<= 0.0 (:sparsity (:diagnostics r)) 1.0)))
  (let [m (tiny-gla)
        p (providers/make-gla-hidden-provider {:model m :width 32 :k 3.0})
        r1 ((:provide p) {:tokens [0 1 2]})
        r2 ((:provide p) {:tokens [0 1 2]})
        r3 ((:provide p) {:tokens [0]})]
    (is (= :gla-hidden (:source p)))
    (is (= (vec (:bits r1)) (vec (:bits r2))))
    (is (= 32 (:width r1)))
    (is (every? #(and (<= 0 (long %)) (< (long %) 32)) (vec (:bits r1))))
    (is (some? (:vth (:diagnostics r1))))
    (is (= (edn/read-string (pr-str (:diagnostics r1)))
           (:diagnostics r1))
        "provider diagnostics are EDN-safe")
    (is (vector? (vec (:bits r3)))))
  (testing "provider validation"
    (is (thrown? Exception (providers/make-adaptive-provider {:width 0})))
    (is (thrown? Exception (providers/make-adaptive-provider {:width 8 :k 0})))
    (is (thrown? Exception (providers/make-gla-hidden-provider {:model {} :width 8})))
    (is (thrown? Exception (providers/make-gla-hidden-provider {:model (tiny-gla) :width 0})))
    (is (thrown? Exception (providers/validate-providers [{:source :x :width 8}])))
    (is (thrown? Exception (providers/validate-providers [{:provide (fn [_] {}) :width 8}])))
    (is (thrown? Exception (providers/validate-providers :nope)))
    (is (nil? (providers/validate-providers nil))))
  (testing "collect and merge project into target width deterministically"
    (let [p1 {:source :a :width 8 :provide (fn [_] {:source :a :width 8
                                                    :bits (long-array [1 3 7])
                                                    :diagnostics {:k 1}})}
          p2 {:source :b :width 8 :provide (fn [_] {:source :b :width 8
                                                    :bits (long-array [2 9])
                                                    :diagnostics {:k 2}})}
          res (providers/collect-features [p1 p2] {} 5)]
      (is (= [1 2 3 4] (vec (:bits res))))
      (is (= [:a :b] (:sources res)))
      (is (= 2 (count (:diagnostics res))))
      (is (= [0 1 4] (vec (providers/merge-bits [0 1] [4 1])))))))

(deftest hybrid-and-unified-opt-in-feature-providers
  (let [gla-model (tiny-gla)
        adaptive (providers/make-adaptive-provider
                  {:width 16 :k 3.0
                   :vector-fn (fn [_] (vec (repeat 16 1.0)))})
        gla-provider (providers/make-gla-hidden-provider
                      {:model gla-model :width 32 :k 3.0})]
    (testing "hybrid default is untouched and invalid providers are rejected"
      (let [h (hybrid/make-hybrid {:vocab 6 :seed 61})]
        (is (not (contains? h :feature-providers)))
        (is (thrown? Exception
                     (hybrid/make-hybrid {:vocab 6 :seed 61
                                          :feature-providers :bad})))))
    (testing "adaptive provider augments hybrid apical features deterministically"
      (let [base (hybrid/make-hybrid {:vocab 6 :seed 61 :apical-input-size 16})
            h (hybrid/make-hybrid {:vocab 6 :seed 61 :apical-input-size 16
                                   :feature-providers [adaptive]})
            [_ i0] (hybrid/step-token base 1 [0 1] 2 false)
            [h1 i1] (hybrid/step-token h 1 [0 1] 2 false)
            [h2 i2] (hybrid/step-token h 1 [0 1] 2 false)
            [h3 i3] (hybrid/step-token h1 1 [0 1] 2 false)]
        (is (= [:adaptive] (:feature-sources i1)))
        (is (seq (:feature-bits i1)))
        (is (= (vec (:apical-input i1)) (vec (:apical-input i2))))
        (is (not= (vec (:apical-input i0)) (vec (:apical-input i1))))
        (is (= (edn/read-string (pr-str (:feature-provider-diagnostics i1)))
               (:feature-provider-diagnostics i1)))
        (is (= (vec (:feature-bits i1)) (vec (:feature-bits i3))))
        (is (= (:loss i1) (:loss i3)))
        (is (some? h1))
        (is (some? h2))))
    (testing "GLA hidden provider works alongside TM/delta/GLA experts"
      (let [h (hybrid/make-hybrid {:vocab 6 :seed 61 :gla gla-model
                                   :apical-input-size 16
                                   :feature-providers [gla-provider]})
            [_ i1] (hybrid/step-token h 0 [0 1] 2 false)]
        (is (= 3 (:n-experts h)))
        (is (= [0 1 2] (:selected i1)))
        (is (= [:gla-hidden] (:feature-sources i1)))
        (is (some? (:gla-loss i1)))
        (is (seq (:feature-bits i1)))))
    (testing "unified accepts providers, preserves GLA/TM/hierarchy, deterministic"
      (let [prov (providers/make-adaptive-provider
                  {:width 64 :k 3.0
                   :vector-fn (fn [_] (vec (repeat 64 1.0)))})
            opts {:hybrid-opts {:vocab 6 :seed 61 :gla gla-model
                                :column-count 64 :sym-width 8
                                :apical-input-size 16}
                  :scope-opts {:n 64 :fine-threshold 0.7 :coarse-threshold 0.25
                               :alpha 0.1}
                  :lattice-cfg {:channels 1}
                  :feature-providers [prov]}
            u0 (unified/make-unified opts)
            u00 (unified/make-unified (dissoc opts :feature-providers))
            [u1 i1] (unified/step! u0 0 true)
            [u1b i1b] (unified/step! (unified/make-unified opts) 0 true)
            [_ i0] (unified/step! u00 0 true)
            model (get-in u1 [:runtime :model])]
        (is (= [:adaptive] (:feature-sources i1)))
        (is (seq (:feature-bits i1)))
        (is (= (vec (:feature-bits i1)) (vec (:feature-bits i1b))))
        (is (= (:loss i1) (:loss i1b)))
        (is (= (set (keys (lat/predict-rates model)))
               (set (map :id (:nodes model)))))
        (is (>= (count (:nodes model)) 2))
        (is (some? (:tm (get-in u1 [:hybrid]))))
        (is (= 3 (:n-experts (get-in u1 [:hybrid]))))
        (is (some? (:gla (get-in u1 [:hybrid]))))
        (is (= 2 (:swa-window (get-in u1 [:hybrid :gla]))))
        (is (not= (vec (:feature-bits i0)) (vec (:feature-bits i1))))
        (is (nil? (:feature-sources i0)))
        (is (contains? (:scope i1) :path))))))

(deftest runtime-feature-provider-telemetry-and-snapshot
  (let [base (synthetic-opts)
        space-n (long (get-in base [:feature-space :n]))
        provider (providers/make-adaptive-provider
                  {:width space-n :k 2.0
                   :vector-fn (fn [ctx] (mapv double (take 8 (:features ctx))))})
        opts (assoc base :feature-providers [provider])
        _ (is (thrown? Exception
                       (rt/make-runtime (assoc base :feature-providers :bad))))
        r0 (rt/make-runtime opts)
        r0-off (rt/make-runtime base)
        r1 (rt/step r0)
        r1b (rt/step (rt/make-runtime opts))
        r1-off (rt/step r0-off)]
    (testing "default-off runtime has no feature provider telemetry"
      (is (not (contains? (:telemetry r0-off) :feature-providers)))
      (is (nil? (get-in r0-off [:stage-info :feature-providers]))))
    (testing "opt-in provider diagnostics appear in state and telemetry"
      (let [tel (:telemetry r1)]
        (is (= [:adaptive] (:feature-sources tel)))
        (is (= 1 (count (:feature-providers tel))))
        (is (= (:feature-providers tel)
               (get-in r1 [:stage-info :feature-providers])))
        (is (seq (:feature-providers tel)))
        (is (= (:telemetry r1) (:telemetry r1b)))
        (is (= (get-in r1 [:stage-info :feature-providers])
               (get-in r1b [:stage-info :feature-providers])))
        (is (not= (get-in r1 [:telemetry :feature-sources])
                  (get-in r1-off [:telemetry :feature-sources])))
        (is (edn/read-string (pr-str (:feature-providers tel))))))
    (testing "snapshot/restore keeps deterministic feature-provider behaviour"
      (let [rr0 (rt/make-runtime opts)
            snap (rt/snapshot rr0)
            rr1 (rt/step rr0)
            r1r (rt/step (rt/restore snap))
            r2 (rt/step rr1)
            r2r (rt/step r1r)]
        (is (= (:telemetry r1) (:telemetry r1r)))
        (is (= (edn/read-string (pr-str (:telemetry r2)))
               (:telemetry r2)))
        (is (= (:telemetry r2) (:telemetry r2r)))
        (is (= (get-in r2 [:stage-info :feature-providers])
               (get-in r2r [:stage-info :feature-providers]))))
      (let [rr0 (rt/make-runtime opts)
            rr1 (rt/step rr0)
            snap (rt/snapshot rr1)
            r2a (rt/step rr1)
            r2b (rt/step (rt/restore snap))]
        (is (= (:telemetry r2a) (:telemetry r2b)))))))
