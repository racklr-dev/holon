(ns holon.architecture-eow12-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.grounding :as grounding]
            [holon.region.belief :as belief]
            [holon.region.decision :as region-decision]
            [holon.scope.discover :as scope-disc]
            [holon.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- e12-approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-9))

(defn- e12-synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(defn- e12-informative-model [states]
  (let [tc (vec (for [a (range 2) s (range states) s2 (range states)]
                  (* 1000.0 (if (= s s2) 1.0 0.0))))
        oc (vec (for [a (range 2) s (range states) o (range 2)]
                  (* 1000.0 (if (= o (if (= a s) 1 0)) 1.0 0.0))))]
    (-> (belief/make-action-model
         {:actions 2 :states states :outcomes 2
          :prior 0.0001 :forget 1.0})
        (assoc :transition-counts tc :outcome-counts oc
               :observations 4000))))

(deftest scope-soft-mapping-uses-registry-state-indices
  (let [standard-decision (var-get
                           (resolve 'holon.sensorimotor.runtime/standard-decision))
        model (e12-informative-model 4)
        reg0 (grounding/make-state-registry {:max-active 8})
        [reg1 _] (grounding/ensure-state reg0 1)
        [reg2 _] (grounding/ensure-state reg1 :other)
        [reg3 _] (grounding/ensure-state reg2 0)
        descriptor {:n 4 :blocks {:htm {:id :htm :width 4 :offset 0
                                        :modality :htm}}}
        cfg {:state-belief-mode :scope-soft
             :preferences [0.0 0.0]
             :efe-opts {:horizon 2 :gamma 0.95 :costs [0.0 0.0]}}
        ctx {:step 0
             :decision {:head (region-decision/make-head
                               {:option-values [0.0 0.0]})}
             :beliefs {:action-model model}
             :regions {}
             :htm {}
             :drive-features {}
             :grounding {:registry reg3}
             :env-observation {:decision-state 0}
             :scope-candidates [{:id 0 :similarity 0.8}
                                {:id 1 :similarity 0.2}]}
        aspace (sm/action-space [{:id :act :actions 2}])
        res (standard-decision aspace descriptor cfg ctx)
        belief (vec (:state-belief (:efe res)))]
    (is (= 4 (count belief)))
    (is (e12-approx= 1.0 (reduce + 0.0 belief)))
    (is (e12-approx= 0.8 (nth belief 2))
        "centroid id 0 maps through registry to state index 2")
    (is (e12-approx= 0.2 (nth belief 0))
        "centroid id 1 maps through registry to state index 0")
    (is (zero? (double (nth belief 1))))))

(defn- e12-scrambling-scope [scope-state ctx]
  (let [fine (get-in scope-state [:scope :fine])
        ^doubles flat (:flat fine)
        cap (long (:cap fine))
        n (long (:n fine))]
    (dotimes [b n]
      (aset flat (+ (* b cap) 0) 0.0)
      (aset flat (+ (* b cap) 1) (if (< b 4) 1.0 0.0)))
    [scope-state {:path [0 0] :node "scope/f0" :coarse-node "scope/c0"
                  :created [false false] :forced? false :capped [false false]
                  :fine-similarity 1.0 :coarse-similarity 1.0}]))

(deftest scope-soft-runtime-uses-pre-observe-similarities
  (let [disc0 (scope-disc/make-scope
               {:n 8 :fine-threshold 0.7 :coarse-threshold 0.2 :alpha 1.0})
        [disc1 _] (scope-disc/observe! disc0 (long-array [0 1]))
        [disc2 _] (scope-disc/observe! disc1 (long-array [2 3]))
        scope-state {:scope disc2 :model {}}
        [reg0 _] (grounding/ensure-state
                  (grounding/make-state-registry {:max-active 4}) 0)
        [reg1 _] (grounding/ensure-state reg0 1)
        base (e12-synthetic-opts)
        cfg (assoc (:config base)
                   :state-belief-mode :scope-soft
                   :preferences [0.0 0.0]
                   :efe-opts {:horizon 2 :gamma 0.95 :costs [0.0 0.0]}
                   :grounding {:max-active 4 :threshold 0.05 :registry reg1})
        opts (-> base
                 (assoc :config cfg)
                 (assoc-in [:initial :scope] scope-state)
                 (assoc :collaborators
                        {:scope e12-scrambling-scope
                         :spatial-pooler
                         (fn [sp-state _]
                           [sp-state {:active-columns (long-array [0 1])}])}))
        r (rt/step (rt/make-runtime opts))
        belief (vec (get-in r [:decision :efe :state-belief]))]
    (is (= 2 (count belief)))
    (is (e12-approx= 1.0 (reduce + 0.0 belief)))
    (is (e12-approx= 1.0 (nth belief 0))
        "pre-observe centroid 0 similarity maps to state index 0")
    (is (zero? (double (nth belief 1))))))

(deftest need-move-shaping-scales-with-need-span
  (let [small {:id :small :setpoint 1.0 :range [0.0 1.0]
               :weight 1.0 :exponent 1.0 :floor 0.0}
        large {:id :large :setpoint 100.0 :range [0.0 100.0]
               :weight 1.0 :exponent 1.0 :floor 0.0}
        s-small (grounding/make-outcome-schema [small] [] {:threshold 0.05})
        s-large (grounding/make-outcome-schema [large] [] {:threshold 0.05})
        idx (fn [schema need bin]
              (first (keep-indexed
                      (fn [i e]
                        (when (and (= need (:need e)) (= bin (:bin e))) i))
                      (:entries schema))))
        us (grounding/outcome-utilities s-small [small] {:small 0.6})
        ul (grounding/outcome-utilities s-large [large] {:large 60.0})
        si (fn [schema need bin] (idx schema need bin))]
    (is (e12-approx= (nth us (si s-small :small -1))
                     (nth ul (si s-large :large -1))))
    (is (e12-approx= (nth us (si s-small :small 1))
                     (nth ul (si s-large :large 1))))
    (is (< (double (nth ul (si s-large :large -1))) -0.01)
        "0-100 need utility is not drowned by span division")
    (is (> (double (nth ul (si s-large :large 1))) 0.01))))

(deftest arbiter-direct-value-and-td-path-parity
  (let [a (-> (arbiter/make-arbiter {:feature-width 4 :prior-var 0.04
                                     :sigma2 0.02 :explore :greedy})
              (arbiter/add-candidate 0)
              (arbiter/add-candidate 1)
              (arbiter/observe 0 [0 1] 1.0)
              (arbiter/observe 1 [1 2] 0.5))
        fm {0 [0 1] 1 [1 2]}
        direct (arbiter/value-estimates a fm)
        via-select (:means (second (arbiter/select
                                    (assoc a :explore :greedy) fm)))
        target (arbiter/td-target a 2.0 0.5 {:next-features-by-id fm})]
    (is (= direct via-select))
    (is (e12-approx= (+ 2.0 (* 0.5 (reduce max (vals direct)))) target))))

(deftest arbiter-rejects-non-adjacent-duplicate-features
  (let [a (-> (arbiter/make-arbiter {:feature-width 4})
              (arbiter/add-candidate 0))]
    (is (thrown-with-msg?
         Exception #"must be distinct"
         (arbiter/observe a 0 [0 1 0] 1.0)))))
