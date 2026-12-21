(ns holon.architecture-33c-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(defn- test-partition []
  (let [A [:basin :a] B [:basin :b]]
    {:schema-version 1 :type :partition
     :micro->basin {:a A :b B}
     :basin->micros {A [:a] B [:b]}
     :basins {A {:id A :members [:a] :size 1 :confidence 1.0}
              B {:id B :members [:b] :size 1 :confidence 1.0}}
     :adjacency {A #{B} B #{A}}
     :portals {}
     :metrics {:n-micro 2 :n-basins 2 :micro-diameter 1 :basin-diameter 1
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition :canonical-order [:a :b]}))

(deftest runtime-terminal-step-after-deferred-grounding-closes-both-hierarchy-transitions
  (let [base (synthetic-opts)
        cfg (:config base)
        hcfg {:enabled? true :max-levels 2 :max-basins 4
              :min-basin-size 1 :min-clusters 2 :max-clusters 2
              :min-timescale-separation 1.2 :min-dwell-ratio 0.4
              :max-boundary-flux 0.65 :min-edge-count 1.0
              :consolidation-interval 100 :level-horizon 2
              :forget 1.0 :option-exploration-weight 1.0}
        gcfg {:max-active 4 :threshold 0.05
              :outcome-schema (grounding/make-outcome-schema [] [:e1 :e2])
              :state-fn (fn [ctx] (get-in ctx [:env-observation :state-id]))}
        step-calls (atom 0)
        orig-observe (:observe (:env base))
        orig-step (:step (:env base))
        env {:initial (:initial (:env base))
             :observe (fn [e]
                        (let [obs (orig-observe e)
                              id (if (zero? (long (:state e 0))) :a :b)]
                          (assoc obs :state-id id :decision-state id)))
             :step (fn [e action-ctx]
                     (let [k (swap! step-calls inc)
                           r (orig-step e action-ctx)]
                       (if (= 1 (long k))
                         (assoc-in (assoc r :terminal? false)
                                   [:transition :next-state-id] nil)
                         (assoc r :terminal? true :damage 0.5))))}
        seen (atom [])
        opts (-> base
                 (assoc :env env)
                 (assoc-in [:config :grounding] gcfg)
                 (assoc-in [:config :hierarchy] hcfg)
                 (assoc :collaborators
                        {:hierarchy (fn [state ctx]
                                      (swap! seen conj ctx)
                                      (hr/step-coordinator state ctx))}))
        rt0 (rt/make-runtime opts)
        h0 (h/attach-partition (:hierarchy rt0) (test-partition)
                               {:current-micro :a})
        rt1 (rt/step (assoc rt0 :hierarchy h0))
        ctxs-after-first (vec @seen)
        rt2 (rt/step rt1)
        ctxs-after-second (vec @seen)
        h2 (:hierarchy rt2)
        terminal-events (filter #(and (= :option-terminated (:kind %))
                                      (= :terminal-episode-end (:cause %)))
                                (:events h2))]
    (is (some? (:grounding-pending rt1))
        "first non-terminal tick stores deferred grounding pending")
    (is (empty? ctxs-after-first)
        "deferred non-terminal tick skips hierarchy stage")
    (is (= 2 (count ctxs-after-second))
        "terminal tick runs hierarchy on closed pending then current terminal ctx")
    (let [[first-ctx second-ctx] ctxs-after-second]
      (is (false? (boolean (:terminal? first-ctx))))
      (is (= :b (get-in first-ctx [:env-result :transition :next-state-id])))
      (is (= :a (get-in first-ctx [:env-result :transition :state-id])))
      (is (true? (boolean (:terminal? second-ctx))))
      (is (true? (boolean (get-in second-ctx [:env-result :terminal?]))))
      (is (== 0.5 (double (get-in second-ctx [:env-result :damage])))))
    (is (true? (get-in h2 [:episode :just-reset?]))
        "terminal hierarchy state resets episode after current terminal ctx")
    (is (nil? (get-in h2 [:levels 1 :current :basin])))
    (is (nil? (get-in h2 [:levels 1 :current :option])))
    (is (seq terminal-events)
        "terminal transition closes active hierarchy option in order")
    (is (some #(and (== 0.5 (double (:damage %)))
                    (= :terminal-episode-end (:cause %)))
              terminal-events)
        "terminal damage from current step reaches hierarchy close-out")
    (is (nil? (:grounding-pending rt2)))
    (is (sm/validate-state
         (dissoc rt2 :holon.sensorimotor.runtime/config
                 :holon.sensorimotor.runtime/collaborators)))))

(deftest stable-curiosity-key-passes-full-context-to-state-fn
  (testing "fallback state-fn sees full post-scope context and defaults grounding"
    (let [seen (atom nil)
          state-fn (fn [ctx] (reset! seen ctx) :custom/stable)
          config {:grounding {:state-fn state-fn}}
          runtime {:curiosity {}
                   :grounding {:schema-version 1 :registry {}
                               :outcome-schema {}}}
          ctx {:env-observation {}
               :sensory-observation {}
               :runtime runtime
               :config config
               :scope-fine-id :scope/fine-1
               :features [1 2 3]
               :spatial-columns [4 5]
               :htm {:lru-step 0}}
          key ((var-get (resolve 'holon.sensorimotor.runtime/stable-curiosity-key))
               config ctx)]
      (is (= :custom/stable key))
      (is (= :scope/fine-1 (:scope-fine-id @seen)))
      (is (= [1 2 3] (vec (:features @seen))))
      (is (= [4 5] (vec (:spatial-columns @seen))))
      (is (map? (:htm @seen)))
      (is (= (:grounding runtime) (:grounding @seen)))))
  (testing "runtime passes post-scope context on the decision-time curiosity key"
    (let [calls (atom [])
          state-fn (fn [ctx]
                     (swap! calls conj
                            {:scope-fine-id (:scope-fine-id ctx)
                             :features-count (count (:features ctx))
                             :spatial-count (count (:spatial-columns ctx))
                             :htm? (map? (:htm ctx))
                             :grounding? (some? (:grounding ctx))}))
          base (synthetic-opts)
          opts (-> base
                   (assoc-in [:config :curiosity]
                             {:beta 0.5 :max-bonus 1.0 :critical-drive 10.0
                              :max-keys 16})
                   (assoc-in [:config :grounding]
                             {:max-active 4 :threshold 0.05
                              :outcome-schema (grounding/make-outcome-schema [] [:hit])
                              :state-fn state-fn}))
          r1 (rt/step (rt/make-runtime opts))
          post-scope (filter #(and (pos? (long (:features-count %)))
                                   (pos? (long (:spatial-count %)))
                                   (:htm? %) (:grounding? %))
                             @calls)]
      (is (some? r1))
      (is (seq post-scope)
          "state-fn invoked by post-scope stable-curiosity-key sees full ctx"))))

(deftest sojourn-cost-uses-multi-need-total-drive-preference-order
  (let [health {:id :health :setpoint 1.0 :range [0.5 1.0]
                :weight 1.0 :exponent 1.0 :floor 0.1}
        energy {:id :energy :setpoint 1.0 :range [0.5 1.0]
                :weight 1.0 :exponent 1.0}
        needs [health energy]
        schema (grounding/make-outcome-schema needs [:danger] {:threshold 0.05})
        values {:health 0.3 :energy 0.9}
        opts {:sojourn-cost-weight 1.0 :event-utilities {:danger -1.0}}
        utilities (grounding/outcome-utilities schema needs values opts)
        prefs (grounding/preferences-from-needs schema needs values
                                               (assoc opts :beta 1.0))
        idx (fn [pred]
              (first (keep-indexed (fn [i e] (when (pred e) i)) (:entries schema))))
        health-gain (idx #(and (= :health (:need %)) (= 1 (long (:bin %)))))
        health-stable (idx #(and (= :health (:need %)) (zero? (long (:bin %)))))
        energy-stable (idx #(and (= :energy (:need %)) (zero? (long (:bin %)))))
        danger (idx #(= :danger (:event %)))]
    (is (= (grounding/outcome-utilities schema needs values)
           (grounding/outcome-utilities schema needs values
                                        {:sojourn-cost-weight 0.0}))
        "zero sojourn weight preserves exact default utilities")
    (is (> (double (nth utilities health-gain))
           (double (nth utilities energy-stable)))
        "distressed healing must outrank healthy neutral under sojourn cost")
    (is (> (double (nth utilities health-gain))
           (double (nth utilities health-stable))))
    (is (> (double (nth utilities energy-stable))
           (double (nth utilities danger))))
    (is (> (double (nth prefs health-gain))
           (double (nth prefs energy-stable)))
        "softmax preference order follows total-drive sojourn shaping")
    (is (> (double (nth prefs energy-stable))
           (double (nth prefs danger))))))

(deftest runtime-forwards-top-level-anti-dwell-and-distill-config
  (let [base (synthetic-opts)
        top {:anti-dwell-weight 0.5 :anti-dwell-scale 0.25
             :settle-weight 0.25 :anti-dwell-drive 0.9
             :habitual-distill-rate 0.5
             :habitual-distill-min-confidence 0.3
             :habitual-distill-min-margin 0.0
             :habitual-distill-max-uncertainty 1.0
             :habitual-distill-max-delta 0.05}
        top-opts (merge base top)
        nested-opts (update base :config merge top)
        rt-top (rt/make-runtime top-opts)
        rt-nested (rt/make-runtime nested-opts)
        cfg-top (:config (:holon.sensorimotor.runtime/config rt-top))
        cfg-nested (:config (:holon.sensorimotor.runtime/config rt-nested))
        merged (hr/decision-efe-opts
                cfg-top {:total-drive 0.9 :drive-features {:total-drive 0.9}
                         :inference-decision {:state-prior {}
                                              :state-prior-precision 0.0}}
                {:preferences [0.0 0.0] :state 0})]
    (doseq [k (keys top)]
      (is (= (get top k) (get cfg-top k))
          (str "top-level " k " forwarded into runtime config")))
    (is (= (select-keys cfg-top (keys top))
           (select-keys cfg-nested (keys top))))
    (is (= 0.5 (double (:anti-dwell-weight merged))))
    (is (= 0.25 (double (:anti-dwell-scale merged))))
    (is (= 0.25 (double (:settle-weight merged))))
    (is (= 0.9 (double (:anti-dwell-drive merged))))
    (let [a (rt/step (rt/step (rt/make-runtime top-opts)))
          b (rt/step (rt/step (rt/make-runtime nested-opts)))
          off (rt/step (rt/step (rt/make-runtime base)))]
      (is (= (:habitual a) (:habitual b))
          "top-level habitual distill config matches nested config behavior")
      (is (pos? (long (or (get-in a [:habitual :distill-step]) 0))))
      (is (not= (:weights (:habitual a))
                (:weights (:habitual off)))))))
