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
