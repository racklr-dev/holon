(ns doom.hierarchy-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.hierarchy :as hier]
            [doom.scenarios :as sc]
            [doom.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]))

(defn- phase-obs [i]
  (let [combat? (< (long i) 2)]
    {:items (if combat?
              {:enemy-center-near
               {:code (long-array [0 2 4 6]) :category :enemy
                :sector :center :distance :near :salience 1.0}}
              {})
     :scalars {:health 100.0 :ammo 40.0 :ammo-frac 0.8
               :threat (if combat? 1 0) :enemy-prox (if combat? 0.8 0.0)
               :aim-error (if combat? 0.2 0.0) :hits 0.0 :kills 0.0
               :damage 0.0}
     :need-values {:health 100.0 :ammo 0.8
                   :threat (if combat? 1 0) :aim 0.2}
     :phase (if combat? :combat :explore)
     :targets {:enemy-bearing (when combat? 0.1)
               :enemy-sector (when combat? :center)
               :enemy-distance (when combat? :near)
               :enemy-count (if combat? 1 0)}
     :events #{} :tics 0 :raw-vars {} :done-reason nil}))

(defn- scripted-session [counters]
  (let [step (atom 0)
        reset-session! (fn []
                         (swap! counters update :resets (fnil inc 0))
                         (reset! step 0)
                         (phase-obs 0))]
    {:scenario nil
     :seed 1
     :reset! reset-session!
     :step! (fn [_]
              (let [i (swap! step inc)]
                {:observation (phase-obs i)
                 :reward 0.0 :raw-reward 0.0 :done? false
                 :feedback 0.0 :events #{} :info {}}))
     :close! (fn [] nil)}))

(defn- small-runtime []
  (let [scenario (assoc (sc/load-scenario :basic) :max-steps 2)
        counters (atom {})
        session (scripted-session counters)
        scenario (assoc scenario :seed 1)]
    {:scenario scenario :counter counters :session session}))

(deftest hierarchy-config-opt-in-defaults-and-validation
  (is (= {:enabled? true :min-basin-size 1} hier/config))
  (is (nil? (hier/opt-in-config nil)))
  (is (nil? (hier/opt-in-config false)))
  (is (= hier/config (hier/opt-in-config true)))
  (is (= 8 (:consolidation-interval
            (hier/opt-in-config {:consolidation-interval 8}))))
  (is (= 1 (:min-basin-size
            (hier/opt-in-config {:consolidation-interval 8}))))
  (testing "default sensorimotor runtime stays default-off"
    (let [{:keys [scenario session]} (small-runtime)
          r (sm/make-runtime scenario session {:seed 1})]
      (is (not (contains? r :hierarchy)))
      (is (not (contains? (:telemetry r) :hierarchy)))
      (is (not (contains? (get-in r [:holon.sensorimotor.runtime/config
                                     :descriptor :blocks])
                          :goal/level-0)))
      (is (zero? (long (get-in r [:htm :params :apical-input-size]))))))
  (testing "hierarchy option enables the unified stage and goal layout"
    (let [{:keys [scenario session]} (small-runtime)
          r (hier/make-runtime scenario session {:seed 1 :hierarchy true})]
      (is (some? (:hierarchy r)))
      (is (= 1 (long (get-in r [:holon.sensorimotor.runtime/config
                                :config :hierarchy :min-basin-size]))))
      (is (contains? (get-in r [:holon.sensorimotor.runtime/config
                                :descriptor :blocks])
                     :goal/level-0))
      (is (= 16 (long (get-in r [:htm :params :apical-input-size]))))
      (is (contains? (:telemetry r) :hierarchy))
      (is (= 1 (:level-count (:hierarchy (:telemetry r)))))))
  (testing "disabled and invalid options are handled deterministically"
    (let [{:keys [scenario session]} (small-runtime)
          r (hier/make-runtime scenario session {:seed 1 :hierarchy false})]
      (is (not (contains? r :hierarchy)))
      (is (not (contains? (:telemetry r) :hierarchy))))
    (let [{:keys [scenario session]} (small-runtime)
          err (try (hier/make-runtime scenario session
                                      {:seed 1 :hierarchy {:max-levels 0}})
                   nil (catch Exception e (ex-data e)))]
      (is (= :invalid-hierarchy (:error err))))))

(deftest hierarchy-episode-reset-preserves-runtime-learning
  (let [{:keys [scenario session counter]} (small-runtime)
        r0 (hier/make-runtime scenario session
                              {:seed 1 :hierarchy true :episode-reset? true})
        resets0 (get @counter :resets 0)
        r1 (rt/step r0)
        resets1 (get @counter :resets 0)
        r2 (rt/step r1)
        resets2 (get @counter :resets 0)
        r3 (rt/step r2)
        r4 (rt/step r3)
        resets3 (get @counter :resets 0)]
    (is (= 1 resets0) "runtime construction observes and resets once")
    (is (= 2 resets1) "first step observes the retained initial episode flag")
    (is (rt/episode-end? r2))
    (is (not (:terminal? r2)) "a step cap is a time limit, not an ending")
    (is (= 2 (long (get-in r2 [:env :step])))
        "step cap ends episode at step 2")
    (is (true? (get-in r2 [:env :episode-start?]))
        "terminal step arms sidecar reset for the next episode")
    (is (= 2 resets2) "terminal step itself does not reset the sidecar")
    (is (= 1 (long (get-in r3 [:env :step])))
        "new episode restarts env step bookkeeping")
    (is (= 3 (long (:step r3))) "runtime global step keeps advancing")
    (is (= 3 resets3) "fresh episode resets the sidecar once")
    (is (not (:terminal? r3)))
    (is (some? (:hierarchy r3)) "hierarchy learning state persists across episodes")
    (is (= 4 (long (get-in r4 [:hierarchy :clock :tick])))
        "deferred grounding closes the pending hierarchy tick on the next step"))
  (testing "default-off runtime without episode reset keeps rfn single-episode behavior"
    (let [{:keys [scenario session counter]} (small-runtime)
          r0 (sm/make-runtime scenario session {:seed 1})
          r2 (rt/step (rt/step r0))
          resets2 (get @counter :resets 0)
          r3 (rt/step r2)]
      (is (= 2 resets2))
      (is (not (get-in r2 [:env :episode-start?])))
      (is (= 3 (long (get-in r3 [:env :step])))
          "no cross-episode sidecar reset without the opt-in flag")
      (is (= 2 (long (get @counter :resets 0)))))))

(deftest hierarchy-diagnostic-extraction
  (let [h {:levels
           [{:level 0 :kind :primitive :options []}
            {:level 1 :kind :relational
             :basin-map {:basin->micros {:b1 [:explore :retreat] :b2 [:combat]}}
             :options [{:kind :stay :id [:option :stay :b1]}
                       {:kind :reach :id [:option :reach :b1 :b2]}]
             :semimarkov
             {:transition-counts {[:b1 [:option :stay :b1]] {:b1 4.0}
                                  [:b1 [:option :reach :b1 :b2]] {:b2 2.0}}
              :durations {[:b1 [:option :reach :b1 :b2]]
                          {:shape 3.0 :rate 2.0 :observations 5}}
              :failure-counts {[:b1 [:option :reach :b1 :b2]] 2.0}
              :damage-totals {[:b1 [:option :reach :b1 :b2]] 0.5}}
             :current {:basin :b1 :option [:option :reach :b1 :b2]
                       :target :b2 :sojourn 7 :kind :reach}
             :confidence {:efe-margin 0.4 :efe-confidence 0.6
                          :planning-uncertainty 0.2 :visits 3}
             :stats {:ticks 20 :boundary-crossings 3 :interrupts 1
                     :relabels 1}}]
          :stats {:spawns 1 :splits 0 :merges 0 :interrupts 1 :relabels 1
                  :consolidations 2 :boundary-crossings 3
                  :events-processed 9 :top-down-applied 5}
          :shock {:shock-count 0 :cusum-state 0.1}
          :spawn {:candidates [{:tick 64 :status :rejected :n-basins 2}]
                  :rejected [{:tick 64 :status :rejected
                              :reasons [:diameter-within-horizon]}]}}
        s (hier/hierarchy-summary h)
        hab (hier/habitual-stats
             {:action 0
              :selection {:weights {:habitual 0.4}}
              :habitual-proposal {:greedy-action 0
                                  :scores {0 1.0 1 0.5}
                                  :probs {0 0.75 1 0.25}}})]
    (is (= 2 (:level-count s)))
    (is (= 1 (:max-level s)))
    (is (= 2 (get-in s [:levels 1 :basin-count])))
    (is (= {:stay 1 :reach 1} (get-in s [:levels 1 :option-kinds])))
    (is (= 2.0 (get-in s [:levels 1 :failure-count])))
    (is (= 0.5 (get-in s [:levels 1 :damage-total])))
    (is (= 2.5 (get-in s [:durations :mean])))
    (is (= 1 (:nodes (select-keys (get-in s [:durations]) [:nodes]))))
    (is (= 1 (get-in s [:spawn :rejected-count])))
    (is (= {:diameter-within-horizon 1} (get-in s [:spawn :rejected-reasons])))
    (is (= 0.75 (:selectivity hab)))
    (is (= 0.5 (:gap hab)))
    (is (= 0.4 (:confidence hab)))
    (is (true? (:agreed? hab)))))


(deftest hierarchy-profile-passes-model-and-apical-override
  (let [{:keys [scenario session]} (small-runtime)
        profile {:grid [1 1] :buckets 4 :active-bits 2 :columns 32
                 :cells-per-column 2}
        ro (hier/runtime-opts scenario session
                              {:seed 1 :hierarchy true :model profile
                               :apical-input-size 8})
        space (sm/space profile)]
    (is (= 32 (get-in ro [:initial :htm :params :column-count])))
    (is (= 2 (get-in ro [:initial :htm :params :cells-per-column])))
    (is (= 8 (get-in ro [:initial :htm :params :apical-input-size])))
    (is (= (:n space) (get-in ro [:feature-space :n])))
    (is (= 64 (get-in ro [:descriptor :blocks :htm :width])))
    (is (= 32 (get-in ro [:initial :spatial-pooler :n-columns])))))
