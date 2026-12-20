(ns doom.hierarchy-eval-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.hierarchy :as hier]
            [doom.hierarchy-aggregate :as agg]
            [doom.hierarchy-eval :as heval]
            [doom.scenarios :as sc]
            [holon.sensorimotor.runtime :as rt]))

(defn- obs [i]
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

(defn- fake-session []
  (let [step (atom 0)]
    {:reset! (fn [] (reset! step 0) (obs 0))
     :step! (fn [_]
              (let [i (swap! step inc)]
                {:observation (obs i)
                 :reward 0.5 :raw-reward 0.5 :done? false
                 :feedback 0.0 :events #{} :info {}}))
     :close! (fn [] nil)}))

(deftest run-episode-wires-hierarchy-diagnostics
  (let [scenario (assoc (sc/load-scenario :basic) :max-steps 3 :seed 1)
        session (fake-session)
        r0 (heval/make-runtime scenario session {:seed 1})
        {:keys [final row]} (heval/run-episode scenario r0 1 0)
        hd (get-in row [:diagnostics :hierarchy])]
    (is (= :basic (:scenario row)))
    (is (= heval/arm (:arm row)))
    (is (= :sensorimotor-hierarchy (:policy row)))
    (is (= 1 (:seed row)))
    (is (= 0 (:episode row)))
    (is (= 3 (:steps row)))
    (is (= 1.5 (:reward row)))
    (is (true? (:done? row)))
    (is (some? final))
    (is (= 3 (get-in hd [:steps])))
    (is (= 1 (get-in hd [:final :level-count])))
    (is (contains? hd :precision))
    (is (contains? hd :confidence))
    (is (contains? hd :habitual))
    (is (contains? hd :sojourn))
    (is (contains? hd :events))
    (is (contains? hd :consolidations))
    (is (contains? hd :stats-delta))
    (is (contains? hd :failures))
    (is (contains? (:indicators (:diagnostics row)) :temporal-memory))))

(deftest goal-block-summary-counts-registry-and-sdr-bits
  (let [s (hier/goal-block-summary
           {:goal-ids {:width 64 :active-bits 4 :next-slot 3
                       :id->slot {:a 0 :b 1} :archived {:c 2}}
            :goal-sdrs {1 [0 1 2 3] 2 []}})]
    (is (= 64 (:width s)))
    (is (= 4 (:active-bits s)))
    (is (= 3 (:next-slot s)))
    (is (= 2 (:active-ids s)))
    (is (= 1 (:archived-ids s)))
    (is (= 1 (:goal-levels s)))
    (is (= 4 (:sdr-bits-total s)))
    (is (= {1 4 2 0} (:sdr-bits-by-level s))))
  (is (nil? (hier/goal-block-summary nil))))

(deftest learning-arm-options-control-hierarchy-row-diagnostics
  (let [scenario (assoc (sc/load-scenario :basic) :max-steps 3 :seed 1)
        flat-opts {:arm "sensorimotor-flat" :policy :sensorimotor-flat
                   :include-hierarchy? false :hierarchy false
                   :episode-reset? true}
        flat-r0 (heval/make-runtime scenario (fake-session)
                                    (assoc flat-opts :seed 1))
        {:keys [row]} (heval/run-episode-opts
                       {:scenario scenario :r0 flat-r0 :seed 1 :episode 0
                        :opts flat-opts})]
    (is (= "sensorimotor-flat" (:arm row)))
    (is (= :sensorimotor-flat (:policy row)))
    (is (not (contains? (:diagnostics row) :hierarchy)))
    (is (contains? (:diagnostics row) :indicators)))
  (let [scenario (assoc (sc/load-scenario :basic) :max-steps 3 :seed 1)
        hier-opts {:arm "sensorimotor-hierarchy"
                   :policy :sensorimotor-hierarchy
                   :include-hierarchy? true :goal-blocks? true
                   :hierarchy true :episode-reset? true}
        r0 (heval/make-runtime scenario (fake-session)
                               (assoc hier-opts :seed 1))
        {:keys [row]} (heval/run-episode-opts
                       {:scenario scenario :r0 r0 :seed 1 :episode 0
                        :opts hier-opts})
        hd (get-in row [:diagnostics :hierarchy])]
    (is (= "sensorimotor-hierarchy" (:arm row)))
    (is (= :sensorimotor-hierarchy (:policy row)))
    (is (contains? hd :goal-blocks))
    (is (= 64 (get-in hd [:goal-blocks :width])))
    (is (contains? hd :precision))))

(deftest hierarchy-eval-passes-model-profile-and-tracks-step-activity
  (let [scenario (assoc (sc/load-scenario :basic) :max-steps 3 :seed 1)
        profile {:grid [1 1] :buckets 4 :active-bits 2 :columns 32
                 :cells-per-column 2}
        opts {:arm "sensorimotor-hierarchy"
              :policy :sensorimotor-hierarchy :include-hierarchy? true
              :goal-blocks? true :track-activity? true :hierarchy true
              :episode-reset? true :model profile :apical-input-size 8}
        r0 (heval/make-runtime scenario (fake-session) opts)
        {:keys [row]} (heval/run-episode-opts
                       {:scenario scenario :r0 r0 :seed 1 :episode 0
                        :opts opts})
        d (:diagnostics row)]
    (is (= 32 (get-in r0 [:htm :params :column-count])))
    (is (= 2 (get-in r0 [:htm :params :cells-per-column])))
    (is (= 8 (get-in r0 [:htm :params :apical-input-size])))
    (is (= 64 (get-in r0 [:holon.sensorimotor.runtime/config
                          :descriptor :blocks :htm :width])))
    (is (= 2 (get-in d [:tm-activity :tm-steps])))
    (is (number? (get-in d [:tm-prediction-accuracy])))
    (is (contains? (get-in d [:hierarchy :goal-blocks]) :peak-goal-levels))
    (is (= 2 (get-in d [:hierarchy :goal-blocks :steps])))))

(defn- sample-hrow []
  {:steps 10 :level-count-sum 15 :max-level-count 2
   :relational-steps 5 :level2-steps 0
   :active-level-counts {0 5 1 5}
   :active-option-kinds {:stay 7 :reach 3}
   :precision {:n 10 :raw-sum 2.0 :effective-sum 1.0 :gate-sum 5.0
               :positive-count 6
               :attenuation-sums {:total-drive 1.0 :floor-proximity 0.0
                                  :urgency 0.0 :surprise 0.0}}
   :confidence {:n 5 :margin-sum 1.0 :efe-confidence-sum 2.0
                :planning-uncertainty-sum 1.5}
   :habitual {:n 10 :confidence-sum 4.0 :selectivity-sum 8.0
              :gap-sum 2.0 :agree-count 7}
   :sojourn {:n 5 :sum 20 :max 6}
   :events {:kind-counts {:option-selected 2 :option-interrupted 1}
            :selected-option-kinds {:reach 1 :stay 1}
            :interrupt-causes {:shock 1}
            :terminations 2 :termination-duration-sum 6.0
            :termination-duration-max 4.0
            :interrupt-elapsed-sum 5.0 :interrupt-elapsed-n 1
            :relabel-events 1 :failure-events 1}
   :consolidations {:evaluations 1 :status-counts {:rejected 1}
                    :reason-counts {:diameter-within-horizon 1}
                    :candidate-sums {:n-basins 2.0 :diameter 1.0
                                     :transitions 25.0}
                    :candidate-n 1}
   :stats-delta {:interrupts 1 :relabels 1 :consolidations 1 :spawns 0}
   :failures {:failure-count 1.0 :damage-total 0.25}
   :final {:level-count 2
           :levels [{:level 0 :kind :primitive :basin-count 0
                     :option-count 6 :option-kinds {:primitive 6}
                     :transition-rows 3 :failure-count 0.0
                     :damage-total 0.0}
                    {:level 1 :kind :relational :basin-count 2
                     :option-count 3 :option-kinds {:stay 2 :reach 1}
                     :transition-rows 4 :failure-count 1.0
                     :damage-total 0.25}]
           :durations {:nodes 2 :observations 5 :mean 2.5
                       :max-mean 3.0 :max-upper 7}}})

(deftest aggregate-hierarchy-pools-counts-and-means
  (let [h (sample-hrow)
        rows [{:seed 1 :episode 0 :diagnostics {:hierarchy h}}
              {:seed 2 :episode 0 :diagnostics {:hierarchy h}}]
        agg (agg/aggregate-hierarchy-diagnostics rows)]
    (is (= 20 (get-in agg [:steps])))
    (is (= 2 (get-in agg [:levels :max-level-count])))
    (is (= 1.5 (get-in agg [:levels :mean-level-count])))
    (is (= 0.5 (get-in agg [:levels :relational-step-fraction])))
    (is (= 0.5 (get-in agg [:levels :active-level-fractions 0])))
    (is (= 0.7 (get-in agg [:options :active-option-kind-fractions :stay])))
    (is (= {:reach 2 :stay 2} (get-in agg [:options :selected-option-kinds])))
    (is (= 2 (get-in agg [:spawn :evaluations])))
    (is (= {:rejected 2} (get-in agg [:spawn :status-counts])))
    (is (= {:diameter-within-horizon 2}
           (get-in agg [:spawn :reason-counts])))
    (is (= 2.0 (get-in agg [:spawn :candidate-means :n-basins])))
    (is (= 2 (get-in agg [:interrupts :count])))
    (is (= {:shock 2} (get-in agg [:interrupts :causes])))
    (is (= 5.0 (get-in agg [:interrupts :mean-elapsed])))
    (is (= 2 (get-in agg [:relabels :count])))
    (is (= 2.0 (get-in agg [:failures :failure-count])))
    (is (= 0.5 (get-in agg [:failures :damage-total])))
    (is (= 10 (get-in agg [:sojourn :n])))
    (is (= 4.0 (get-in agg [:sojourn :mean])))
    (is (= 6 (get-in agg [:sojourn :max])))
    (is (= 20 (get-in agg [:precision :n])))
    (is (= 0.2 (get-in agg [:precision :raw-mean])))
    (is (= 0.1 (get-in agg [:precision :effective-mean])))
    (is (= 0.5 (get-in agg [:precision :gate-mean])))
    (is (= 0.6 (get-in agg [:precision :positive-fraction])))
    (is (= 0.1 (get-in agg [:precision :attenuation-means :total-drive])))
    (is (= 0.2 (get-in agg [:confidence :margin-mean])))
    (is (= 0.4 (get-in agg [:confidence :efe-confidence-mean])))
    (is (= 0.4 (get-in agg [:habitual :confidence-mean])))
    (is (= 0.8 (get-in agg [:habitual :selectivity-mean])))
    (is (= 0.2 (get-in agg [:habitual :gap-mean])))
    (is (= 0.7 (get-in agg [:habitual :agreement-rate])))
    (is (= 4 (get-in agg [:events :terminations])))
    (is (= 3.0 (get-in agg [:events :mean-termination-duration])))
    (is (= {1 2 2 2}
           (get-in agg [:levels :final :per-seed-level-counts])))
    (is (= {:spawns 0 :interrupts 2 :relabels 2 :consolidations 2}
           (select-keys (get-in agg [:stats])
                        [:spawns :interrupts :relabels :consolidations])))
    (let [l1 (first (filter #(= 1 (:level %))
                            (get-in agg [:levels :final :levels])))]
      (is (= 2.0 (:mean-basins l1)))
      (is (= 3.0 (:mean-options l1)))
      (is (= {:stay 4 :reach 2} (:option-kinds l1))))
    (is (= 2 (get-in agg [:levels :final :durations :seeds])))
    (is (= 2.5 (get-in agg [:levels :final :durations
                           :mean-predictive-mean])))
    (is (= 7 (get-in agg [:levels :final :durations :max-upper-bound])))))
