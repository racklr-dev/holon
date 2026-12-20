(ns doom.learning-eval-test
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [doom.learning-aggregate :as agg]
            [doom.learning-common :as lc]
            [doom.learning-eval :as leval]
            [doom.learning-report :as report]))

(defn- indicators []
  {:spatial-pooler {:under-capacity? false :over-capacity? true
                    :saturated? false}
   :temporal-memory {:under-capacity? false :over-capacity? true
                     :saturated? false}
   :policy {:under-capacity? false :over-capacity? true :saturated? false}
   :rl {:q-under-capacity? false :q-over-capacity? true
        :q-saturated? false :value-under-capacity? false
        :value-over-capacity? true :value-saturated? false}})

(defn- learning-row [arm seed ep reward]
  (let [hier? (= arm lc/hierarchy-arm)]
    {:scenario :basic :arm arm :seed seed :episode ep
     :reward reward :shaped-reward reward :steps 10
     :reached? (>= (double reward) 0.0)
     :block (* lc/block-size (quot (long ep) lc/block-size))
     :diagnostics
     (cond-> {:indicators (indicators)
              :tm-used-cells 4 :tm-unused-cells 12 :tm-live-cells 16
              :tm-burst-rate 0.2 :tm-prediction-accuracy 0.5
              :mean-total-drive 1.0 :mean-curiosity-bonus 0.1
              :mean-credit-reward 0.2
              :agenda-active-counts {:threat 10}
              :planning-mode-counts {:deliberative 10}
              :efe-fallback-rate 0.0 :skill-proposal-rate 1.0}
       hier? (assoc :hierarchy
                    {:goal-blocks {:active-ids 2 :archived-ids 1
                                   :goal-levels 1 :sdr-bits-total 4
                                   :peak-goal-levels 2 :peak-sdr-bits 8
                                   :mean-goal-levels-step 1.5
                                   :mean-sdr-bits-step 6.0
                                   :goal-level-steps 5 :steps 10}}))}))

(defn- sample-shards []
  (vec (for [arm lc/arms
             seed lc/seeds]
         {:scenario :basic :config-hash "fnv1a32-test" :seed seed :arm arm
          :episodes 12
          :rows (vec (for [ep (range 12)]
                       (learning-row arm seed ep
                                     (if (= arm lc/hierarchy-arm)
                                       2.0 1.0))))})))

(deftest arm-opts-match-preregistered-config
  (let [flat (leval/arm-opts lc/flat-arm)
        hier (leval/arm-opts lc/hierarchy-arm)]
    (is (= lc/flat-arm (:arm flat)))
    (is (false? (:hierarchy flat)))
    (is (false? (:include-hierarchy? flat)))
    (is (true? (:episode-reset? flat)))
    (is (= lc/hierarchy-arm (:arm hier)))
    (is (true? (:hierarchy hier)))
    (is (true? (:include-hierarchy? hier)))
    (is (true? (:goal-blocks? hier)))
    (is (thrown? clojure.lang.ExceptionInfo (leval/arm-opts "bogus")))))

(deftest aggregate-rows-builds-matched-arm-comparison-and-diagnostics
  (let [res (agg/aggregate-rows (sample-shards)
                                {:commit "c1" :shard-commit "c1"})
        summary (:summary res)
        diags (:diagnostics res)]
    (is (= 120 (count (:rows res))))
    (is (= 2 (count (get-in summary [:arms]))))
    (is (= 60 (get-in summary [:arms lc/flat-arm :basic :n])))
    (is (= 1.0 (get-in summary [:arms lc/flat-arm :basic :mean-reward])))
    (is (= 2.0 (get-in summary [:arms lc/hierarchy-arm :basic :mean-reward])))
    (is (contains? (get-in summary [:frozen-comparisons lc/flat-arm :basic])
                   :agent))
    (is (= 1.0 (get-in summary [:arm-comparisons :basic :diff])))
    (is (= 1.0 (get-in summary [:arm-comparisons :basic :ci-lo])))
    (is (= 1.0 (get-in summary [:arm-comparisons :basic :ci-hi])))
    (is (= 60 (get-in diags [lc/hierarchy-arm :basic :goal-blocks :episodes])))
    (is (= 2.0 (get-in diags [lc/hierarchy-arm :basic :goal-blocks
                             :mean-peak-goal-levels])))
    (is (= 8 (get-in diags [lc/hierarchy-arm :basic :goal-blocks
                           :max-peak-sdr-bits])))
    (is (= 0.5 (get-in diags [lc/hierarchy-arm :basic :goal-blocks
                             :goal-level-step-fraction])))
    (is (contains? (get-in diags [lc/hierarchy-arm :basic]) :hierarchy))
    (is (not (contains? (get-in diags [lc/flat-arm :basic]) :hierarchy)))
    (is (not (contains? (get-in diags [lc/flat-arm :basic]) :goal-blocks)))
    (is (contains? (get-in diags [lc/flat-arm :basic :block-curves 0])
                   :mean-reward))
    (is (= 600 (get-in diags [lc/flat-arm :basic :runtime :steps])))
    (is (= {:deliberative 1.0}
           (get-in diags [lc/flat-arm :basic :runtime
                          :planning-mode-fractions])))
    (is (= {:threat 1.0}
           (get-in diags [lc/flat-arm :basic :runtime
                          :agenda-active-fractions])))
    (is (= :learning-r2 (get-in res [:protocol :protocol])))
    (is (= [lc/flat-arm lc/hierarchy-arm] (get-in res [:protocol :arms])))
    (is (= "c1" (get-in res [:provenance :source-commit])))
    (is (false? (get-in summary [:adoption :adopted?])))))

(deftest learning-report-includes-both-arms-and-honest-notes
  (let [res (agg/aggregate-rows (sample-shards)
                                {:commit "c1" :shard-commit "c1"})
        md (report/learning-report-md (:summary res) (:diagnostics res) "c1")]
    (is (str/includes? md "learning-r2"))
    (is (str/includes? md lc/flat-arm))
    (is (str/includes? md lc/hierarchy-arm))
    (is (str/includes? md "hierarchy - flat"))
    (is (str/includes? md "goal-blocks"))
    (is (str/includes? md "adoption is not automatic"))))
