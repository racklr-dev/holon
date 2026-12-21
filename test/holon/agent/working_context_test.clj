(ns holon.agent.working-context-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.working-context :as wc]))

(defn- entry [id state outcome cues]
  {:ep-id id :level 1 :state-id state :action-or-option :act
   :outcome outcome :cue-sdr cues :duration 4.0 :repeat-count 2
   :recall-count 0 :reward 1.0 :damage 0.0 :failure? false
   :salience 2.0 :end-tick 10
   :payload {:to-micro :next-state :to-basin :next-basin
             :portal-exit :exit-a :kind :option-terminated}})

(deftest overlay-rebuild-is-bounded-canonical-edn
  (let [entries (concat [(entry "a" :s {:reward/external 2} [0 2])
                         (entry "b" :s 1 [2 3])]
                        (for [i (range 35)]
                          (entry (str "extra-" i) (keyword (str "s" i)) 0 [4])))
        result (wc/rebuild-overlay entries {})
        overlays (:overlays result)]
    (is (= 32 (count (:entries result))))
    (is (= (set (keys overlays))
           #{:emissions :transitions :outcomes :portals :durations :risks}))
    (is (= {0 2.0 2 4.0 3 2.0}
           (get-in overlays [:emissions :s :cue-counts])))
    (is (= 4.0 (get-in overlays [:transitions [:s :act] :next-state])))
    (is (= 2.0 (get-in overlays [:outcomes [:s :act] {:reward/external 2}])))
    (is (= 2.0 (get-in overlays [:outcomes [:s :act] 1])))
    (is (= 4.0 (get-in overlays [:portals [:s :next-basin] :exit-a])))
    (is (= 4.0 (get-in overlays [:durations [:s :act] :mean])))
    (is (= 16.0 (get-in overlays [:durations [:s :act] :total-duration])))
    (is (= 4.0 (get-in overlays [:risks [:s :act] :observations])))
    (is (vector? (:blend-log-weights result)))
    (is (every? number? (:blend-log-weights result)))
    (is (not (contains? result :store)))
    (is (not (contains? result :episodic-store)))
    (is (= result (wc/rebuild-overlay entries {})))))

(deftest eviction-rebuild-leaves-no-overlay-residue
  (let [warm (wc/rebuild-overlay [(entry "a" :s 1 [0])] {})
        empty-context (wc/rebuild-overlay [] {})]
    (is (seq (:outcomes (:overlays warm))))
    (is (= 32 (get-in empty-context [:counters :capacity])))
    (is (= 0 (get-in empty-context [:counters :entries])))
    (is (= {} (:overlays empty-context)))
    (is (= [] (:entries empty-context)))))
