(ns holon.agent.modulators-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.modulators :as m]))

(defn- approx [a b] (< (Math/abs (- (double a) (double b))) 1e-9))

(def golden-steps
  [{:base_sum_importance_of_intentions 0.8
    :base_sum_urgency_of_intentions 0.6
    :base_competence_for_intention 0.4
    :base_importance_of_intention 0.5
    :base_urgency_of_intention 0.3
    :base_number_of_active_motives 2.0
    :base_number_of_expected_events 7.0
    :base_number_of_unexpected_events 2.0
    :base_urge_change 0.1
    :base_sum_of_urges 0.7}
   {:base_sum_importance_of_intentions 0.2
    :base_sum_urgency_of_intentions 0.1
    :base_competence_for_intention 0.8
    :base_importance_of_intention 0.2
    :base_urgency_of_intention 0.1
    :base_number_of_active_motives 1.0
    :base_number_of_expected_events 1.0
    :base_number_of_unexpected_events 8.0
    :base_urge_change -0.2
    :base_sum_of_urges 0.3}
   {:base_sum_importance_of_intentions 0.5
    :base_sum_urgency_of_intentions 0.5
    :base_competence_for_intention 0.5
    :base_importance_of_intention 0.4
    :base_urgency_of_intention 0.4
    :base_number_of_active_motives 3.0
    :base_number_of_expected_events 5.0
    :base_number_of_unexpected_events 5.0
    :base_urge_change 0.0
    :base_sum_of_urges 0.5}])

(def golden
  [{:base_age 1.0 :base_unexpectedness 0.0 :emo_pleasure 0.049493311084
    :emo_activation 0.38 :emo_securing_rate 0.525 :emo_resolution 0.62
    :emo_selection_threshold 0.38 :emo_competence 0.523326962937
    :emo_sustaining_joy 0.049493311084 :emo_valence -0.3}
   {:base_age 2.0 :base_unexpectedness 0.173235157835 :emo_pleasure -0.024350124211
    :emo_activation 0.0 :emo_securing_rate 0.363235157835 :emo_resolution 1.0
    :emo_selection_threshold 0.0 :emo_competence 0.256192029191
    :emo_sustaining_joy -0.024350124211 :emo_valence 0.4}
   {:base_age 3.0 :base_unexpectedness 0.173235157835 :emo_pleasure 0.0
    :emo_activation 0.142857142857 :emo_securing_rate 0.593235157835
    :emo_resolution 0.857142857143 :emo_selection_threshold 0.142857142857
    :emo_competence 0.249792543336 :emo_sustaining_joy -0.014350124211
    :emo_valence 0.0}])

(deftest micropsi-formula-golden-parity
  (let [start (m/make-modulators {:base_age 0.0 :base_unexpectedness 0.1
                                  :emo_competence 0.5 :emo_sustaining_joy 0.0
                                  :base_number_of_active_motives 2.0})
        states (reduce (fn [[mods out] inputs]
                         (let [mods' (m/step mods inputs)]
                           [mods' (conj out mods')]))
                       [start []] golden-steps)
        after (second states)]
    (dotimes [i 3]
      (let [a (nth after i) g (nth golden i)]
        (doseq [k (keys g)]
          (is (approx (get a k) (get g k)) (str "step " i " " k))))))
  (let [start (m/make-modulators {:emo_competence 0.5})
        up (m/step start {:base_number_of_expected_events 6.0
                          :base_number_of_unexpected_events 1.0
                          :base_number_of_active_motives 1.0
                          :base_sum_importance_of_intentions 0.5
                          :base_sum_urgency_of_intentions 0.5
                          :base_urge_change 0.0})
        dn (m/step start {:base_number_of_expected_events 0.0
                          :base_number_of_unexpected_events 10.0
                          :base_urge_change -0.2
                          :base_number_of_active_motives 1.0
                          :base_competence_for_intention 0.6
                          :base_importance_of_intention 0.2
                          :base_urgency_of_intention 0.2})]
    (is (> (:emo_pleasure up) 0.0))
    (is (< (:emo_pleasure dn) 0.0))
    (is (> (:emo_competence up) 0.5))
    (is (< (:emo_competence dn) 0.5))
    (doseq [mods [up dn]]
      (doseq [k [:emo_activation :emo_resolution :emo_selection_threshold
                 :emo_securing_rate]]
        (is (<= 0.0 (get mods k) 1.0) (str k " " (get mods k))))
      (is (<= 0.01 (:emo_competence mods) 0.99)))))


(deftest activation-clamped-under-extreme-input
  (let [st (m/step (m/make-modulators {}) {:base_urge_change 1.0e6})]
    (is (<= 0.0 (double (:emo_activation st)) m/max-activation))
    (is (not (Double/isNaN (double (:emo_activation st)))))))
