(ns holon.agent.modulators
  "Port of MicroPsi2 DoernerianEmotionalModulators
  (micropsi_core/nodenet/stepoperators.py, MIT). State is a map with the
  source's base_* and emo_* keys; `step` takes per-cycle base inputs and
  returns the updated modulators after resetting the per-cycle event bases."
)

(set! *unchecked-math* true)

(def max-activation 4.0)
(def competence-decay-factor 0.1)
(def joy-decay-factor 0.01)

(defn gentle-sigmoid ^double [^double x]
  (* 2.0 (- (/ 1.0 (+ 1.0 (Math/exp (* -0.5 x)))) 0.5)))

(def defaults
  {:base_age 0.0
   :base_sum_importance_of_intentions 0.0
   :base_sum_urgency_of_intentions 0.0
   :base_competence_for_intention 0.0
   :base_importance_of_intention 0.0
   :base_urgency_of_intention 0.0
   :base_number_of_active_motives 0.0
   :base_number_of_expected_events 0.0
   :base_number_of_unexpected_events 0.0
   :base_urge_change 0.0
   :base_age_influence_on_competence 0.0
   :base_unexpectedness 0.0
   :base_sum_of_urges 0.0
   :emo_competence 0.5
   :emo_sustaining_joy 0.0
   :emo_pleasure 0.0
   :emo_activation 0.0
   :emo_securing_rate 0.0
   :emo_resolution 1.0
   :emo_selection_threshold 0.0
   :emo_valence 0.0})

(defn make-modulators
  "Modulator state with defaults; an optional map overrides initial values."
  ([] defaults)
  ([overrides] (merge defaults overrides)))

(defn step
  "One MicroPsi2 DoernerianEmotionalModulators cycle. `mods` is the current
  state and `inputs` supplies this cycle's base_* values (merged over mods).
  Returns the updated map with per-cycle event bases reset to zero."
  [mods inputs]
  (let [v (merge mods inputs)
        g (fn [k] (double (get v k 0.0)))
        base-sum-importance (g :base_sum_importance_of_intentions)
        base-sum-urgency (g :base_sum_urgency_of_intentions)
        base-competence-for-intention (g :base_competence_for_intention)
        base-importance-of-intention (g :base_importance_of_intention)
        base-urgency-of-intention (g :base_urgency_of_intention)
        base-number-active-motives (g :base_number_of_active_motives)
        base-number-unexpected (g :base_number_of_unexpected_events)
        base-number-expected (g :base_number_of_expected_events)
        base-urge-change (g :base_urge_change)
        base-age (inc (g :base_age))
        base-unexpectedness-prev (g :base_unexpectedness)
        base-sum-of-urges (g :base_sum_of_urges)
        competence-prev (g :emo_competence)
        sustaining-joy-prev (g :emo_sustaining_joy)
        activation (max 0.0 (min max-activation
                        (+ (/ (+ base-sum-importance base-sum-urgency)
                              (+ (* base-number-active-motives 2.0) 1.0))
                           base-urge-change)))
        unexpectedness (max 0.0
                            (min 1.0
                                 (+ base-unexpectedness-prev
                                    (gentle-sigmoid (/ (- base-number-unexpected
                                                          base-number-expected)
                                                       10.0)))))
        fear 0.0
        securing-rate (+ (- (- 1.0 base-competence-for-intention)
                            (* 0.5 base-urgency-of-intention
                               base-importance-of-intention))
                         fear unexpectedness)
        resolution (- 1.0 activation)
        selection-threshold activation
        pleasure-expectation (gentle-sigmoid (/ (- base-number-expected
                                                   base-number-unexpected)
                                                10.0))
        pleasure-satisfaction (gentle-sigmoid (* base-urge-change -3.0))
        pleasure (+ pleasure-expectation pleasure-satisfaction)
        valence (- 0.5 base-urge-change base-sum-of-urges)
        sustaining-joy
        (if (not= pleasure 0.0)
          (if (= (pos? pleasure) (pos? sustaining-joy-prev))
            (if (>= (Math/abs pleasure) (Math/abs sustaining-joy-prev))
              pleasure
              sustaining-joy-prev)
            pleasure)
          (if (< (Math/abs sustaining-joy-prev) joy-decay-factor)
            0.0
            (if (pos? sustaining-joy-prev)
              (- sustaining-joy-prev joy-decay-factor)
              (+ sustaining-joy-prev joy-decay-factor))))
        pleasurefactor (if (>= pleasure 0.0) 1.0 -1.0)
        divisorbaseline (if (>= pleasure 0.0) 1.0 2.0)
        youthful-exuberance-term 1.0
        competence (/ (+ competence-prev (* pleasure youthful-exuberance-term))
                      (+ divisorbaseline
                         (* pleasurefactor competence-prev competence-decay-factor)))
        competence (max 0.01 (min 0.99 competence))]
    (assoc v
           :base_age base-age
           :base_unexpectedness unexpectedness
           :base_number_of_expected_events 0.0
           :base_number_of_unexpected_events 0.0
           :base_urge_change 0.0
           :emo_pleasure pleasure
           :emo_activation activation
           :emo_securing_rate securing-rate
           :emo_resolution resolution
           :emo_selection_threshold selection-threshold
           :emo_competence competence
           :emo_sustaining_joy sustaining-joy
           :emo_valence valence)))
