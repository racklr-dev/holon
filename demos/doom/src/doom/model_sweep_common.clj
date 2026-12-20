(ns doom.model-sweep-common
  "Shared pre-registered variants and evaluation constants for the Doom
  model-size sweep."
  (:require [doom.learning-common :as lc]))

(def out-dir "results/model-size-sweep")
(def variants
  {:small
   {:model {:grid [1 1] :buckets 4 :active-bits 2
            :columns 16 :cells-per-column 1
            :sp-activation-level 0.25}}
   :medium
   {:model {}}
   :large
   {:model {:grid [4 4] :buckets 4 :active-bits 2
            :columns 32 :cells-per-column 1
            :sp-activation-level 0.25}}
   :xlarge
   {:model {:grid [4 4] :buckets 8 :active-bits 2
            :columns 64 :cells-per-column 2
            :sp-activation-level 0.1875}}
   :noskill
   {:model {:combine {:weights-high {:efe 0.7 :habitual 0.2 :arbiter 0.1
                                     :skill 0.0}
                      :weights-low {:efe 0.2 :habitual 0.5 :arbiter 0.3
                                    :skill 0.0}}}}
   :habit-major
   {:model {:combine {:weights-high {:efe 0.2 :habitual 0.5 :arbiter 0.3
                                     :skill 0.0}
                      :weights-low {:efe 0.2 :habitual 0.5 :arbiter 0.3
                                    :skill 0.0}}}}
   :flip
   {:model {:combine {:weights-high {:efe 0.2 :habitual 0.5 :arbiter 0.3
                                     :skill 0.0}
                      :weights-low {:efe 0.7 :habitual 0.2 :arbiter 0.1
                                    :skill 0.0}}}}
   :sharp
   {:model {:combine {:weights-high {:efe 0.7 :habitual 0.2 :arbiter 0.1
                                     :skill 0.0}
                      :weights-low {:efe 0.2 :habitual 0.5 :arbiter 0.3
                                    :skill 0.0}
                      :proposal-temperature {:habitual 0.25 :arbiter 0.5}}}}
   :noarb
   {:model {:combine {:weights-high {:efe 0.7 :habitual 0.3 :arbiter 0.0
                                     :skill 0.0}
                      :weights-low {:efe 0.2 :habitual 0.8 :arbiter 0.0
                                    :skill 0.0}}}}
   :soft
   {:model {:combine {:weights-high {:efe 0.7 :habitual 0.2 :arbiter 0.1
                                     :skill 0.0}
                      :weights-low {:efe 0.2 :habitual 0.5 :arbiter 0.3
                                    :skill 0.0}}
            :habitual-trace-cut :soft :habitual-trace-cut-decay 0.5}}
   :events
   {:model {:combine {:weights-high {:efe 0.7 :habitual 0.2 :arbiter 0.1
                                     :skill 0.0}
                      :weights-low {:efe 0.2 :habitual 0.5 :arbiter 0.3
                                    :skill 0.0}}
            :preferences
            {:event-utilities {:kill 5.0 :hit 1.0 :damage-taken -0.5
                               :health-pickup 1.0 :ammo-pickup 0.5
                               :shot -0.05 :enemy-sighted 0.1
                               :enemy-lost 0.0 :death -5.0}
             :need-shaping 0.25 :beta 1.0}}}
   :calm
   {:model {:combine {:weights-high {:efe 0.7 :habitual 0.2 :arbiter 0.1
                                     :skill 0.0}
                      :weights-low {:efe 0.2 :habitual 0.5 :arbiter 0.3
                                    :skill 0.0}}
            :arbiter-opts {:prior-var 0.005 :tau 0.5}}}})
(def variant-order [:small :medium :large :xlarge])
(def diagnosis-variant-order [:medium :noskill :habit-major])
(def diagnosis2-variant-order [:noskill :flip :sharp :noarb :soft :events :calm])
(def all-variant-order (vec (distinct (concat variant-order
                                              diagnosis-variant-order
                                              diagnosis2-variant-order))))
(def arm-kinds [:flat :hierarchy])
(def screening-seeds [1 2 3])
(def screening-episodes 24)
(def validation-seeds [1 2 3 4 5])
(def validation-episodes 60)
(def block-size lc/block-size)
(def frozen-path lc/frozen-path)
(def diag-opts lc/diag-opts)

(defn arm-label [variant kind]
  (str (name variant) "-" (name kind)))

(defn arm-specs []
  (vec (for [variant variant-order kind arm-kinds]
         {:variant variant :kind kind
          :label (arm-label variant kind)})))

(defn eval-opts [variant kind]
  (let [{:keys [model hierarchy apical-input-size]} (get variants variant)
        label (arm-label variant kind)]
    (when-not (contains? variants variant)
      (throw (ex-info "unknown model-size variant" {:variant variant})))
    (case kind
      :flat {:arm label :policy (keyword label)
             :hierarchy false :episode-reset? true
             :include-hierarchy? false :track-activity? true
             :model model}
      :hierarchy {:arm label :policy (keyword label)
                  :hierarchy (or hierarchy {}) :episode-reset? true
                  :include-hierarchy? true :goal-blocks? true
                  :track-activity? true :model model
                  :apical-input-size (or apical-input-size 16)}
      (throw (ex-info "unknown sweep arm kind" {:kind kind})))))
