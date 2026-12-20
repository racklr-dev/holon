(ns doom.learning-common
  "Shared constants for the separate post-review-6 learning-r2 Doom
  evaluation."
  (:require [doom.hierarchy-eval-common :as common]))

(def flat-arm "sensorimotor-flat")
(def hierarchy-arm common/arm)
(def arms [flat-arm hierarchy-arm])
(def seeds common/seeds)
(def scenarios common/scenarios)
(def episodes common/episodes)
(def block-size common/block-size)
(def out-dir "results/learning-r2")
(def frozen-path common/frozen-path)
(def diag-opts
  {:block-size block-size
   :window (* 2 block-size)
   :min-episodes block-size
   :patience 1
   :capacity-window block-size
   :min-capacity-observations 2})
