(ns holon.agent.auxiliary
  "Optional auxiliary-module lifecycle adapters for the canonical runtime."
  (:require [holon.agent.credit :as credit]
            [holon.agent.curiosity :as curiosity]))

(defn initial-state [config]
  (cond-> {}
    (contains? config :credit)
    (assoc :credit (credit/make-credit (:credit config)))
    (contains? config :curiosity)
    (assoc :curiosity (curiosity/make-curiosity (:curiosity config)))))

(defn compose-credit [state {:keys [observation-key env-reward drive-reduction
                                   feedback drive uncertainty prediction-error]
                             :or {env-reward 0.0 drive-reduction 0.0}}]
  (let [curiosity-state (:curiosity state)
        curiosity-state (when curiosity-state
                          (-> curiosity-state
                              (curiosity/observe-count observation-key)
                              (curiosity/observe-prediction-error
                               observation-key
                               (Math/abs (double (or prediction-error uncertainty 0.0))))))
        bonus (when curiosity-state
                (curiosity/intrinsic-bonus
                 curiosity-state observation-key
                 {:drive (double (or drive 0.0))
                  :uncertainty (double (or uncertainty 0.0))}))
        signals {:env-reward (double env-reward)
                 :drive-reduction (double drive-reduction)
                 :feedback (double (or feedback 0.0))
                 :curiosity (double (or bonus 0.0))}
        credit-state (:credit state)
        [credit-state reward] (if credit-state
                                (credit/compose credit-state signals)
                                [nil (+ (double env-reward)
                                        (double drive-reduction))])]
    [(cond-> state
       credit-state (assoc :credit credit-state)
       curiosity-state (assoc :curiosity curiosity-state))
     (double reward)]))
