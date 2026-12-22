(ns holon.agent.auxiliary
  "Optional auxiliary-module lifecycle adapters for the canonical runtime."
  (:require [holon.agent.arbiter :as arbiter]
            [holon.agent.attention :as attention]
            [holon.agent.credit :as credit]
            [holon.agent.curiosity :as curiosity]
            [holon.agent.habitual :as habitual]
            [holon.agent.inference-policy :as policy]
            [holon.agent.skill :as skill]))

(defn initial-state [config]
  (cond-> {}
    (contains? config :credit)
    (assoc :credit (credit/make-credit (:credit config)))
    (contains? config :curiosity)
    (assoc :curiosity (curiosity/make-curiosity (:curiosity config)))
    (contains? config :arbiter)
    (assoc :arbiter
           (let [opts (:arbiter config)
                 actions (long (or (:actions opts) 2))]
             (reduce arbiter/add-candidate
                     (arbiter/make-arbiter (dissoc opts :actions))
                     (range actions))))
    (contains? config :attention)
    (assoc :attention
           (attention/make-attention
            (get-in config [:attention :items] [])
            (dissoc (:attention config) :items)))
    (contains? config :skill)
    (assoc :skill
           (if (some? (:skill-state config))
             (:skill-state config)
             (hash-map :default
                       (skill/make-skill
                        (long (get-in config [:skill :width]))
                        (long (get-in config [:skill :actions]))
                        (dissoc (:skill config) :width :actions)))))))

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

(defn decision-proposals [state {:keys [phi actions] :as ctx}]
  (let [phi (vec (or phi []))
        actions (long (or actions 2))
        features (into {} (map (fn [a] [a phi]) (range actions)))
        [arbiter-state proposal]
        (when-let [arb (:arbiter state)]
          (habitual/arbiter-proposal arb features))
        normalized (when proposal
                     (policy/arbiter-term-proposal
                      proposal (or (:prior-var (:arbiter state)) 0.01)))
        cues (if-let [f (:skill-cues-fn ctx)] (f ctx) phi)
        skill-proposal (when-let [sk (get-in state [:skill :default])]
                         (when-let [prediction (skill/predict sk cues)]
                           (policy/skill-term-proposal
                            (update prediction :scores
                                    (fn [scores]
                                      (into {} (map-indexed vector scores)))))))]
    {:state (cond-> state
              arbiter-state (assoc :arbiter arbiter-state))
     :options (cond-> {}
                normalized (assoc :arbiter-proposal normalized)
                skill-proposal (assoc :skill-proposal skill-proposal))}))

(defn attend [state {:keys [reward drives outcome-goals precision surprise]}]
  (if-let [attn (:attention state)]
    (let [[attn' _]
          (attention/cycle
           attn {:reward (double reward)
                 :reward-focus-mode :current
                 :drives (or drives {})
                 :outcome-goals outcome-goals
                 :precision-salience? true
                 :precision (or precision {})
                 :surprise (or surprise {})})]
      (assoc state :attention attn'))
    state))

(defn observe-outcome [state {:keys [action reward cues terminal?]}]
  (let [reward (double reward)
        cues (vec (or cues []))]
    (cond-> state
      (:arbiter state)
      (update :arbiter arbiter/observe (long action) cues reward)
      (get-in state [:skill :default])
      (update-in [:skill :default]
                 (fn [sk]
                   (let [sk (skill/observe! sk cues (long action) reward)]
                     (if terminal? (skill/end-episode! sk) sk)))))))
