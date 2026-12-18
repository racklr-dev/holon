(ns doom.agent
  "Doom adapter -> generic Holon agent: feature space (item SDR block plus
  scalar/event blocks through holon.agent.features), needs, action groups,
  attention and loop configuration. No engine changes; everything here is
  adapter policy/data."
  (:require [doom.actions :as actions]
            [holon.agent.attention :as attention]
            [holon.agent.features :as features]
            [holon.agent.goals :as goals]
            [holon.agent.loop :as loop]
            [holon.columns.temporal-memory :as tm]))

(def events
  [:episode-start :damage-taken :health-pickup :ammo-pickup :shot
   :enemy-sighted :enemy-lost :kill :death :episode-end])

(def phases [:combat :explore :retreat])

(def tm-params
  "Temporal-memory parameters for the Doom adapter context features."
  {:column-count 64 :cells-per-column 4 :min-threshold 4
   :activation-threshold 4 :reduced-basal-threshold 4 :sample-size 10
   :initial-permanence 0.21 :connected-permanence 0.5
   :permanence-increment 0.1 :permanence-decrement 0.1 :seed 42})

(def tm-cells 256)

(defn make-space []
  (features/make-space
   [{:id :items :width 256}
    {:id :health :kind :scalar :scalar {:min 0.0 :max 100.0 :w 5 :buckets 8}}
    {:id :ammo :kind :scalar :scalar {:min 0.0 :max 1.5 :w 5 :buckets 6}}
    {:id :threat :kind :scalar :scalar {:min 0.0 :max 4.0 :w 4 :buckets 5}}
    {:id :enemy-prox :kind :scalar :scalar {:min 0.0 :max 1.0 :w 4 :buckets 4}}
    {:id :enemy-bearing :kind :scalar :scalar {:min -1.0 :max 1.0 :w 2 :buckets 21}}
    {:id :health-bearing :kind :scalar :scalar {:min -1.0 :max 1.0 :w 2 :buckets 11}}
    {:id :ammo-bearing :kind :scalar :scalar {:min -1.0 :max 1.0 :w 2 :buckets 11}}
    {:id :events :width 32}
    {:id :tm :width tm-cells}]))

(defn- event-bits [obs]
  (let [evs (:events obs #{})
        phase (:phase obs :explore)
        eb (keep-indexed (fn [i e] (when (contains? evs e) i)) events)
        pbit (+ 16 (max 0 (.indexOf ^java.util.List (vec phases) phase)))]
    (vec (sort (distinct (concat eb [pbit]))))))

(defn encode-observation
  "Encode selected item entries plus scalar/event/TM-context blocks into the
  sparse feature vector for the policy."
  ([space selected-items obs] (encode-observation space selected-items obs []))
  ([space selected-items obs tm-active-cells]
   (let [sc (:scalars obs {})
         tg (:targets obs {})
         item-bits (mapcat #(vec (:code %)) selected-items)
         bearing (fn [k] (double (or (get tg k) 0.0)))
         base (features/union
               [(features/encode-bits space :items item-bits)
                (features/encode-scalar space :health (double (:health sc 100.0)))
                (features/encode-scalar space :ammo (double (:ammo-frac sc 1.0)))
                (features/encode-scalar space :threat (double (:threat sc 0.0)))
                (features/encode-scalar space :enemy-prox (double (:enemy-prox sc 0.0)))
                (features/encode-scalar space :enemy-bearing (bearing :enemy-bearing))
                (features/encode-scalar space :health-bearing (bearing :health-bearing))
                (features/encode-scalar space :ammo-bearing (bearing :ammo-bearing))
                (features/encode-bits space :events (event-bits obs))])]
     (if (seq tm-active-cells)
       (features/union [base (features/encode-bits space :tm tm-active-cells)])
       base))))

(defn- context-sdr
  "Compact context SDR (column indices) from the observation's item codes,
  scalar buckets, events and phase for the temporal memory."
  [obs]
  (let [item-bits (mapcat (fn [[_ it]] (vec (:code it))) (:items obs {}))
        sc (:scalars obs {})
        evs (:events obs #{})
        phase (:phase obs :explore)
        bits (concat
              (map #(mod (long %) 64) item-bits)
              [(mod (long (:health sc 100.0)) 64)
               (mod (+ 16 (long (* 8.0 (double (:ammo-frac sc 1.0))))) 64)
               (mod (+ 32 (long (:threat sc 0.0))) 64)
               (mod (+ 40 (max 0 (.indexOf ^java.util.List (vec phases) phase))) 64)]
              (map (fn [e]
                     (mod (+ 48 (max 0 (.indexOf ^java.util.List (vec events) e))) 64))
                   evs)
              [0 1 2 3])]
    (long-array (vec (sort (distinct (take 64 (map long bits))))))))

(defn present-focus
  "Attention focus restricted to items actually present in the current
  observation, ranked by STI + goal bias and capped at the attention budget.
  Stale tracked items still hold STI currency but must not consume feature
  slots for items that are no longer on screen."
  [attn items drives]
  (let [bias (attention/goal-bias attn drives)
        budget (long (or (:budget attn) 0))
        ranked (sort-by (fn [[id _]]
                          [(- (+ (double (or (get-in attn [:items id :sti]) 0.0))
                                 (double (get bias id 0.0))))
                           (str id)])
                        items)
        ids (mapv first ranked)]
    (if (pos? budget)
      (vec (take budget ids))
      ids)))

(defn make-feature-fn
  "Feature function for the generic loop: focused items only when attention
  is on, all items otherwise, plus scalar and event/phase blocks and optional
  temporal-memory active cells as context bits."
  [space tm?]
  (let [tm-state (atom {:tm (tm/sequence-memory tm-params)
                       :last-key nil
                       :cells []})
        phi-cache (atom {:key nil :phi nil})]
    (fn [agent obs]
      (let [attn (:attention agent)
            items (:items obs {})
            selected-ids
            (if attn
              (let [needs (:needs agent)
                    vals (merge (:values agent) (:need-values obs {}))
                    drives (if (seq needs) (goals/drives needs vals) {})
                    present (present-focus attn items drives)]
                (if (seq present)
                  present
                  (keys items)))
              (keys items))
            selected (keep #(get items %) selected-ids)
            ;; The loop calls the feature fn twice with the same next-state
            ;; observation (bootstrap phi2, then the next action); cache the
            ;; encoded vector by tic/selection so the second call is free.
            tkey [(or (:tics obs)
                      (hash [(:scalars obs) (:events obs) (:targets obs)]))
                  (:done-reason obs)
                  (contains? (:events obs #{}) :episode-start)]
            cells
            (when tm?
              (let [s @tm-state]
                (if (or (nil? (:last-key s)) (not= tkey (:last-key s)))
                  (let [m0 (if (contains? (:events obs #{}) :episode-start)
                             (tm/sequence-memory tm-params)
                             (:tm s))
                        m1 (tm/compute m0 (context-sdr obs) nil nil true)
                        s' {:tm m1 :last-key tkey
                            :cells (vec (tm/get-active-cells m1))}]
                    (reset! tm-state s')
                    (:cells s'))
                  (:cells s))))
            pkey [tkey (vec (sort selected-ids))]
            cached @phi-cache]
        (if (and (= pkey (:key cached)) (some? (:phi cached)))
          (:phi cached)
          (let [phi (encode-observation space selected obs cells)]
            (reset! phi-cache {:key pkey :phi phi})
            phi))))))

(defn make-agent
  "Build a Holon loop agent with the Doom adapter feature space/actions and
  scenario needs/modulator/policy config. Options: :attention? (default
  true), :tm? (default true), :modulators override, :seed."
  ([env scenario] (make-agent env scenario {}))
  ([env scenario {:keys [seed attention? tm? modulators]
                  :or {attention? true tm? true}}]
   (let [space (make-space)
         groups (actions/make-groups (:action-groups scenario))
         seed (or seed (:seed scenario) 42)
         attn-opts (when attention?
                     (merge {:budget 8 :fund 12.0 :sti 0.2
                             :rent-rate 0.02 :wage-rate 0.2
                             :lti-floor 0.0}
                            (:attention scenario)))
         agent (loop/make-agent
                env
                {:groups groups
                 :n-inputs (:n space)
                 :needs (vec (:needs scenario))
                 :goal-exponent (double (or (:goal-exponent scenario) 2.0))
                 :policy (merge {:eta 0.08 :lambda 0.8 :gamma 0.95 :tau 1.0}
                                (:policy scenario))
                 :critic (merge {:alpha 0.1 :gamma 0.95} (:critic scenario))
                 :credit (merge {:w-drive 1.0 :w-env 1.0 :w-feedback 1.0
                                 :scale-rate 0.05 :scale-floor 1.0}
                                (:credit scenario))
                 :attention attn-opts
                 :modulators modulators
                 :feature-fn (make-feature-fn space tm?)
                 :seed seed})]
     {:agent agent :space space :groups groups :scenario scenario})))

(defn feature-vector
  "Policy feature vector for an observation without attention/TM context
  (used by the linear Q(lambda) baseline on the same encoded information)."
  [space obs]
  (encode-observation space (vals (:items obs {})) obs []))
