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

(defn make-space
  "Build the Doom feature space. Optional :tm-cells overrides the temporal
  memory context block width for opt-in size sweeps (default 256 = 64x4);
  all other blocks are fixed."
  ([] (make-space {}))
  ([{:keys [tm-cells] :or {tm-cells doom.agent/tm-cells}}]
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
     {:id :tm :width tm-cells}])))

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

(defn bearing-bucket
  "Quantized target bearing bucket for TM context: 0 means missing/nil
  bearing; a present bearing b is clamped to [-1,1] and split into four equal
  bins [-1,-0.5), [-0.5,0), [0,0.5), [0.5,1], returned as 1..4."
  [b]
  (if (nil? b)
    0
    (let [x (Math/max -1.0 (Math/min 1.0 (double b)))
          bin (long (Math/floor (* 4.0 (/ (+ x 1.0) 2.0))))
          bin (max 0 (min 3 bin))]
      (inc bin))))

(defn context-sdr
  "Compact 64-column context SDR for the temporal memory.

  Column map:
    0..44   legacy item/scalar/event/phase bits folded modulo 45
    45..49  enemy bearing bucket (5 buckets: 0 missing, 1..4 bins)
    50..54  health bearing bucket
    55..59  ammo bearing bucket
    60..63  constant warm bits

  Target-bearing columns are disjoint from the folded legacy columns, so
  observations that differ only in a target bearing always produce distinct
  context SDRs. Output is sorted unique column indices in 0..63."
  ([obs] (context-sdr obs 64))
  ([obs columns]
   (let [columns (long (or columns 64))
         _ (when (< columns 64)
             (throw (ex-info "context-sdr requires at least 64 columns" {:columns columns})))
         legacy-span (long (Math/floor (* 45.0 (/ (double columns) 64.0))))
         legacy-span (max 1 legacy-span)
         bearing-base legacy-span
         const-base (- columns 4)
         ^booleans on (boolean-array columns)
         mark! (fn [i] (aset on (int (mod (long i) columns)) true))
         item-bits (mapcat (fn [[_ it]] (vec (:code it))) (:items obs {}))
         sc (:scalars obs {})
         evs (:events obs #{})
         phase (:phase obs :explore)
         tg (:targets obs {})
         phase-idx (max 0 (.indexOf ^java.util.List (vec phases) phase))]
     ;; legacy context bits folded into the legacy span
     (doseq [b item-bits] (mark! (mod (long b) legacy-span)))
     (mark! (mod (long (:health sc 100.0)) legacy-span))
     (mark! (mod (+ 16 (long (* 8.0 (double (:ammo-frac sc 1.0))))) legacy-span))
     (mark! (mod (+ 32 (long (:threat sc 0.0))) legacy-span))
     (mark! (mod (+ 40 phase-idx) legacy-span))
     (doseq [e evs]
       (mark! (mod (+ 48 (max 0 (.indexOf ^java.util.List (vec events) e))) legacy-span)))
     ;; target bearings: 5 buckets per bearing in disjoint columns
     (mark! (+ bearing-base (bearing-bucket (get tg :enemy-bearing))))
     (mark! (+ bearing-base 5 (bearing-bucket (get tg :health-bearing))))
     (mark! (+ bearing-base 10 (bearing-bucket (get tg :ammo-bearing))))
     ;; constant warm bits at the end of the context width
     (dotimes [i 4] (mark! (+ const-base i)))
     (loop [i 0 acc []]
       (if (< i columns)
         (recur (inc i) (if (aget on i) (conj acc i) acc))
         (long-array acc))))))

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
  "Feature function for the generic loop ([agent obs focus]; the loop's focus
  is accepted and Doom still restricts selection to items present in the
  current observation): focused items only when attention is on, all items
  otherwise, plus scalar and event/phase blocks and optional temporal-memory
  active cells as context bits. Optional `tm-state` atom lets callers inspect
  the adapter's TM state (telemetry only; nil preserves the default private
  state)."
  ([space tm?] (make-feature-fn space tm? nil))
  ([space tm? tm-state] (make-feature-fn space tm? tm-state {}))
  ([space tm? tm-state {:keys [tm-params* context-columns]
                        :or {tm-params* tm-params context-columns 64}}]
  (let [tm-state (or tm-state
                     (atom {:tm (tm/sequence-memory tm-params*)
                            :last-key nil
                            :cells []}))
        phi-cache (atom {:key nil :phi nil})]
    (fn [agent obs _focus]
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
                             (tm/sequence-memory tm-params*)
                             (:tm s))
                        m1 (tm/compute m0 (context-sdr obs context-columns) nil nil true)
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
            phi)))))))

(defn make-agent
  "Build a Holon loop agent with the Doom adapter feature space/actions and
  scenario needs/modulator/policy config. Options: :attention? (default
  true), :tm? (default true), :modulators override, :seed,
  :advantage-baseline {:window 101} (R1 opt-in), :advantage-scale
  {:rate 0.05 :inner-clip 3.0 :floor 1.0 :clip 5.0} (R3 opt-in),
  :reward-centering {:clip 3.0} (R2 opt-in), :critic map (merged into critic
  opts, e.g. {:lambda 0.8} C1 or {:visit-kappa 50} C2)."
  ([env scenario] (make-agent env scenario {}))
  ([env scenario {:keys [seed attention? tm? modulators
                         advantage-baseline advantage-scale reward-centering
                         critic extra-fn extra-width tm-state tm-size]
                  :or {attention? true tm? true extra-width 0}}]
   (let [tm-columns (long (or (:columns tm-size) (:column-count tm-params)))
         tm-cpc (long (or (:cells-per-column tm-size) (:cells-per-column tm-params)))
         tm-cfg (if tm-size
                  (assoc tm-params :column-count tm-columns :cells-per-column tm-cpc)
                  tm-params)
         tm-cell-count (* tm-columns tm-cpc)
         space (if tm-size (make-space {:tm-cells tm-cell-count}) (make-space))
         groups (actions/make-groups (:action-groups scenario))
         seed (or seed (:seed scenario) 42)
         attn-opts (when attention?
                     (merge {:budget 8 :fund 12.0 :sti 0.2
                             :rent-rate 0.02 :wage-rate 0.2
                             :lti-floor 0.0}
                            (:attention scenario)))
         credit-opts (cond-> (merge {:w-drive 1.0 :w-env 1.0 :w-feedback 1.0
                                     :scale-rate 0.05 :scale-floor 1.0}
                                    (:credit scenario))
                       reward-centering (assoc :reward-centering reward-centering))
         policy-opts (cond-> (merge {:eta 0.08 :lambda 0.8 :gamma 0.95 :tau 1.0}
                                    (:policy scenario))
                       advantage-baseline (assoc :advantage-baseline advantage-baseline)
                       advantage-scale (assoc :advantage-scale advantage-scale))
         critic-opts (merge {:alpha 0.1 :gamma 0.95}
                            (:critic scenario) critic)
         tm-state (or tm-state
                      (atom {:tm (tm/sequence-memory tm-cfg)
                             :last-key nil
                             :cells []}))
         base-ffn (make-feature-fn space tm? tm-state
                                   {:tm-params* tm-cfg
                                    :context-columns tm-columns})
         full-ffn (if extra-fn
                    (fn [agent obs focus]
                      (let [base (base-ffn agent obs focus)
                            extra (extra-fn agent obs)]
                        (long-array (vec (sort (distinct (concat (vec base)
                                                                 (map #(+ (:n space) (long %)) extra))))))))
                    base-ffn)
         width (+ (:n space) (long (or extra-width 0)))
         agent (loop/make-agent
                env
                (cond-> {:groups groups
                         :n-inputs width
                         :needs (vec (:needs scenario))
                         :goal-exponent (double (or (:goal-exponent scenario) 2.0))
                         :policy policy-opts
                         :critic critic-opts
                         :credit credit-opts
                         :attention attn-opts
                         :modulators modulators
                         :feature-fn full-ffn
                         :seed seed}
                  advantage-baseline
                  (assoc :advantage-baseline advantage-baseline)))]
     {:agent agent :space space :groups groups :scenario scenario
      :tm-state tm-state})))

(defn feature-vector
  "Policy feature vector for an observation without attention/TM context
  (used by the linear Q(lambda) baseline on the same encoded information)."
  [space obs]
  (encode-observation space (vals (:items obs {})) obs []))
