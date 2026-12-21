(ns holon.bench.hierarchical-inference-scenarios
  "Deterministic pure-Jolt Doom-shaped and wide multi-room task definitions
  and runtime options for the Stage 4 hierarchical inference-mode benchmark."
  (:require [holon.bench.hierarchical-inference-engine :as engine]))

(set! *unchecked-math* true)

(defn lcg [seed step salt]
  (mod (+ (* 1103515245 (long seed)) (* 12345 (long step))
          (* 7919 (long salt)) 12345)
       2147483647))

(defn- unit-rand [seed step salt]
  (/ (double (lcg seed step salt)) 2147483647.0))

(defn- frame-for [idx]
  (vec (for [i (range 16)]
         (if (or (= (mod i 4) idx) (= (mod (quot i 4) 4) idx)) 0.9 0.1))))

(defn scenario-needs [kind]
  (case kind
    :basic [{:id :aim :setpoint 0.0 :range [0.0 0.12] :weight 4.0
             :exponent 1.0 :floor nil}
            {:id :threat :setpoint 0.0 :range [0.0 0.0] :weight 1.0
             :exponent 1.0 :floor nil}]
    :health_gathering [{:id :health :setpoint 100.0 :range [70.0 100.0]
                        :weight 0.001 :exponent 2.0 :floor nil}]
    :defend_the_center [{:id :health :setpoint 100.0 :range [70.0 100.0]
                         :weight 0.002 :exponent 2.0 :floor nil}
                        {:id :aim :setpoint 0.0 :range [0.0 0.12]
                         :weight 4.0 :exponent 1.0 :floor nil}]
    :wide_multiroom [{:id :energy :setpoint 1.0 :range [0.5 1.0]
                      :weight 0.05 :exponent 1.0 :floor 0.1}]
    :multi_room_sparse [{:id :energy :setpoint 1.0 :range [0.5 1.0]
                         :weight 0.05 :exponent 1.0 :floor 0.1}]))

(defn scenario-states [kind]
  (case kind
    :basic [:explore :combat]
    :health_gathering [:far :near :pickup]
    :defend_the_center [:left :center :right]
    :wide_multiroom [0 1 2 3 4 5]
    :multi_room_sparse [0 1 2 3]))

(defn- scenario-groups [kind]
  (case kind
    (:basic :defend_the_center)
    [{:id :turn :actions [:left :still :right]}
     {:id :fire :actions [:off :on]}]
    :health_gathering
    [{:id :turn :actions [:left :still :right]}
     {:id :move :actions [:still :forward]}]
    :wide_multiroom
    [{:id :move :actions [:back :stay :forward]}]
    :multi_room_sparse
    [{:id :move :actions [:back :stay :forward]}]))

(defn action-count [kind]
  (reduce * (map #(count (:actions %)) (scenario-groups kind))))

(defn max-steps [kind]
  (case kind :basic 10 :health_gathering 10 :defend_the_center 12
    :wide_multiroom 12 :multi_room_sparse 14))

(defn initial-state [kind seed ep]
  (case kind
    :basic {:state-id :combat :bearing (dec (mod (+ (long seed) (long ep)) 3))
            :enemy-alive? true :episode-reached? false :step 0}
    :health_gathering {:state-id :far :dist 2 :health 92.0
                       :episode-reached? false :step 0}
    :defend_the_center {:state-id :center
                        :bearing (dec (mod (+ (long seed) (long ep)) 3))
                        :health 100.0 :episode-reached? false :step 0}
    :wide_multiroom {:state-id (mod (long seed) 2)
                     :episode-reached? false :step 0}
    :multi_room_sparse {:state-id (mod (long seed) 2)
                        :episode-reached? false :step 0}))

(defn- state-index [kind state]
  (let [ids (scenario-states kind)]
    (or (.indexOf ^java.util.List (vec ids) (:state-id state)) 0)))

(defn- need-values [kind state]
  (case kind
    :basic {:aim (Math/abs (double (:bearing state 0)))
            :threat (if (:enemy-alive? state) 1.0 0.0)}
    :health_gathering {:health (double (:health state 92.0))}
    :defend_the_center {:health (double (:health state 100.0))
                        :aim (Math/abs (double (:bearing state 0)))}
    :wide_multiroom {:energy (/ (double (:state-id state 0)) 5.0)}
    :multi_room_sparse {:energy (/ (double (:state-id state 0)) 3.0)}))

(defn- observe-spec [kind env seed]
  (let [state (if (:episode-start? env)
                (initial-state kind seed (long (:episode env 0)))
                (:state env))]
    {:inputs {:frame (frame-for (state-index kind state))}
     :need-values (need-values kind state)
     :needs (need-values kind state)
     :state-id (:state-id state)
     :decision-state (state-index kind state)
     :channels {:reward (max 0.0 (double (:last-reward env 0.0))) :seen 1}
     :attention {:focus []}}))

(defn- step-result [m]
  {:next (:next m) :reward (:reward m) :terminal? (:terminal? m)
   :events (:events m) :reached? (:reached? m)
   :damage (double (or (:damage m) 0.0)) :shock? (boolean (:shock? m))
   :state-id (:state-id m)})

(defn- drift-bearing [b1 seed step salt]
  (if (< (unit-rand seed step salt) 0.5)
    (max -1 (min 1 (dec (long b1))))
    (max -1 (min 1 (inc (long b1))))))

(defn- basic-hit? [state fire]
  (and fire (= 0 (long (:bearing state 0))) (:enemy-alive? state)))

(defn- basic-next [state action seed step]
  (let [turn (dec (quot (long action) 2))
        fire (odd? (long action))
        hit? (basic-hit? state fire)
        b1 (max -1 (min 1 (+ (long (:bearing state 0)) turn)))
        b2 (if (and (:enemy-alive? state) (not hit?)
                    (< (unit-rand seed step 3) 0.25))
             (drift-bearing b1 seed step 4) b1)
        reached? (or (:episode-reached? state) hit?)]
    {:b2 b2 :hit? hit? :reached? reached? :fire fire}))

(defn- basic-step [state action seed step]
  (let [{:keys [b2 hit? reached? fire]} (basic-next state action seed step)
        nxt {:state-id (if hit? :explore :combat) :bearing b2
             :enemy-alive? (and (:enemy-alive? state) (not hit?))
             :episode-reached? reached? :step (inc (long step))}
        reward (cond hit? 1.0 fire -0.1 :else -0.02)]
    (step-result {:next nxt :state-id (:state-id state) :reward reward
                  :terminal? false :reached? reached?
                  :events (if hit? [:goal] [])})))

(defn- health-step [state action seed step]
  (let [forward? (odd? (long action))
        d0 (long (:dist state 2))
        d1 (if forward? (max 0 (dec d0)) (min 2 d0))
        pickup? (and forward? (zero? d1))
        health1 (max 0.0 (min 100.0 (+ (double (:health state 92.0))
                                      (if pickup? 25.0 -2.0))))
        sid (cond pickup? :pickup (<= d1 1) :near :else :far)
        reached? (or (:episode-reached? state) pickup?)
        nxt {:state-id sid :dist (if pickup? 2 d1) :health health1
             :episode-reached? reached? :step (inc (long step))}
        reward (if pickup? 1.0 -0.02)]
    (step-result {:next nxt :state-id (:state-id state) :reward reward
                  :terminal? false :reached? reached?
                  :events (if pickup? [:goal] [])})))

(defn- defend-hit? [state fire]
  (and fire (= 0 (long (:bearing state 0)))))

(defn- defend-next [state action seed step]
  (let [turn (dec (quot (long action) 2))
        fire (odd? (long action))
        hit? (defend-hit? state fire)
        b1 (max -1 (min 1 (+ (long (:bearing state 0)) turn)))
        b2 (max -1 (min 1 (+ b1 (if (< (unit-rand seed step 5) 0.5) -1 1))))
        hurt? (and (not hit?) (< (unit-rand seed step 6) 0.2))
        health1 (max 0.0 (- (double (:health state 100.0))
                            (if hurt? 15.0 0.0)))
        reward (cond hit? 1.0 hurt? -0.3 :else -0.01)]
    {:b2 b2 :hit? hit? :hurt? hurt? :health1 health1 :reward reward}))

(defn- defend-step [state action seed step]
  (let [{:keys [b2 hit? hurt? health1 reward]}
        (defend-next state action seed step)
        reached? (or (:episode-reached? state) (>= reward 0.5))
        sid (case (max -1 (min 1 b2)) -1 :left 0 :center 1 :right)
        nxt {:state-id sid :bearing b2 :health health1
             :episode-reached? reached? :step (inc (long step))}]
    (step-result {:next nxt :state-id (:state-id state) :reward reward
                  :terminal? (<= health1 0.0) :reached? reached?
                  :events (if hit? [:goal] [])
                  :damage (if hurt? 1.0 0.0) :shock? hurt?})))

(defn- room-goal? [max-room s0 s1]
  (and (= s1 (long max-room)) (not= s0 (long max-room))))

(defn- room-next-index [s0 action max-room]
  (case (long action) 0 (max 0 (dec s0)) 1 s0
    2 (min (long max-room) (inc s0))))

(defn- sparse-sticky? [s0 action seed step]
  (and (= s0 1) (= (long action) 2) (< (unit-rand seed step 7) 0.5)))

(defn- room-step
  [{:keys [state action seed step sticky? max-room]}]
  (let [s0 (long (:state-id state 0))
        sticky2? (and sticky? (sparse-sticky? s0 action seed step))
        s1 (if sticky2? s0 (room-next-index s0 action max-room))
        goal? (room-goal? max-room s0 s1)
        reached? (or (:episode-reached? state) goal?)
        nxt {:state-id s1 :episode-reached? reached? :step (inc (long step))}
        reward (if goal? 1.0 -0.02)]
    (step-result {:next nxt :state-id s0 :reward reward
                  :terminal? goal? :reached? reached?
                  :events (if goal? [:goal] [])})))

(defn- wide-step [state action seed step]
  (room-step {:state state :action action :seed seed :step step
              :sticky? false :max-room 5}))

(defn- sparse-step [state action seed step]
  (room-step {:state state :action action :seed seed :step step
              :sticky? true :max-room 3}))

(def ^:private step-fns
  {:basic basic-step :health_gathering health-step
   :defend_the_center defend-step :wide_multiroom wide-step
   :multi_room_sparse sparse-step})

(defn- env-next [{:keys [kind env res step seed]}]
  (let [terminal? (or (:terminal? res) (>= (inc step) (max-steps kind)))
        raw (+ (double (:episode-raw-reward env 0.0))
               (double (:reward res 0.0)))
        ep1 (inc (long (:episode env 0)))]
    (if terminal?
      {:episode-start? true :episode ep1
       :state (initial-state kind seed ep1)
       :episode-reached? false :last-reward (:reward res)
       :episode-raw-reward raw :episode-success? (:reached? res)}
      (assoc env :episode-start? false :state (:next res)
             :last-reward (:reward res)
             :episode-reached? (:reached? res)
             :episode-raw-reward raw))))

(defn- env-transition [state res action]
  {:action action :state (:state-id state)
   :next-state (:state-id (:next res))
   :state-id (:state-id state) :next-state-id (:state-id (:next res))
   :outcome (if (seq (:events res)) 1 0)
   :reward (double (:reward res 0.0))})

(defn- env-step [{:keys [kind env action-ctx seed]}]
  (let [state (:state env)
        step (long (or (:step state) 0))
        action (long (:action action-ctx 0))
        res ((get step-fns kind) state action seed step)
        terminal? (or (:terminal? res) (>= (inc step) (max-steps kind)))
        env' (env-next {:kind kind :env env :res res :step step :seed seed})]
    {:env env' :reward (double (:reward res 0.0)) :terminal? terminal?
     :need-values (need-values kind (:next res))
     :need-deltas {}
     :drive-reduction (if (pos? (double (:reward res 0.0))) 0.2 -0.01)
     :feedback 0.0 :events (set (:events res))
     :damage (double (:damage res 0.0)) :shock? (boolean (:shock? res))
     :transition (env-transition state res action)}))

(defn- env-spec [kind seed]
  {:initial {:episode-start? true :episode 0
             :state (initial-state kind seed 0)
             :episode-reached? false :last-reward 0.0
             :episode-raw-reward 0.0}
   :observe (fn [env] (observe-spec kind env seed))
   :step (fn [env action-ctx]
           (env-step {:kind kind :env env :action-ctx action-ctx :seed seed}))})

(defn- make-adapter []
  {:id :frame
   :adapter (engine/call :visual-adapter
                         {:width 4 :height 4 :grid [2 2] :buckets 4
                          :active-bits 2 :event-threshold 1.0})})

(defn- observe-steps [frame]
  (second (engine/call :pipeline-observe
                       (engine/call :make-pipeline [(make-adapter)])
                       {:frame frame})))

(defn- feature-space []
  (let [obs (observe-steps (frame-for 0))
        sm-obs (engine/call :encode-observation obs {})]
    (engine/call :make-space
                 (engine/call :observation->feature-blocks (:sensory sm-obs)))))

(defn- columns-for [space idx]
  (let [obs (observe-steps (frame-for idx))
        sm-obs (engine/call :encode-observation obs {})]
    (engine/call :observation->features (:sensory sm-obs) space)))

(defn- action-space [kind]
  (engine/call :action-space
               (mapv (fn [g] {:id (:id g) :actions (count (:actions g))})
                     (scenario-groups kind))))

(defn- descriptor [needs]
  (engine/call :feature-space-descriptor
               (vec (concat [{:id :htm :width 16 :modality :htm}
                             {:id :region :width 8 :modality :region}]
                            (engine/call :drive-block-descriptors needs)))))

(defn- wide-trans [a s sp]
  (cond
    (and (= a 2) (= sp (min 5 (inc s)))) 10.0
    (and (= a 0) (= sp (max 0 (dec s)))) 10.0
    (and (= a 1) (= sp s)) 10.0
    :else 0.0))

(defn- health-trans [a s sp]
  (if (or (and (odd? a) (= sp (max 0 (dec s))))
          (and (even? a) (= sp s))) 10.0 0.0))

(defn- flat-trans [a s sp]
  (if (and (odd? a) (= sp s)) 10.0 0.0))

(def ^:private trans-fns
  {:wide_multiroom wide-trans :health_gathering health-trans
   :basic flat-trans :defend_the_center flat-trans
   :multi_room_sparse wide-trans})

(defn- transition-model [kind states actions]
  (let [S (count states)
        A (long actions)
        tf (get trans-fns kind)
        trans (vec (for [a (range A) s (range S) sp (range S)]
                     (tf a s sp)))
        outcomes (vec (for [a (range A) s (range S) o (range 2)]
                        (if (and (odd? a) (zero? o)) 10.0 0.0)))]
    (assoc (engine/call :make-action-model
                        {:actions A :states S :outcomes 2 :prior 0.2
                         :forget 0.99})
           :transition-counts trans :outcome-counts outcomes
           :observations (* 40 (max 1 A)))))

(defn- initial-regions [{:keys [kind space states actions seed]}]
  (let [cnt {:channel-id :reward :type :count :K 1
             :prior {:alpha 1.0 :beta 1.0} :support-bins [{:lo 0 :hi :inf}]}
        bin {:channel-id :seen :type :binary :K 2
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:outcome 0} {:outcome 1}]}
        reg (engine/call :make-state
                         {:seed seed
                          :initial-columns
                          [{:id :col:0 :atom :frame-a
                            :slice (vec (columns-for space 0))}
                           {:id :col:1 :atom :frame-b
                            :slice (vec (columns-for space 1))}]
                          :initial-regions
                          [{:id :region:0 :members [:col:0 :col:1]
                            :channels {:reward cnt :seen bin}}]
                          :action-model {:actions actions :states (count states)
                                         :outcomes 2 :prior 0.2 :forget 0.99}})]
    (assoc reg :action-model (transition-model kind states actions))))

(defn- initial-htm [as seed]
  (let [ks [:column-count :cells-per-column :min-threshold
            :activation-threshold :reduced-basal-threshold :sample-size
            :initial-permanence :connected-permanence
            :permanence-increment :permanence-decrement
            :basal-predicted-segment-decrement :apical-input-size]
        vs [16 1 4 4 4 4 0.5 0.6 0.1 0.02 0.05 0]]
    (engine/call :sequence-memory
                 (merge (zipmap ks vs)
                        {:action-input-size (:n as)
                         :seed (+ 42 (long seed))}))))

(defn- initial-sp [space]
  (engine/call :make-sp
               {:column-dimensions [16] :input-size (:n space)
                :activation-level 0.25 :ff-potential-radius 1.0
                :ff-init-frac 0.5 :proximal {:stimulus-threshold 2
                                             :learn-threshold 2}}))

(defn- initial-scope [actions]
  (engine/call :make-scope-runtime
               {:n 16 :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
               {:channels 1 :decays [0.5 0.93] :forget 0.98
                :level-discount 0.95 :prior-weight 1.0
                :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                        :parent-same 0.05 :parent-cross 0.002
                        :neighbor-same 0.08 :neighbor-cross 0.001}
                :scale-split [0.6 0.4] :max-branching 0.95
                :action-count actions :action-forget 0.9
                :action-prior-weight 1.0}))

(defn- initial-arbiter [desc actions seed]
  (reduce (fn [arb a] (engine/call :add-candidate arb a))
          (engine/call :make-arbiter
                       {:feature-width (:n desc) :prior-var 0.04
                        :sigma2 0.02 :forget 0.99 :explore :greedy
                        :tau 1.0 :seed (+ 1000 (long seed))})
          (range actions)))

(defn- initial-actor [desc actions]
  {:habitual (engine/call :make-habitual
                          {:actions actions :n-inputs (:n desc)
                           :alpha 0.2 :eta 0.2 :gamma 0.9 :lambda 0.9
                           :epsilon 0.0})
   :attention (engine/call :make-attention
                           [:htm :region :action :drive :reward]
                           {:budget 6 :fund 12.0 :sti 0.2 :rent-rate 0.02
                            :wage-rate 0.2 :lti-floor 0.0})
   :credit (engine/call :make-credit
                        {:w-drive 1.0 :w-env 1.0 :w-feedback 1.0
                         :scale-rate 0.05 :scale-floor 1.0})})

(defn- initial-defs [{:keys [kind space as desc seed]}]
  (let [states (scenario-states kind)
        actions (long (engine/call :joint-action-count as))
        head (engine/call :make-head
                          {:option-values (vec (repeat actions 0.0))})]
    (merge
     {:htm (initial-htm as seed)
      :spatial-pooler (initial-sp space)
      :scope (initial-scope actions)
      :regions (initial-regions {:kind kind :space space :states states
                                 :actions actions :seed seed})
      :decision {:head head :selection nil :efe nil :action nil}
      :arbiter (initial-arbiter desc actions seed)}
     (initial-actor desc actions))))

(defn- prebuilt-registry [kind]
  (reduce (fn [r sid] (first (engine/call :ensure-state r sid)))
          (engine/call :make-state-registry
                       {:max-active (count (scenario-states kind))})
          (scenario-states kind)))

(defn- hierarchy-config []
  {:enabled? true :max-levels 2 :max-basins 4 :min-basin-size 1
   :min-clusters 2 :max-clusters 2 :min-timescale-separation 1.0
   :min-dwell-ratio 0.3 :max-boundary-flux 0.8 :min-edge-count 1.0
   :consolidation-interval 4 :min-evidence-observations 2
   :partition-hysteresis {:cadences 1 :min-overlap 0.5}
   :level-horizon 2 :option-exploration-weight 1.0})

(defn- grounding-config [kind]
  (let [needs (scenario-needs kind)]
    {:max-active (count (scenario-states kind)) :threshold 0.05
     :outcome-schema (engine/call :make-outcome-schema [] [:goal :hit])
     :registry (prebuilt-registry kind)
     :state-fn (fn [ctx] (get-in ctx [:env-observation :state-id]))
     :next-state-fn (fn [ctx]
                      (get-in ctx [:env-result :env :state :state-id]))
     :needs needs}))

(defn- base-config [kind needs]
  {:learn? true :needs needs :preferences [0.0 2.0]
   :efe-opts {:horizon 2 :gamma 0.9 :costs [0.0 0.0] :beam-width 4}
   :combine {:planning-uncertainty-threshold 0.35}
   :skill {:width 8 :actions (long (action-count kind))
           :mode :event :horizon 1 :epsilon 0.0
           :outcomes (into {} (for [n needs] [(:id n) {}]))}
   :agenda {:max-entries 8 :floor 0.01 :decay-rate 0.02 :aging-rate 0.01
            :aging-cap 2.0 :hysteresis 0.1 :cooldown 2 :ttl 500}
   :grounding (dissoc (grounding-config kind) :needs)
   :hierarchy (hierarchy-config)
   :scope-observation-fn
   (fn [ctx] (double-array [(max 0.0 (double (or (:last-reward ctx) 0.0)))]))})

(defn- hierarchical-base [config]
  {:inference-mode :hierarchical
   :hierarchical-inference
   {:emission {:max-bits-per-state 64 :forget 0.98}
    :max-observe-bits 32 :max-coupling-entries 128
    :diffusion-steps 6 :diffusion-decay 0.85
    :learner {:precision-sweeps 1 :max-sweeps 1
              :dwell-innovation 0.25}
    :learn? (not (boolean (:freeze? config)))}})

(defn- deep-merge [a b]
  (reduce-kv (fn [m k v]
               (if (map? v) (update m k merge v) (assoc m k v)))
             (or a {}) b))

(defn- inference-overrides [config]
  (let [base (hierarchical-base config)
        h1 (if-let [extra (:hinf config)]
             (update base :hierarchical-inference deep-merge extra)
             base)]
    (if (:ablate config)
      (assoc-in h1 [:hierarchical-inference :ablate] (:ablate config))
      h1)))

(defn- random-decision [as seed]
  (fn [ctx]
    (let [A (long (engine/call :joint-action-count as))
          a (mod (lcg seed (long (:step ctx 0)) 99) (max 1 A))
          av (engine/call :decode-joint-action as a)]
      {:action a :action-vector av
       :action-sdr (engine/call :encode-action-sdr as av)
       :selection {:method :random-control :action a :chosen a
                   :scores (into {} (for [i (range A)]
                                      [i (/ 1.0 (double A))]))
                   :candidates (vec (range A)) :policy-complexity 0.0}
       :efe {:method :random-control :fallback? true :scores {}}})))

(defn- noskill-combine []
  {:planning-uncertainty-threshold 0.35
   :weights-high {:efe 0.7 :habitual 0.2 :arbiter 0.1 :skill 0.0}
   :weights-low {:efe 0.2 :habitual 0.5 :arbiter 0.3 :skill 0.0}})

(defn- configure-arm [opts config as seed]
  (cond
    (:random? config)
    (assoc opts :inference-mode :legacy
           :collaborators {:decision (random-decision as seed)
                           :learn (fn [_] {:credit-reward 0.0
                                           :habitual-pending nil})})
    (= :hierarchical (:inference-mode config))
    (merge opts (inference-overrides config))
    :else
    (let [legacy (cond-> (assoc opts :inference-mode :legacy)
                   (:scope-soft? config)
                   (assoc-in [:config :state-belief-mode] :scope-soft))]
      (if (:noskill? config)
        (-> legacy
            (update :config dissoc :skill)
            (assoc-in [:config :combine] (noskill-combine)))
        legacy))))

(defn runtime-opts [kind config seed]
  (let [needs (scenario-needs kind)
        as (action-space kind)
        space (feature-space)
        desc (descriptor needs)
        opts {:adapters [(make-adapter)] :env (env-spec kind seed)
              :action-space as :feature-space space :descriptor desc
              :config (base-config kind needs)
              :initial (initial-defs {:kind kind :space space :as as
                                      :desc desc :seed seed})}]
    (configure-arm opts config as seed)))
