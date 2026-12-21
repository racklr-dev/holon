(ns holon.sensorimotor.runtime-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.attention :as attention]
            [holon.agent.credit :as credit]
            [holon.agent.decision :as decision]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as grounding]
            [holon.region.belief :as belief]
            [holon.agent.habitual :as habitual]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-runtime :as hierarchy-runtime]
            [holon.agent.state :as agent-state]
            [holon.columns.checkpoint :as ck]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.region.checkpoint :as rcp]
            [holon.region.decision :as region-decision]
            [holon.region.state :as rst]
            [holon.scope.runtime :as srt]
            [holon.telemetry :as telemetry]
            [holon.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensory :as sensory]
            [holon.sensory.visual :as visual]))

(defn- slice-frame [kind]
  (vec (for [y (range 4) x (range 4)]
         (case kind
           :a 0.2
           :b (if (< y 2) 0.9 0.1)))))

(defn- slice-pipeline []
  (sensory/make-pipeline
   [{:id :cam :adapter (visual/adapter {:width 4 :height 4 :grid [2 2]
                                        :buckets 4 :event-threshold 1.0})}]))

(defn- cols-for [space frame]
  (let [[_ obs] (sensory/pipeline-observe (slice-pipeline) {:cam (slice-frame frame)})
        sm-obs (sm/encode-observation obs {})]
    (sensory/observation->features (:sensory sm-obs) space)))

(defn- synthetic-opts []
  (let [space (let [[_ obs] (sensory/pipeline-observe (slice-pipeline)
                                                      {:cam (slice-frame :a)})]
                (holon.agent.features/make-space
                 (sensory/observation->feature-blocks obs)))
        nf (long (:n space))
        cols-a (cols-for space :a)
        cols-b (cols-for space :b)
        as (sm/action-space [{:id :act :actions 2}])
        desc (sm/feature-space-descriptor
              [{:id :htm :width 16 :modality :htm}
               {:id :region :width 4 :modality :region}
               {:id :drive :width 1 :kind :scalar :modality :drive}])
        sp0 (sp/make-sp {:column-dimensions [16] :input-size nf
                         :activation-level 0.25
                         :ff-potential-radius 1.0 :ff-init-frac 0.5
                         :proximal {:stimulus-threshold 2 :learn-threshold 2}})
        tm0 (tm/sequence-memory
             {:column-count 16 :cells-per-column 1
              :min-threshold 4 :activation-threshold 4
              :reduced-basal-threshold 4 :sample-size 4
              :initial-permanence 0.5 :connected-permanence 0.6
              :permanence-increment 0.1 :permanence-decrement 0.02
              :basal-predicted-segment-decrement 0.05
              :apical-input-size 0 :action-input-size (:n as) :seed 42})
        c-a :col:0 c-b :col:1
        cnt {:channel-id :reward :type :count :K 1
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:lo 0 :hi :inf}]}
        bin {:channel-id :seen :type :binary :K 2
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:outcome 0} {:outcome 1}]}
        rs0 (rst/make-state
             {:seed 101
              :initial-columns [{:id c-a :atom :frame-a :slice (vec cols-a)}
                                {:id c-b :atom :frame-b :slice (vec cols-b)}]
              :initial-regions
              [{:id :region:0 :members [c-a c-b]
                :channels {:reward cnt :seen bin}}]
              :action-model {:actions 2 :states 2 :outcomes 2
                             :prior 1.0 :forget 0.99}})
        pretrain [{:action-transition {:action 0 :state 0 :next-state 1 :outcome 1}}
                  {:action-transition {:action 0 :state 1 :next-state 0 :outcome 1}}
                  {:action-transition {:action 1 :state 0 :next-state 0 :outcome 0}}
                  {:action-transition {:action 1 :state 1 :next-state 1 :outcome 0}}]
        rs-pre (reduce rst/commit rs0 pretrain)
        scope-opts {:n 16 :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
        lat-cfg {:channels 1 :decays [0.5 0.93] :forget 0.98
                 :level-discount 0.95 :prior-weight 1.0
                 :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                         :parent-same 0.05 :parent-cross 0.002
                         :neighbor-same 0.08 :neighbor-cross 0.001}
                 :scale-split [0.6 0.4] :max-branching 0.95
                 :action-count 2 :action-forget 0.9 :action-prior-weight 1.0}
        scope0 (srt/make-runtime scope-opts lat-cfg)
        arb0 (reduce arbiter/add-candidate
                     (arbiter/make-arbiter {:feature-width (:n desc)
                                            :prior-var 0.04 :sigma2 0.02
                                            :forget 0.99 :explore :greedy
                                            :tau 1.0 :seed 7})
                     [0 1])
        hab0 (habitual/make-habitual {:actions 2 :n-inputs (:n desc)
                                      :alpha 0.2 :eta 0.2 :gamma 0.9})
        env {:initial {:state 0}
             :observe (fn [{:keys [state]}]
                        {:inputs {:cam (slice-frame (if (zero? (long state)) :a :b))}
                         :needs {:energy 0.5}
                         :drives {:drive 0.8}
                         :attention {:focus []}
                         :decision-state (long state)})
             :step (fn [env {:keys [action]}]
                     (let [s (long (:state env))
                           a (long action)
                           next-state (if (zero? a) (if (zero? s) 1 0) (if (zero? s) 0 1))
                           reward (if (zero? a) 1.0 -0.2)
                           outcome (if (zero? a) 1 0)]
                       {:env (assoc env :state next-state)
                        :reward reward
                        :terminal? false
                        :outcome outcome
                        :drive-reduction (if (zero? a) 0.3 -0.1)
                        :transition {:action a :state s :next-state next-state
                                     :outcome outcome :reward reward}}))}
        cfg {:learn? true
             :preferences [0.0 2.0]
             :efe-opts {:horizon 2 :gamma 0.9 :costs [0.0 0.5]}
             :scope-observation-fn
             (fn [ctx] (double-array [(double (or (:last-reward ctx) 0.0))]))
             :regions-event-fn
             (fn [ctx]
               (let [s (long (get-in ctx [:env :state] 0))
                     r (double (or (:last-reward ctx) 0.0))]
                 {:observations [{:entity-id (if (zero? s) :col:0 :col:1)
                                  :features (vec (:features ctx)) :value 1.0}]
                  :channels {:reward (max 0.0 r)
                             :seen (if (>= r 0.0) 1 0)}}))}]
    {:adapters [{:id :cam :adapter (visual/adapter {:width 4 :height 4
                                                    :grid [2 2] :buckets 4
                                                    :event-threshold 1.0})}]
     :env env
     :action-space as
     :feature-space space
     :descriptor desc
     :config cfg
     :initial {:htm tm0
               :spatial-pooler sp0
               :scope scope0
               :regions rs-pre
               :decision {:head (region-decision/make-head {:option-values [0.0 0.0]})
                          :selection nil :efe nil :action nil}
               :habitual hab0
               :attention (attention/make-attention [:htm :region :action
                                                      :drive :reward] {})
               :credit (credit/make-credit {})
               :arbiter arb0}}))

(defn- runtime-key [rt-state]
  (let [tm-enc (ck/encode-tm (:htm rt-state))
        sp-enc (sp/encode-sp (:spatial-pooler rt-state))
        sc (:scope rt-state)
        m (:model sc)
        zero (holon.lattice.model/action-transition m 0)]
    {:observation (agent-state/encode (:observation rt-state))
     :decision (agent-state/encode (:decision rt-state))
     :telemetry (:telemetry rt-state)
     :habitual (:habitual rt-state)
     :habitual-pending (:habitual-pending rt-state)
     :attention (:attention rt-state)
     :credit (:credit rt-state)
     :regions (rcp/encode (rcp/checkpoint (:regions rt-state)))
     :tm [(:meta tm-enc) (vec (:data tm-enc))]
     :sp [(:meta sp-enc) (vec (:data sp-enc))]
     :scope {:observations (get-in sc [:scope :observations])
             :fine (get-in sc [:scope :fine :count])
             :coarse (get-in sc [:scope :coarse :count])
             :model {:bin (:bin m) :index (:index m)
                     :node-ids (mapv :id (:nodes m))
                     :rates-0 (into {} (for [[k v] zero] [k (vec v)]))}}
     :env (:env rt-state)
     :prev-action (:prev-action rt-state)
     :last-reward (:last-reward rt-state)
     :pending-transition (:pending-transition rt-state)
     :pipeline-step (get-in rt-state [:pipeline :step])
     :pipeline-state (mapv #(get-in % [:instance :state]) (:sensors (:pipeline rt-state)))
     :need-values (:need-values rt-state)
     :prev-need-values (:prev-need-values rt-state)
     :drive-features (:drive-features rt-state)
     :agenda (:agenda rt-state)
     :curiosity (:curiosity rt-state)
     :curiosity-bonus (:curiosity-bonus rt-state)
     :grounding (:grounding rt-state)
     :skill (:skill rt-state)
     :credit-channels (:credit-channels rt-state)
     :credit-reward (:credit-reward rt-state)}))

(deftest runtime-step-advance-telemetry-and-domain-generic-loop
  (let [opts (synthetic-opts)
        r0 (rt/make-runtime opts)
        r1 (rt/step (rt/restore (rt/snapshot r0)))]
    (is (= rt/runtime-schema-version 1))
    (is (= sm/state-schema-version (:schema-version r0)))
    (is (= 0 (:step r0)))
    (is (sm/validate-state (dissoc r0 :holon.sensorimotor.runtime/config
                                   :holon.sensorimotor.runtime/collaborators)))
    (is (= 1 (:step r1)))
    (is (= 2 (long (get-in r1 [:pipeline :step]))))
    (is (= 1 (long (get-in r1 [:spatial-pooler :timestep]))))
    (is (pos? (long (get-in r1 [:htm :lru-step]))))
    (is (= 1 (long (get-in r1 [:scope :scope :observations])))
        "scope/lattice stage invoked")
    (is (= 4 (long (:observations (:action-model (:regions r1)))))
        "first step commits observations/channels before any env transition")
    (is (= 1 (long (get-in r1 [:decision :head :visits]))))
    (is (= #{0 1} (set (keys (get-in r1 [:decision :selection :scores])))))
    (is (= 2 (count (get-in r1 [:decision :efe :candidate-scores]))))
    (is (= 0 (get-in r1 [:decision :action])))
    (is (= [0] (:prev-action r1)))
    (is (= [0] (get-in r1 [:decision :action-vector])))
    (is (= 1 (get-in r1 [:env :state])))
    (is (= 1.0 (:last-reward r1)))
    (is (= 0 (long (:step (:habitual r1))))
        "first tick defers the habitual TD update until next phi exists")
    (is (some? (:habitual-pending r1)))
    (is (seq (:prev-focus (:attention r1))))
    (is (not= 0.0 (:ema (:credit r1))))
    (is (= 1 (:step (:telemetry r1))))
    (is (= :state-snapshot (:source (:telemetry r1))))
    (is (= [0 1] (:candidates (:telemetry r1))))
    (is (= 1.0 (:last-reward (:telemetry r1))))
    (is (= (:step r1) (:step (rt/telemetry r1))))
    (testing "advance matches repeated step deterministically"
      (let [a (rt/advance (rt/make-runtime opts) 3)
            b (rt/step (rt/step (rt/step (rt/make-runtime opts))))]
        (is (= (runtime-key a) (runtime-key b)))))
    (testing "collaborator overrides and telemetry hooks are honored"
      (let [calls (atom 0)
            opts2 (assoc opts
                         :collaborators
                         {:spatial-pooler
                          (fn [sp-state ctx]
                            (swap! calls inc)
                            (sp/step! sp-state (:features ctx) true))
                          :telemetry (fn [state base]
                                       (assoc base :custom true :derived-step (:step state)))})
            rc (rt/step (rt/make-runtime opts2))]
        (is (= 1 @calls))
        (is (true? (:custom (:telemetry rc))))
        (is (true? (:custom (rt/telemetry rc))))
        (is (= 1 (:derived-step (:telemetry rc))))))
    (testing "invalid config/args fail deterministically"
      (is (thrown? Exception (rt/make-runtime (dissoc opts :env))))
      (is (thrown? Exception (rt/make-runtime (assoc opts :env {:initial {} :observe (fn [_] {})}))))
      (is (thrown? Exception (rt/make-runtime (dissoc opts :action-space))))
      (is (thrown? Exception (rt/make-runtime (dissoc opts :descriptor))))
      (is (thrown? Exception (rt/advance r0 -1)))
      (is (thrown? Exception (rt/step (assoc r0 :observation {:schema-version 99})))))))

(deftest runtime-snapshot-restore-reset-whole-loop
  (let [opts (synthetic-opts)
        r0 (rt/make-runtime opts)
        r1 (rt/step (rt/restore (rt/snapshot r0)))
        r2 (rt/advance (rt/restore (rt/snapshot r0)) 2)
        snap (rt/snapshot r2)
        r3a (rt/step r2)
        r3b (rt/step (rt/restore snap))
        reset0 (rt/reset r3a)
        reset1 (rt/step reset0)]
    (is (= 2 (:step r2)))
    (is (= 5 (long (:observations (:action-model (:regions r2)))))
        "pending env transition commits into action-conditioned belief on step 2")
    (is (= 3 (:step r3a)))
    (is (= (runtime-key r3a) (runtime-key r3b))
        "snapshot/restore continues all stages bit-exactly")
    (is (= 0 (:step reset0)))
    (is (= 0 (get-in reset0 [:env :state])))
    (is (= 0 (long (get-in reset0 [:decision :head :visits]))))
    (is (= 0 (long (get-in reset0 [:habitual :step]))))
    (is (= {} (:weights (:habitual reset0))))
    (is (= 1 (long (get-in reset0 [:pipeline :step])))
        "reset rebuilds fresh adapters and initial observation")
    (is (= (runtime-key r1) (runtime-key reset1)))
    (testing "reset does not share mutable state with prior runtime"
      (is (not (identical? (:htm reset0) (:htm r3a))))
      (is (not (identical? (:spatial-pooler reset0) (:spatial-pooler r3a))))
      (is (= 0 (long (get-in reset0 [:spatial-pooler :timestep]))))
      (is (= 0.0 (:last-reward reset0))))))


(defn- integration-opts []
  (let [base (synthetic-opts)
        health {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1 :floor-penalty 1.0}
        ammo {:id :ammo :setpoint 1.0 :range [0.8 1.0] :weight 1.0
              :exponent 1.0 :floor 0.1 :floor-penalty 1.0}
        needs [health ammo]
        schema (grounding/make-outcome-schema needs [] {:threshold 0.05})
        am (-> (belief/make-action-model {:actions 2 :states 2 :outcomes 6
                                          :prior 1.0 :forget 1.0})
               (assoc :transition-counts
                      (vec (for [a (range 2) st (range 2) sp (range 2)]
                             (* 100.0 (if (= st sp) 1.0 0.0)))))
               (assoc :outcome-counts
                      (vec (for [a (range 2) st (range 2) o (range 6)]
                             (* 100.0 (if (= o (if (zero? a) 2 5)) 1.0 0.0))))))
        rs (assoc-in (get-in base [:initial :regions]) [:action-model] am)
        credit0 (credit/make-credit {:w-curiosity 0.25})
        env {:initial {:room :scope/a :health 0.1 :ammo 0.6}
             :observe (fn [{:keys [room health ammo]}]
                        {:inputs {:cam (slice-frame :a)}
                         :need-values {:health health :ammo ammo}
                         :curiosity-key :shared
                         :decision-state 0
                         :needs {:energy 0.5} :drives {:drive 0.8}})
             :step (fn [env {:keys [action]}]
                     (let [a (long action)
                           h0 (double (:health env 0.1))
                           am0 (double (:ammo env 0.6))
                           h1 (if (zero? a) (min 1.0 (+ h0 0.4)) h0)
                           am1 (if (= 1 a) (min 1.0 (+ am0 0.3)) am0)
                           room1 (if (zero? a) :scope/a :scope/b)]
                       {:env (assoc env :health h1 :ammo am1 :room room1)
                        :reward 0.0 :terminal? false
                        :need-deltas {:health (- h1 h0) :ammo (- am1 am0)}
                        :need-values {:health h1 :ammo am1}
                        :outcome-signals {:health (if (zero? a) 0.4 0.0)
                                          :ammo (if (= 1 a) 0.3 0.0)}
                        :drive-reduction (if (zero? a) 0.4 (if (= 1 a) 0.3 0.0))
                        :signals {:drive-reduction (if (zero? a) 0.4 (if (= 1 a) 0.3 0.0))
                                  :env-reward 0.0 :feedback 0.0 :curiosity 0.0}
                        :transition {:action a :state 0 :next-state 0 :outcome 0
                                     :state-id (:room env) :next-state-id room1
                                     :reward 0.0}}))}
        cfg (merge (:config base)
                   {:needs needs
                    :grounding {:max-active 2 :threshold 0.05 :beta 1.0
                                :state-fn (fn [ctx] (get-in ctx [:env :room]))
                                :next-state-fn (fn [ctx]
                                                 (get-in ctx [:env-result :env :room]))}
                    :agenda {:max-entries 8 :hysteresis 0.05 :ttl 100
                             :floor 0.01 :decay-rate 0.0}
                    :curiosity {:decay 1.0 :beta 0.5 :critical-drive 0.5
                                :uncertainty-weight 0.0}
                    :skill {:width 16 :actions 2 :mode :event :horizon 1
                            :outcomes {:health {} :ammo {}}
                            :outcome-weights {:health 1.0 :ammo 1.0}
                            :epsilon 0.0}
                    :efe-opts {:horizon 2 :gamma 0.9 :costs [0.0 0.0]}
                    :combine {:log-habitual-weight 1.0
                              :log-efe-precision 1.0
                              :log-arbiter-precision 1.0
                              :log-skill-weight 1.0}})]
    (assoc base :env env :initial (assoc (:initial base) :regions rs :credit credit0) :config cfg)))

(deftest runtime-homeostatic-agenda-curiosity-grounding-skill-integration
  (let [opts (integration-opts)
        r0 (rt/make-runtime opts)
        r1 (rt/step (rt/restore (rt/snapshot r0)))
        key-r1 (runtime-key r1)
        r2 (rt/step r1)
        snap (rt/snapshot r2)
        r3 (rt/step r2)
        r3b (rt/step (rt/restore snap))
        reset1 (rt/step (rt/reset r2))]
    (is (some? (:agenda r0)))
    (is (some? (:curiosity r0)))
    (is (some? (:grounding r0)))
    (is (= 2 (count (:needs (:outcome-schema (:grounding r0))))))
    (is (= #{:health :ammo} (set (keys (:skill r0)))))
    (testing "critical health dominates curiosity and drives grounded EFE choice"
      (is (= :health (:agenda-active (:telemetry r1))))
      (is (= [0] (:action-vector (:decision r1))))
      (is (pos? (double (get-in r1 [:drive-features :total-drive]))))
      (is (= 0.0 (double (:curiosity-bonus r1)))
          "critical drive gates curiosity bonus")
      (is (pos? (double (get-in r1 [:attention :items :action :novelty])))
          "novelty is still recorded in attention under critical drive")
      (is (= 0.0 (double (get-in r1 [:decision :efe :candidate-scores 0 :terms
                                    :intrinsic-bonus])))
          "critical drive gates the EFE intrinsic bonus term")
      (is (some? (get-in r1 [:decision :skill-proposal])))
      (is (contains? (get-in r1 [:decision :selection :proposal-scores]) :skill))
      (is (contains? (get-in r1 [:decision :selection :weights]) :skill))
      (is (contains? (:credit-channels r1) :curiosity))
      (is (contains? (:credit-channels r1) :env-reward))
      (is (contains? (:credit-channels r1) :drive-reduction))
      (is (contains? (:credit-channels r1) :feedback))
      (is (= 0.25 (double (get-in r1 [:credit :w-curiosity]))))
      (is (some? (get-in r1 [:observation :drive-features])))
      (is (= (double (get-in r1 [:drive-features :total-drive]))
             (double (:total-drive (:telemetry r1)))))
      (is (number? (:credit-reward r1))
          "credit-composed reward is recorded in state/telemetry")
      (is (sm/validate-state (dissoc r1 :holon.sensorimotor.runtime/config
                                     :holon.sensorimotor.runtime/collaborators)))
    (testing "after health resolves ammo promotes and drives the next choice"
      (is (= :ammo (:agenda-active (:telemetry r2))))
      (is (= [1] (:action-vector (:decision r2))))
      (is (= 0.0 (double (get-in r2 [:drive-features :needs :health :drive]))))
      (is (pos? (reduce + 0 (:counts (get-in r2 [:skill :health])))))
      (is (pos? (reduce + 0 (:counts (get-in r2 [:skill :ammo])))))
      (is (> (reduce + 0 (vals (:visits (:curiosity r2)))) 0)))
    (testing "grounding binds dynamic rooms and promotes curiosity after needs resolve"
      (is (some? (get-in r2 [:grounding :registry :id->state :scope/b])))
      (is (= :curiosity (:agenda-active (:telemetry r3))))
      (is (= (runtime-key r3) (runtime-key r3b))
          "whole-loop snapshot/restore includes agenda, curiosity, grounding and skill")
      (is (pos? (double (get-in r3 [:decision :efe :candidate-scores 0 :terms
                                    :intrinsic-bonus])))
          "once survival resolves, novelty enters EFE as a bounded intrinsic term")
      (let [b (vec (get-in r3 [:decision :efe :state-belief]))]
        (is (= 2 (count b)))
        (is (< (Math/abs (- 1.0 (reduce + 0.0 b))) 1e-8))
        (is (= b (vec (get-in r3 [:inference :last-decision :state-belief])))))
      (is (= key-r1 (runtime-key reset1))
          "reset rebuilds all integrated component state deterministically")
      (is (thrown? Exception
                   (sm/validate-state (-> (dissoc r1
                                                  :holon.sensorimotor.runtime/config
                                                  :holon.sensorimotor.runtime/collaborators)
                                          (assoc-in [:curiosity :schema-version] 99))))
          "integrated sub-states are schema-validated")))))


(defn- noisy-tv-opts []
  (let [base (integration-opts)
        cfg (-> (:config base)
                (assoc :curiosity {:decay 1.0 :beta 0.5 :critical-drive 0.5
                                   :uncertainty-weight 0.0 :max-bonus 1.0})
                (assoc-in [:agenda :weights]
                          {:drive 1.0 :magnitude 1.0 :surprise 0.5 :assoc 0.25
                           :curiosity 0.1 :cost 1.0})
                (dissoc :skill))
        env {:initial {:room :scope/a :health 0.3 :ammo 1.0}
             :observe (fn [{:keys [health ammo]}]
                        {:inputs {:cam (slice-frame :a)}
                         :need-values {:health health :ammo ammo}
                         :curiosity-key :tv
                         :prediction-error 1.0
                         :decision-state 0
                         :needs {:energy 0.5} :drives {:drive 0.8}})
             :step (fn [env _]
                     {:env env :reward 0.0 :terminal? false
                      :need-values {:health (:health env) :ammo (:ammo env)}
                      :need-deltas {:health 0.0 :ammo 0.0}
                      :prediction-error 1.0
                      :drive-reduction 0.0
                      :signals {:drive-reduction 0.0 :env-reward 0.0
                                :feedback 0.0 :curiosity 0.0}
                      :transition {:action 0 :state 0 :next-state 0 :outcome 0
                                   :reward 0.0}})}]
    (assoc base :env env :config cfg)))

(deftest runtime-curiosity-decay-and-noisy-tv-does-not-hijack
  (let [opts (noisy-tv-opts)
        r (rt/advance (rt/make-runtime opts) 1)
        first-bonus (double (get-in r [:credit-channels :curiosity]))
        chain (rest (reductions (fn [acc _] (rt/step acc)) r (range 8)))
        final (last chain)
        bonuses (mapv (fn [st] (double (get-in st [:credit-channels :curiosity]))) chain)
        final-curiosity (:curiosity final)
        progress-vals (mapv double (vals (:progress final-curiosity)))]
    (is (= 1.0 first-bonus) "first visit gets bounded max novelty")
    (is (every? #(<= 0.0 (double %)) bonuses) "curiosity reward is bounded non-negative")
    (is (< (double (last bonuses)) (* 0.5 first-bonus))
        "repeated noisy stimulus decays intrinsic reward")
    (is (every? #(<= (double %) 0.0) progress-vals)
        "constant high prediction error produces no positive learning progress")
    (is (= 1.0 (double (get-in final [:credit-channels :prediction-error])))
        "raw surprise is logged separately")
    (is (= (double (:curiosity-bonus final))
           (double (get-in final [:credit-channels :curiosity])))
        "curiosity credit channel is the gated bounded intrinsic reward")
    (is (< (Math/abs (- (double (:credit-reward final))
                        (* 0.25 (double (:curiosity-bonus final)))))
           1.0e-12)
        "credit composes weighted channels once (curiosity weight 0.25)")
    (is (= :health (:agenda-active (:telemetry final)))
        "noisy TV never preempts the active homeostatic concern")
    (is (not (some (fn [st] (= :curiosity (:agenda-active (:telemetry st)))) chain)))))

(deftest decision-combines-skill-proposal-over-shared-action-space
  (let [as (sm/action-space [{:id :act :actions 2}])
        sel {:scores {0 -0.1 1 -2.0} :uncertainty 0.9}
        skill {:scores {0 -5.0 1 5.0}}
        res (decision/combine-proposals
             sel {:skill skill
                  :action-space as
                  :log-habitual-weight 0.0
                  :log-arbiter-precision 0.0
                  :log-efe-precision 0.1
                  :log-skill-weight 1.0
                  :planning-uncertainty 0.1})
        res-efe (decision/combine-proposals
                 sel {:skill skill
                      :action-space as
                      :log-habitual-weight 0.0
                      :log-arbiter-precision 0.0
                      :log-efe-precision 1.0
                      :log-skill-weight 0.1
                      :planning-uncertainty 0.1})]
    (is (= 1 (:action res)) "strong skill weight can select its preferred action")
    (is (= [1] (:action-vector res)))
    (is (= 0 (:action res-efe)) "EFE dominates when its precision is higher")
    (is (= {0 -5.0 1 5.0} (:skill (:proposal-scores res))))
    (is (= :log-linear (:combination-mode res)))
    (is (< (get-in res [:weights :efe]) (get-in res-efe [:weights :efe])))
    (is (> (get-in res [:weights :skill])
           (get-in res-efe [:weights :skill])))))


(deftest joint-sdr-encodes-drive-feature-block-lanes
  (let [needs [{:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1 :floor-penalty 1.0}
               {:id :ammo :setpoint 1.0 :range [0.8 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1 :floor-penalty 1.0}]
        df (goals/drive-features needs {:health 0.3 :ammo 1.0})
        blocks (vec (concat [{:id :htm :width 4 :modality :htm}
                             {:id :region :width 2 :modality :region}]
                            (goals/drive-block-descriptors needs)))
        desc (sm/feature-space-descriptor blocks)
        bits (vec (rt/standard-joint-sdr desc {} {:drive-features df
                                                  :htm {} :regions {}}))
        norm-block (get-in desc [:blocks :drive-health-normalized])
        def-block (get-in desc [:blocks :drive-health-deficit])
        drive-block (get-in desc [:blocks :drive-health-drive])
        off-norm (:offset norm-block)
        off-deficit (:offset def-block)
        norm-range (set (range off-norm (+ off-norm (:width norm-block))))
        def-range (set (range off-deficit (+ off-deficit (:width def-block))))
        healthy (vec (rt/standard-joint-sdr
                      desc {}
                      {:drive-features (goals/drive-features
                                        needs {:health 1.0 :ammo 1.0})
                       :htm {} :regions {}}))
        low (vec (rt/standard-joint-sdr
                  desc {}
                  {:drive-features (goals/drive-features needs {:health 0.01 :ammo 1.0})
                   :htm {} :regions {}}))
        high (vec (rt/standard-joint-sdr
                   desc {}
                   {:drive-features (goals/drive-features needs {:health 0.99 :ammo 1.0})
                    :htm {} :regions {}}))]
    (is (> (long (:width norm-block)) 1) "drive blocks are graded width > 1")
    (is (some def-range bits)
        "positive deficit lane activates bits inside its own graded block")
    (is (not-any? norm-range bits)
        "zero normalized lane stays inactive")
    (is (some norm-range healthy) "healthy value activates normalized block bits")
    (is (not-any? (set (range (:offset def-block)
                              (+ (:offset def-block) (:width def-block))))
                  healthy)
        "healthy drive produces no active deficit bits")
    (is (not= (set (filter norm-range high))
              (set (filter norm-range low)))
        "99% and 1% health activate distinct graded bits")))


(deftest runtime-default-scope-observation-clamps-negative-reward
  (let [base (synthetic-opts)
        opts (-> base
                 (update :config dissoc :scope-observation-fn)
                 (assoc :env (update (:env base) :step
                                     (fn [f]
                                       (fn [env action]
                                         (assoc (f env action) :reward -0.2))))))]
    (is (= 2 (:step (rt/advance (rt/make-runtime opts) 2)))
        "negative env rewards are clamped for non-negative scope observations")))


(deftest runtime-tm-activation-precedes-decision-and-depolarize-follows-action
  (let [order (atom [])
        opts (synthetic-opts)
        as (:action-space opts)
        cfg (:config opts)
        std (rt/standard-collaborators {:action-space as
                                        :descriptor (:descriptor opts)
                                        :config cfg})
        wrapped (assoc std
                       :temporal-memory
                       (fn [tm ctx]
                         (swap! order conj [:tm (:step ctx) (:prev-action ctx)])
                         ((:temporal-memory std) tm ctx))
                       :decision
                       (fn [ctx]
                         (swap! order conj [:decision (:step ctx)])
                         ((:decision std) ctx))
                       :efference-copy
                       (fn [tm ctx]
                         (swap! order conj [:efference (:step ctx)
                                            (:action-vector ctx)])
                         ((:efference-copy std) tm ctx)))
        r0 (rt/make-runtime (assoc opts :collaborators wrapped))
        r1 (rt/step r0)
        av (get-in r1 [:decision :action-vector])
        chosen (sm/encode-action-sdr as av)]
    (is (= [[:tm 0 nil] [:decision 0] [:efference 0 av]] @order)
        "TM activates/learns before decision and depolarizes after action selection")
    (is (= (vec chosen) (vec (get-in r1 [:htm :prev-action-input])))
        "TM efference copy stores the action chosen this tick")
    (is (some? (get-in r1 [:htm :predicted-cells]))
        "post-decision prediction updates TM predicted cells for next tick")))


(deftest runtime-deferred-habitual-td-terminal-and-overrides
  (let [base (synthetic-opts)
        hab0 (get-in base [:initial :habitual])
        n (long (:n-inputs hab0))
        weighted (assoc hab0 :weights
                        {0 (into {} (for [f (range n)] [f 0.5]))})
        opts (assoc-in base [:initial :habitual] weighted)
        r0 (rt/make-runtime opts)
        r1 (rt/step r0)
        pend (:habitual-pending r1)
        phi1 (vec (get-in r1 [:decision :phi]))
        r2 (rt/step r1)
        phi2 (vec (get-in r2 [:decision :phi]))
        gamma 0.9
        next-max (double (apply max (habitual/action-values weighted phi2)))
        qsa (double (get (habitual/action-values weighted phi1) (:action pend)))
        expected (+ (double (:reward pend)) (* gamma next-max) (- qsa))
        env-terminal (update (:env base) :step
                             (fn [f] (fn [e a] (assoc (f e a) :terminal? true))))
        rt-term (rt/step (rt/make-runtime (assoc base :env env-terminal)))
        env-override (update (:env base) :step
                             (fn [f] (fn [e a] (assoc (f e a) :next-phi [0]))))
        rt-override (rt/step (rt/make-runtime (assoc base :env env-override)))
        cfg-fn (assoc (:config base) :next-phi-fn (fn [_] [1]))
        rt-fn (rt/step (rt/make-runtime (assoc base :config cfg-fn)))]
    (is (= 0 (long (get-in r1 [:habitual :step])))
        "first tick stores pending transition instead of using an empty next state")
    (is (every? #(contains? pend %) [:phi :action :reward :greedy-action
                                     :cut-traces?]))
    (is (= (:weights weighted) (get-in r1 [:habitual :weights]))
        "first tick leaves weights untouched while pending")
    (is (= 1 (long (get-in r2 [:habitual :step]))))
    (is (not= {} (get-in r2 [:habitual :weights])))
    (is (< (Math/abs (- expected (double (get-in r2 [:habitual :last-td])))) 1.0e-9)
        "deferred TD bootstraps from the freshly built next phi")
    (is (= 1 (long (get-in rt-term [:habitual :step]))))
    (is (nil? (:habitual-pending rt-term)))
    (is (= {} (get-in rt-term [:habitual :traces])))
    (is (= 1 (long (get-in rt-override [:habitual :step]))))
    (is (nil? (:habitual-pending rt-override)))
    (is (= 1 (long (get-in rt-fn [:habitual :step]))))
    (is (nil? (:habitual-pending rt-fn)))))


(deftest runtime-propagates-habitual-trace-cut-config
  (let [base (synthetic-opts)
        keep-opts (-> base
                      (assoc-in [:config :habitual-trace-cut] :keep)
                      (assoc-in [:config :habitual-trace-cut-decay] 0.25))
        r (rt/step (rt/make-runtime keep-opts))
        pend (:habitual-pending r)]
    (is (= :keep (:trace-cut-mode pend)))
    (is (== 0.25 (double (:trace-cut-decay pend))))
    (let [r0 (rt/step (rt/make-runtime base))]
      (is (= :soft (get-in r0 [:habitual-pending :trace-cut-mode])))
      (is (== 0.5 (double (get-in r0 [:habitual-pending :trace-cut-decay])))))))

(deftest runtime-wires-arbiter-drive-reduction-and-attention-goals
  (let [opts (-> (synthetic-opts)
                 (assoc-in [:config :arbiter-bootstrap?] false))
        r0 (rt/make-runtime opts)
        r1 (rt/step r0)
        chosen (long (get-in r1 [:decision :action]))
        arb (:arbiter r1)
        st (arbiter/candidate-state arb chosen)
        nonzero-means (filter #(not (zero? (double %))) (:mu st))
        restored-arb (:arbiter (rt/restore (rt/snapshot r1)))
        r2 (rt/step (rt/restore (rt/snapshot r1)))
        prop-scores (get-in r2 [:decision :arbiter-proposal :scores])]
    (is (= 1 (long (:clock arb)))
        "arbiter observe runs each step on the selected action")
    (is (seq nonzero-means)
        "arbiter posterior means update on observed features")
    (is (= (select-keys arb [:clock :active :archived])
           (select-keys restored-arb [:clock :active :archived]))
        "arbiter state is snapshot/restore-safe")
    (is (seq (:assoc (:attention r1)))
        "default attention learns goal associations")
    (is (> (double (get prop-scores chosen 0.0))
           (double (get prop-scores (- 1 chosen) 0.0)))
        "updated arbiter posterior influences subsequent proposals")
    (testing "homeostatic drive reduction and derived outcome goals without env signal"
      (let [iopt (integration-opts)
            env (:env iopt)
            env' (update env :step
                         (fn [f]
                           (fn [e a]
                             (dissoc (f e a) :drive-reduction :signals))))
            ro (rt/make-runtime (assoc iopt :env env'))
            ri (rt/step ro)
            needs (:needs (:config iopt))
            before (:need-values ro)
            after (:need-values ri)
            expected (double (goals/goal-reward needs before after))]
        (is (> expected 0.0))
        (is (< (Math/abs (- expected (double (get-in ri [:credit-channels :drive-reduction]))))
               1.0e-9)
            "credit channel uses computed goal drive reduction")
        (is (some (fn [[[_ g] v]] (and (= g :health) (pos? (double v))))
                  (:assoc (:attention ri)))
            "derived per-need outcome goals train attention associations")))))


(deftest runtime-curiosity-stable-key-and-tm-burst-error
  (let [base (synthetic-opts)
        env (:env base)
        env' (update env :observe
                     (fn [f]
                       (fn [e]
                         (-> (f e)
                             (dissoc :curiosity-key :prediction-error)
                             (assoc :state-id :stable-state)))))
        cfg (-> (:config base)
                (assoc :curiosity {:beta 0.5 :max-bonus 1.0
                                   :critical-drive 0.75
                                   :uncertainty-weight 0.0 :max-keys 8})
                (assoc :scope-observation-fn
                       (fn [ctx]
                         (double-array [(max 0.0 (double (or (:last-reward ctx) 0.0)))]))))
        opts (assoc base :env env' :config cfg)
        r1 (rt/step (rt/make-runtime opts))
        r2 (rt/step (rt/restore (rt/snapshot r1)))
        r3 (rt/step (rt/restore (rt/snapshot r2)))
        r4 (rt/step (rt/restore (rt/snapshot r3)))
        r5 (rt/step (rt/restore (rt/snapshot r4)))
        ckeys (keys (:visits (:curiosity r5)))
        tm-burst (:burst-rate (telemetry/temporal-activity (:htm r1)))]
    (is (seq ckeys))
    (is (every? #(= :stable-state (first %)) ckeys)
        "curiosity-key falls back to a stable observation key, not step-no")
    (is (< (count (:visits (:curiosity r5))) 8))
    (is (< (double (:curiosity-bonus r5)) (double (:curiosity-bonus r1)))
        "repeated state/action visits decay novelty reward")
    (let [ctx1 (:curiosity-context r1)]
      (is (empty? (:errors (:curiosity r1)))
          "first tick has no previous state-action to credit fallback burst error")
      (is (= :stable-state (:key ctx1)))
      (is (= (long (get-in r1 [:decision :action])) (long (:action ctx1)))
          "pending curiosity context stores current key and selected action")
      (is (contains? (:errors (:curiosity r2))
                     [(:key ctx1) (:action ctx1)])
          "next tick credits activation burst error to previous state-action")
      (is (pos? (double (:ema-error (:curiosity r2))))
          "fresh TM burst is attributed once to previous context")
      (is (number? tm-burst)))))

(deftest runtime-urgency-and-focus-gating
  (testing "urgency uses prior observed needs and changes across ticks"
    (let [opts (integration-opts)
          r0 (rt/make-runtime opts)
          r1 (rt/step r0)
          r2 (rt/step (rt/restore (rt/snapshot r1)))]
      (is (pos? (double (get-in r2 [:observation :drive-features :needs :health
                                    :urgency])))
          "decision-time drive features show nonzero urgency after a need change")))
  (testing "focus gating is opt-in and preserves sensory by default"
    (let [base (synthetic-opts)
          env (:env base)
          env' (update env :observe
                       (fn [f]
                         (fn [e]
                           (assoc (f e) :attention {:focus [:cam/tile-mean]}))))
          capture-features
          (fn [opts]
            (let [std (rt/standard-collaborators
                       {:action-space (:action-space opts)
                        :descriptor (:descriptor opts)
                        :config (:config opts)})
                  seen (atom nil)
                  collab (assoc std :spatial-pooler
                                (fn [sp-state ctx]
                                  (reset! seen (vec (:features ctx)))
                                  ((:spatial-pooler std) sp-state ctx)))]
              (rt/step (rt/make-runtime
                        (assoc opts :collaborators collab)))
              @seen))
          default-fs (capture-features (assoc base :env env'))
          optin-fs (capture-features
                    (assoc base :env env'
                           :config (assoc (:config base) :focus-gating? true)))
          custom-fs (capture-features
                     (assoc base :env env'
                            :config (assoc (:config base)
                                           :focus-gate-fn
                                           (fn [{:keys [features]}]
                                             (vec (take 1 features))))))
          block (get-in base [:feature-space :blocks :cam/tile-mean])
          lo (long (:offset block))
          hi (+ lo (long (:width block)))
          r-full (rt/step (rt/make-runtime (assoc base :env env')))
          full-features (vec (sensory/observation->features
                              (:sensory (:observation r-full))
                              (:feature-space base)))]
      (is (seq default-fs))
      (is (= (set full-features) (set default-fs))
          "default attention focus never zeroes sensory features")
      (is (seq optin-fs))
      (is (every? #(and (>= (long %) lo) (< (long %) hi)) optin-fs)
          "explicit :focus-gating? true gates within the focused block")
      (is (every? (set full-features) optin-fs)
          "opt-in gated features are a subset of full features")
      (is (not= (set default-fs) (set optin-fs)))
      (is (= [(first full-features)] custom-fs)
          "custom :focus-gate-fn hook is honored"))))


(deftest runtime-default-reward-skill-weight-is-active
  (let [base (synthetic-opts)
        cfg (assoc (:config base)
                   :skill {:width 16 :actions 2 :mode :event :horizon 1
                           :outcomes [:reward] :epsilon 0.0})
        r1 (rt/step (rt/make-runtime (assoc base :config cfg)))
        w (get-in r1 [:decision :skill-proposal :weights :reward] 0.0)]
    (is (> (double w) 0.0)
        "default :reward skill proposal gets nonzero weight without outcome-weights")
    (is (some? (get-in r1 [:decision :selection :proposal-scores :skill]))
        "reward skill participates in decision combination")
    (is (contains? (get-in r1 [:decision :selection :proposal-distributions]) :skill))))


(deftest runtime-preserves-region-id-in-action-transitions
  (let [base (synthetic-opts)
        env (:env base)
        env' (update env :step
                     (fn [f]
                       (fn [e a]
                         (let [r (f e a)]
                           (assoc r :transition
                                  (assoc (:transition r) :region-id :region:custom))))))
        opts (assoc base :env env')
        r1 (rt/step (rt/make-runtime opts))
        r2 (rt/step (rt/restore (rt/snapshot r1)))
        last-transitions (:region-last-transitions (:regions r2))]
    (is (= :region:custom (:region-id (:pending-transition r1)))
        "pending action transition keeps region-id")
    (is (contains? last-transitions :region:custom)
        "region shock lookup state keys the transition by region-id")
    (is (not (contains? last-transitions :holon.region.state/default))
        "multi-region fallback key is not used when region-id is present")))


(deftest runtime-strictly-suboptimal-check-with-negative-scores
  (let [base (synthetic-opts)
        run-with (fn [action proposal]
                   (let [collab (assoc (rt/standard-collaborators
                                        {:action-space (:action-space base)
                                         :descriptor (:descriptor base)
                                         :config (:config base)})
                                       :decision
                                       (fn [ctx]
                                         {:action action
                                          :phi (:phi (rt/standard-joint-sdr
                                                      (:descriptor base)
                                                      (:config base) ctx))
                                          :habitual-proposal proposal})
                                       :learn
                                       (fn [ctx]
                                         ((:learn (rt/standard-collaborators
                                                   {:action-space (:action-space base)
                                                    :descriptor (:descriptor base)
                                                    :config (:config base)}))
                                          ctx)))]
                     (rt/step (rt/make-runtime (assoc base :collaborators collab)))))
        greedy (run-with 1 {:scores {0 -2.0 1 -1.0} :greedy-action 1})
        subopt (run-with 0 {:scores {0 -2.0 1 -1.0} :greedy-action 1})
        tied (run-with 1 {:scores {0 -1.0 1 -1.0} :greedy-action 1})]
    (is (false? (:cut-traces? (:habitual-pending greedy)))
        "all-negative greedy selection does not force a Watkins trace cut")
    (is (true? (:cut-traces? (:habitual-pending subopt)))
        "strictly suboptimal negative-score selection cuts traces")
    (is (false? (:cut-traces? (:habitual-pending tied)))
        "tied negative scores do not cut traces")))


(deftest runtime-recurring-concern-aging-and-health-to-ammo-promotion
  (let [base (integration-opts)
        env (:env base)
        env' (assoc env
                    :initial {:room :scope/a :health 0.1 :ammo 0.5 :tick 0}
                    :observe (fn [{:keys [room health ammo tick]}]
                               {:inputs {:cam (slice-frame :a)}
                                :need-values {:health health :ammo ammo}
                                :curiosity-key :shared
                                :decision-state 0
                                :needs {:energy 0.5} :drives {:drive 0.8}})
                    :step (fn [env {:keys [action]}]
                            (let [t (inc (long (:tick env 0)))
                                  h0 (double (:health env 0.1))
                                  am0 (double (:ammo env 0.5))
                                  am1 (+ 0.5 (if (even? t) 0.01 0.0))
                                  h1 (if (>= t 5) 1.0 h0)
                                  room1 :scope/a]
                              {:env (assoc env :health h1 :ammo am1 :room room1 :tick t)
                               :reward 0.0 :terminal? false
                               :need-deltas {:health (- h1 h0) :ammo (- am1 am0)}
                               :need-values {:health h1 :ammo am1}
                               :outcome-signals {:health 0.0 :ammo 0.0}
                               :drive-reduction 0.0
                               :signals {:drive-reduction 0.0 :env-reward 0.0
                                         :feedback 0.0 :curiosity 0.0}
                               :transition {:action 0 :state 0 :next-state 0 :outcome 0
                                            :state-id (:room env) :next-state-id room1
                                            :reward 0.0}})))
        cfg (assoc (:config base)
                   :agenda {:max-entries 8 :hysteresis 0.05 :ttl 1000
                            :floor 0.001 :decay-rate 0.0 :aging-rate 0.1
                            :aging-cap 2.0
                            :weights {:drive 1.0 :magnitude 0.0 :surprise 0.0
                                      :assoc 0.0 :curiosity 0.0 :cost 0.0}})
        r1 (rt/step (rt/make-runtime (assoc base :env env' :config cfg)))
        r3 (rt/advance (rt/restore (rt/snapshot r1)) 2)
        r5 (rt/advance (rt/restore (rt/snapshot r3)) 2)
        r6 (rt/step (rt/restore (rt/snapshot r5)))
        ea1 (get-in r1 [:agenda :entries :ammo])
        ea3 (get-in r3 [:agenda :entries :ammo])
        ea5 (get-in r5 [:agenda :entries :ammo])]
    (is (= :health (:agenda-active (:telemetry r1))))
    (is (= :health (:agenda-active (:telemetry r5)))
        "unserved health stays active while ammo waits")
    (is (= 0 (long (:age ea1))))
    (is (= 2 (long (:age ea3)))
        "recurring ammo candidate keeps accumulating waiting age")
    (is (= 1 (long (:age-base-tick ea3)))
        "candidate field changes do not reset ammo waiting baseline")
    (is (> (double (:score ea5)) (double (:score ea1)))
        "recurring pending ammo receives aging lift across ticks")
    (is (= :ammo (:agenda-active (:telemetry r6)))
        "healthy health resolves and ammo promotes")
    (let [ea6 (get-in r6 [:agenda :entries :ammo])]
      (is (zero? (long (:age ea6)))
          "promoted active concern resets waiting age for its active tenure")
      (is (= (long (get-in r6 [:agenda :tick])) (long (:age-base-tick ea6)))))))


(deftest runtime-focus-gating-maps-agenda-need-ids-to-drive-blocks
  (let [base (synthetic-opts)
        aux-spec {:id :aux
                  :observe (fn [state _]
                             [state {:blocks
                                     {:drive-health-normalized
                                      {:modality :drive :width 4 :sdr [1 2]}}
                                     :scalars {}}])}
        hud-spec {:id :hud
                  :observe (fn [state _]
                             [state {:blocks
                                     {:health {:modality :hud :width 4
                                               :sdr [0 2 3]}}
                                     :scalars {}}])}
        adapters (into (:adapters base)
                       [{:id :aux :adapter aux-spec}
                        {:id :hud :adapter hud-spec}])
        [pipe obs] (sensory/pipeline-observe
                    (sensory/make-pipeline adapters)
                    {:cam (slice-frame :a) :aux {} :hud {}})
        space (holon.agent.features/make-space
               (sensory/observation->feature-blocks obs))
        need {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
              :exponent 1.0 :floor 0.1}
        env (:env base)
        orig-observe (:observe env)
        orig-step (:step env)
        env' (assoc env
                    :observe (fn [e]
                               (assoc (orig-observe e)
                                      :inputs {:cam (slice-frame :a)
                                               :aux {} :hud {}}
                                      :need-values {:health 0.2}))
                    :step (fn [e a]
                            (let [r (orig-step e a)]
                              (assoc r :need-values {:health 0.2}
                                     :need-deltas {:health 0.0}))))
        cfg (assoc (:config base)
                   :needs [need]
                   :agenda {:max-entries 4 :floor 0.001 :decay-rate 0.0
                            :hysteresis 0.0 :weights {:drive 1.0}})
        run-with (fn [config]
                   (let [std (rt/standard-collaborators
                              {:action-space (:action-space base)
                               :descriptor (:descriptor base)
                               :config config})
                         seen (atom nil)
                         collab (assoc std :spatial-pooler
                                       (fn [sp-state ctx]
                                         (reset! seen (vec (:features ctx)))
                                         ((:spatial-pooler std) sp-state ctx)))
                         opts (-> base
                                  (assoc :adapters adapters
                                         :feature-space space
                                         :env env' :config config)
                                  (assoc :collaborators collab))
                         r (rt/step (rt/make-runtime opts))]
                     {:r r :fs @seen}))
        default-run (run-with cfg)
        optin-run (run-with (assoc cfg :focus-gating? true))
        r (:r default-run)
        fs (:fs default-run)
        optin-fs (:fs optin-run)
        full-features (vec (sensory/observation->features
                            (:sensory (:observation r)) space))
        cam-block (get-in space [:blocks :cam/tile-mean])
        cam-lo (long (:offset cam-block))
        cam-hi (+ cam-lo (long (:width cam-block)))
        aux-block (get-in space [:blocks :aux/drive-health-normalized])
        aux-lo (long (:offset aux-block))
        aux-hi (+ aux-lo (long (:width aux-block)))
        hud-block (get-in space [:blocks :hud/health])
        hud-lo (long (:offset hud-block))
        hud-hi (+ hud-lo (long (:width hud-block)))]
    (is (= [:health] (vec (:agenda-focus (:telemetry r))))
        "agenda produces health focus without env attention block ids")
    (is (= (set full-features) (set fs))
        "agenda health focus retains visual, HUD and drive features by default")
    (is (some #(and (>= (long %) cam-lo) (< (long %) cam-hi)) fs)
        "visual tile features remain active under health focus")
    (is (some #(and (>= (long %) aux-lo) (< (long %) aux-hi)) fs))
    (is (some #(and (>= (long %) hud-lo) (< (long %) hud-hi)) fs))
    (is (= (set full-features) (set optin-fs))
        "even opt-in need focus does not black out unrelated sensory modalities")))

(deftest runtime-validation-flag-gates-state-validation
  (let [base (synthetic-opts)
        unvalidated (rt/make-runtime base)
        validated (rt/make-runtime (assoc base :validate? true))
        calls (atom 0)
        orig sm/validate-state
        wrapped (fn [state] (swap! calls inc) (orig state))]
    (let [r-unval (rt/restore (rt/snapshot unvalidated))
          r-val (rt/restore (rt/snapshot validated))]
      (reset! calls 0)
      (with-redefs [sm/validate-state wrapped]
        (rt/step r-unval))
      (is (= 0 @calls)
          "default production path skips full state validation per tick")
      (reset! calls 0)
      (with-redefs [sm/validate-state wrapped]
        (rt/step r-val))
      (is (= 3 @calls)
          "debug :validate? runtime validates input and output states each tick"))
    (testing "public step contract errors stay deterministic with validation"
      (is (thrown? Exception (rt/step (assoc (rt/restore (rt/snapshot validated))
                                             :observation {:schema-version 99})))))
    (testing "validation flag survives snapshot/restore/reset"
      (let [snap (rt/snapshot validated)
            restored (rt/restore snap)
            reset (rt/reset validated)]
        (is (true? (get-in restored [:holon.sensorimotor.runtime/config :validate?])))
        (is (true? (get-in reset [:holon.sensorimotor.runtime/config :validate?])))
        (let [r-restored (rt/restore (rt/snapshot restored))]
          (reset! calls 0)
          (with-redefs [sm/validate-state wrapped]
            (rt/step r-restored))
          (is (= 3 @calls)))))))

(deftest runtime-reuses-canonical-observation-without-revalidation
  (let [base (synthetic-opts)
        runtime (rt/make-runtime base)
        calls (atom 0)
        orig sensory/canonical-observation
        wrapped (fn [& args] (swap! calls inc) (apply orig args))]
    (reset! calls 0)
    (with-redefs [sensory/canonical-observation wrapped]
      (rt/step (rt/restore (rt/snapshot runtime))))
    (is (= 2 @calls)
        "one step canonicalizes only the sensor observation and fused observation")
    (let [r (rt/step (rt/restore (rt/snapshot runtime)))]
      (is (= sm/observation-schema-version (get-in r [:observation :schema-version])))
      (is (vector? (get-in r [:observation :sensory :block-order])))
      (is (every? keyword? (vec (:features (:telemetry r))))))))


(deftest runtime-step-perf-hook
  (let [base (synthetic-opts)
        n 40
        measure (fn [opts]
                  (let [r0 (rt/make-runtime opts)
                        r1 (rt/advance r0 5)
                        t0 (System/nanoTime)
                        _ (rt/advance r1 n)]
                    (/ (- (System/nanoTime) t0) 1.0e6 (double n))))
        unvalidated (measure base)
        validated (measure (assoc base :validate? true))]
    (println (format "runtime step: %.3f ms/step (validate? false), %.3f ms/step (validate? true)"
                     (double unvalidated) (double validated)))
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (< unvalidated 50.0)
          (str "unvalidated runtime step should stay under 50ms, was " unvalidated))
      (is (< validated 60.0)
          (str "validated runtime step should stay under 60ms, was " validated)))))


(defn- fake-htm-state [active-cols pred-cols]
  {:params {:cells-per-column 1 :mode :sequence}
   :active-cells (long-array (vec active-cols))
   :winner-cells (long-array (vec active-cols))
   :predicted-cells (long-array (vec pred-cols))
   :prev-predicted-cells (long-array (vec pred-cols))
   :predicted-active-cells (long-array [])
   :lru-step 0})

(defn- curiosity-timing-opts
  ([bursts] (curiosity-timing-opts bursts nil))
  ([bursts explicit-error]
   (let [base (synthetic-opts)
         env (:env base)
         env' (-> env
                  (assoc :initial (assoc (:initial env) :tick 0))
                  (update :observe
                          (fn [f]
                            (fn [e]
                              (assoc (f e)
                                     :curiosity-key (keyword (str "key-" (:tick e 0)))))))
                  (update :step
                          (fn [f]
                            (fn [e a]
                              (let [r (f e a)]
                                (cond-> (assoc r :env (assoc (:env r)
                                                             :tick (inc (long (:tick e 0)))))
                                  (some? explicit-error)
                                  (assoc :prediction-error explicit-error)))))))
         cfg (assoc (:config base)
                    :curiosity {:beta 0.5 :max-bonus 1.0 :critical-drive 0.75
                                :uncertainty-weight 0.0 :progress-rate 1.0
                                :max-keys 16})
         std (rt/standard-collaborators
              {:action-space (:action-space base)
               :descriptor (:descriptor base)
               :config cfg})
         collab (assoc std
                       :temporal-memory
                       (fn [tm ctx]
                         (fake-htm-state [0 1 2 3]
                                         (nth bursts (long (:step ctx)) [])))
                       :efference-copy
                       (fn [tm ctx]
                         [(fake-htm-state [0 1 2 3] []) nil]))]
     (assoc base :env env' :config cfg :collaborators collab))))

(deftest runtime-curiosity-fallback-attributed-to-previous-key-action
  (let [opts (curiosity-timing-opts [[0 1 2 3] [0 1 2 3] [0 1] []])
        r1 (rt/step (rt/make-runtime opts))
        r1-snap (rt/snapshot r1)
        r2 (rt/step (rt/restore r1-snap))
        r2b (rt/step (rt/restore (rt/snapshot r1)))
        r3 (rt/step (rt/restore (rt/snapshot r2)))
        r4 (rt/step (rt/restore (rt/snapshot r3)))
        ctx1 (:curiosity-context r1)
        ctx2 (:curiosity-context r2)
        ctx3 (:curiosity-context r3)
        ctx4 (:curiosity-context r4)]
    (is (= :key-0 (:key ctx1)))
    (is (= :key-1 (:key ctx2)))
    (is (= :key-2 (:key ctx3)))
    (is (= :key-3 (:key ctx4)))
    (is (empty? (:errors (:curiosity r1)))
        "first tick does not attribute fallback error")
    (is (not (contains? (:errors (:curiosity r2))
                        [(:key ctx2) (:action ctx2)]))
        "fallback burst is not credited to the current tick key/action")
    (is (contains? (:errors (:curiosity r2))
                   [(:key ctx1) (:action ctx1)])
        "fallback burst for o_t credits previous key/action")
    (is (= 0.0 (double (get-in r2 [:curiosity :errors
                                   [(:key ctx1) (:action ctx1)]])))
        "predictable transition yields zero activation burst error")
    (is (= 0.5 (double (get-in r3 [:curiosity :errors
                                   [(:key ctx2) (:action ctx2)]])))
        "activation-time burst is credited once to previous context")
    (is (= 1.0 (double (get-in r4 [:curiosity :errors
                                   [(:key ctx3) (:action ctx3)]])))
        "unpredictable activation yields full burst regardless of post-depolarize state")
    (is (= 0.5 (double (get-in r3 [:credit-channels :prediction-error])))
        "credit telemetry reports activation-time error")
    (is (= (select-keys r2 [:curiosity :curiosity-context])
           (select-keys r2b [:curiosity :curiosity-context]))
        "snapshot/restore preserves pending curiosity context and error state")
    (let [r1-reset (rt/step (rt/reset r1))]
      (is (empty? (:errors (:curiosity r1-reset)))
          "reset clears curiosity and pending context; no cross-episode credit")
      (is (= :key-0 (get-in r1-reset [:curiosity-context :key]))))))

(deftest runtime-explicit-prediction-error-keeps-current-key-semantics
  (let [opts (curiosity-timing-opts
              [[0 1 2 3] [0 1 2 3] [] [0 1]] 0.4)
        r1 (rt/step (rt/make-runtime opts))
        r2 (rt/step (rt/restore (rt/snapshot r1)))
        ctx1 (:curiosity-context r1)
        ctx2 (:curiosity-context r2)]
    (is (= 0.4 (double (get-in r1 [:curiosity :errors
                                   [(:key ctx1) (:action ctx1)]])))
        "explicit env prediction-error credits current tick key/action")
    (is (= 0.4 (double (get-in r2 [:curiosity :errors
                                   [(:key ctx2) (:action ctx2)]]))))
    (is (= 0.4 (double (get-in r2 [:credit-channels :prediction-error]))))))


(defn- soft-reset-opts []
  (let [base (integration-opts)
        env (:env base)
        env' (assoc env
                    :initial {:room :scope/a :health 0.1 :ammo 1.0 :step 0}
                    :observe (fn [{:keys [health ammo]}]
                               {:inputs {:cam (slice-frame :a)}
                                :need-values {:health health :ammo ammo}
                                :curiosity-key :soft-reset
                                :decision-state 0
                                :needs {:energy 0.5} :drives {:drive 0.8}})
                    :step (fn [env {:keys [action]}]
                            (let [step (inc (long (:step env 0)))
                                  terminal? (= step 2)
                                  h0 (double (:health env 0.1))
                                  a0 (double (:ammo env 1.0))
                                  h1 (if terminal? 1.0 h0)
                                  a1 (if terminal? 1.0 a0)]
                              {:env (assoc env :step step :health h1 :ammo a1)
                               :reward (if terminal? 1.0 0.0)
                               :terminal? terminal?
                               :need-values {:health h1 :ammo a1}
                               :need-deltas {:health (- h1 h0) :ammo (- a1 a0)}
                               :outcome-signals {:health (if terminal? 0.9 0.0)
                                                 :ammo 0.0}
                               :drive-reduction (if terminal? 0.9 0.0)
                               :signals {:drive-reduction (if terminal? 0.9 0.0)
                                         :env-reward (if terminal? 1.0 0.0)
                                         :feedback 0.0 :curiosity 0.0}
                               :transition {:action action :state 0 :next-state 0
                                            :outcome 0 :state-id (:room env)
                                            :next-state-id (:room env)
                                            :reward (if terminal? 1.0 0.0)}})))]
    (assoc base :env env')))


(deftest runtime-terminal-soft-episode-reset
  (let [opts (soft-reset-opts)
        r1 (rt/step (rt/make-runtime opts))
        r2 (rt/step (rt/restore (rt/snapshot r1)))
        r2-snap (rt/snapshot r2)
        r3 (rt/step r2)
        r3-restored (rt/step (rt/restore r2-snap))
        htm2 (:htm r2)
        htm3 (:htm r3)
        attn2 (:attention r2)
        reset0 (rt/reset r2)]
    (is (false? (:terminal? r1)))
    (is (true? (:terminal? r2)))
    (is (nil? (:prev-action r2))
        "terminal soft reset clears prev-action")
    (is (nil? (:habitual-pending r2))
        "terminal habitual pending update flushed")
    (is (nil? (:curiosity-context r2))
        "terminal soft reset clears pending curiosity attribution context")
    (is (= {} (:prev-need-values r2))
        "terminal soft reset clears prev-need-values to avoid cross-episode urgency")
    (is (zero? (alength ^longs (:active-cells htm2)))
        "terminal TM active activity reset via tm/reset")
    (is (zero? (alength ^longs (:winner-cells htm2))))
    (is (zero? (alength ^longs (:predicted-cells htm2))))
    (is (zero? (alength ^longs (:prev-action-input htm2)))
        "terminal TM action context cleared for next episode")
    (is (pos? (long (get-in htm2 [:basal :seg-count])))
        "TM learned connections preserved across soft reset")
    (is (seq (:prev-focus (:attention r1))))
    (is (empty? (:prev-focus attn2))
        "attention episode transient focus reset")
    (is (every? zero? (map #(double (:observed-salience %)) (vals (:items attn2))))
        "attention transient observed salience cleared")
    (is (some #(pos? (double (:learned-salience %))) (vals (:items attn2)))
        "attention learned salience persists across soft reset")
    (is (seq (:assoc attn2))
        "attention learned associations persist across soft reset")
    (is (seq (:weights (:habitual r2)))
        "habitual learned weights exist at terminal")
    (is (= (:weights (:habitual r2)) (:weights (:habitual r3)))
        "habitual learned weights persist into next episode")
    (is (pos? (long (get-in htm3 [:basal :seg-count]))))
    (is (zero? (alength ^longs (:prev-predicted-cells htm3)))
        "first spawn activation has no prior prediction from terminal frame")
    (is (zero? (double (get-in r3 [:observation :drive-features :needs
                                   :health :urgency])))
        "no urgency spike across health reset into new episode")
    (is (= (runtime-key r3) (runtime-key r3-restored))
        "snapshot/restore parity across terminal soft reset")
    (is (= (:curiosity-context r3) (:curiosity-context r3-restored)))
    (is (= {} (:weights (:habitual reset0)))
        "full runtime reset still wipes learned weights")
    (is (= 0 (long (get-in reset0 [:htm :basal :seg-count])))
        "full runtime reset still wipes TM learned connections")))


(defn- grounding-state-env
  [{:keys [room health ammo step]}]
  {:room room :health health :ammo ammo :step step})

(deftest runtime-resolves-current-grounded-state-before-planning
  (testing "step 0 resolves observation-derived state instead of prior index 0"
    (let [base (integration-opts)
          [reg0 _] (grounding/ensure-state
                    (grounding/make-state-registry {:max-active 2})
                    :scope/other)
          cfg (assoc-in (:config base) [:grounding :registry] reg0)
          env (:env base)
          step (fn [env _]
                 (let [h0 (double (:health env 0.1))
                       a0 (double (:ammo env 0.6))
                       h1 (min 1.0 (+ h0 0.4))]
                   {:env (assoc env :health h1 :ammo a0 :step (inc (long (:step env 0))))
                    :reward 0.0 :terminal? false
                    :need-values {:health h1 :ammo a0}
                    :need-deltas {:health (- h1 h0) :ammo 0.0}
                    :outcome-signals {:health 0.4 :ammo 0.0}
                    :drive-reduction 0.4
                    :signals {:drive-reduction 0.4 :env-reward 0.0
                              :feedback 0.0 :curiosity 0.0}
                    :transition {:action 0 :state 0 :next-state 0 :outcome 0
                                 :state-id :scope/a :next-state-id :scope/a
                                 :reward 0.0}}))
          env' (assoc env
                      :initial {:room :scope/a :health 0.1 :ammo 0.6 :step 0}
                      :observe (fn [{:keys [room health ammo]}]
                                 {:inputs {:cam (slice-frame :a)}
                                  :need-values {:health health :ammo ammo}
                                  :curiosity-key :g
                                  :decision-state 0
                                  :needs {:energy 0.5} :drives {:drive 0.8}})
                      :step step)
          r1 (rt/step (rt/make-runtime (assoc base :env env' :config cfg)))]
      (is (= (vec (get-in r1 [:inference :last-decision :state-belief]))
             (vec (get-in r1 [:decision :efe :state-belief])))
          "EFE plans from the tree-BP state belief for grounded :scope/a index 1")
      (is (= 1 (get-in r1 [:grounding :registry :id->state :scope/a])))
      (is (= 0 (get-in r1 [:grounding :registry :id->state :scope/other])))
      (is (= :scope/a (get-in r1 [:grounding :current-id])))))

  (testing "state changes and post-soft-reset state are reflected in EFE state"
    (let [base (integration-opts)
          cfg (update-in (:config base) [:grounding]
                         (fn [g] (dissoc g :next-state-fn)))
          env (:env base)
          step (fn [env {:keys [action]}]
                 (let [t (inc (long (:step env 0)))
                       terminal? (= t 2)
                       room1 (cond (= t 1) :scope/b
                                   terminal? :scope/a
                                   :else :scope/a)
                       h1 1.0 a1 1.0]
                   {:env (assoc env :room room1 :health h1 :ammo a1 :step t)
                    :reward (if terminal? 1.0 0.0)
                    :terminal? terminal?
                    :need-values {:health h1 :ammo a1}
                    :need-deltas {:health 0.9 :ammo 0.0}
                    :outcome-signals {:health (if terminal? 0.9 0.0) :ammo 0.0}
                    :drive-reduction (if terminal? 0.9 0.0)
                    :signals {:drive-reduction (if terminal? 0.9 0.0)
                              :env-reward (if terminal? 1.0 0.0)
                              :feedback 0.0 :curiosity 0.0}
                    :transition {:action action :state 0 :next-state 0
                                 :outcome 0 :state-id (:room env)
                                 :reward (if terminal? 1.0 0.0)}}))
          env' (assoc env
                      :initial {:room :scope/a :health 0.1 :ammo 0.6 :step 0}
                      :observe (fn [{:keys [room health ammo]}]
                                 {:inputs {:cam (slice-frame :a)}
                                  :need-values {:health health :ammo ammo}
                                  :curiosity-key :g
                                  :decision-state 0
                                  :needs {:energy 0.5} :drives {:drive 0.8}})
                      :step step)
          r1 (rt/step (rt/make-runtime (assoc base :env env' :config cfg)))
          r2 (rt/step (rt/restore (rt/snapshot r1)))
          r3 (rt/step (rt/restore (rt/snapshot r2)))
          r3b (rt/step (rt/restore (rt/snapshot r2)))]
      (is (= 0 (get-in r1 [:grounding :registry :id->state :scope/a])))
      (is (= (vec (get-in r2 [:inference :last-decision :state-belief]))
             (vec (get-in r2 [:decision :efe :state-belief])))
          "tick 2 room :scope/b updates the inferred state belief")
      (is (= 1 (get-in r2 [:grounding :registry :id->state :scope/b])))
      (is (nil? (get-in r2 [:grounding :current-id]))
          "terminal soft reset clears stale current-id")
      (is (true? (:terminal? r2)))
      (is (= (vec (get-in r3 [:inference :last-decision :state-belief]))
             (vec (get-in r3 [:decision :efe :state-belief])))
          "new episode after terminal reset updates the inferred state belief")
      (is (= :scope/a (get-in r3 [:grounding :current-id])))
      (is (= (runtime-key r3) (runtime-key r3b))
          "snapshot/restore preserves grounding resolution parity")))

  (testing "grounding disabled keeps decision-state fallback behavior"
    (let [base (synthetic-opts)
          env (:env base)
          env' (update env :observe
                       (fn [f] (fn [e] (assoc (f e) :decision-state 1))))
          r (rt/step (rt/make-runtime (assoc base :env env')))]
      (is (nil? (:grounding r)))
      (is (= (vec (get-in r [:inference :last-decision :state-belief]))
             (vec (get-in r [:decision :efe :state-belief])))
          "no grounding config still drives the unified tree-BP belief"))))


(deftest runtime-survival-gating-clears-active-curiosity
  (let [base (integration-opts)
        env {:initial {:room :scope/a :health 1.0 :ammo 1.0 :tick 0}
             :observe (fn [{:keys [health ammo]}]
                        {:inputs {:cam (slice-frame :a)}
                         :need-values {:health health :ammo ammo}
                         :curiosity-key :gated
                         :decision-state 0
                         :needs {:energy 0.5} :drives {:drive 0.8}})
             :step (fn [env _]
                     (let [t (inc (long (:tick env 0)))
                           h (if (= t 2) 0.05 1.0)
                           am 1.0
                           h0 (double (:health env 0.05))
                           am0 (double (:ammo env 0.05))]
                       {:env (assoc env :tick t :health h :ammo am)
                        :reward 0.0 :terminal? false
                        :need-values {:health h :ammo am}
                        :need-deltas {:health (- h h0) :ammo (- am am0)}
                        :outcome-signals {:health 0.0 :ammo 0.0}
                        :drive-reduction 0.0
                        :signals {:drive-reduction 0.0 :env-reward 0.0
                                  :feedback 0.0 :curiosity 0.0}
                        :transition {:action 0 :state 0 :next-state 0 :outcome 0
                                     :state-id (:room env)
                                     :next-state-id (:room env)
                                     :reward 0.0}}))}
        opts (assoc base :env env)
        r1 (rt/step (rt/make-runtime opts))
        r2 (rt/step (rt/restore (rt/snapshot r1)))
        r3 (rt/step r2)
        r4 (rt/step r3)
        r5 (rt/step r4)]
    (is (= :curiosity (:agenda-active (:telemetry r1))))
    (is (= :curiosity (:agenda-active (:telemetry r2))))
    (is (= :health (:agenda-active (:telemetry r3)))
        "survival gating clears active curiosity and promotes health")
    (is (= :resolved (get-in r3 [:agenda :entries :curiosity :status])))
    (is (not= :curiosity (:agenda-active (:telemetry r4)))
        "cooled curiosity does not block the agenda after gating")
    (is (= :curiosity (:agenda-active (:telemetry r5)))
        "curiosity reopens after gating and cooldown once bonus returns")
    (is (pos? (double (:curiosity-bonus r5))))))


(deftest runtime-terminal-soft-reset-clears-prev-need-values
  (let [base (integration-opts)
        env {:initial {:room :scope/a :health 1.0 :ammo 1.0 :tick 0}
             :observe (fn [{:keys [health ammo]}]
                        {:inputs {:cam (slice-frame :a)}
                         :need-values {:health health :ammo ammo}
                         :curiosity-key :terminal
                         :decision-state 0
                         :needs {:energy 0.5} :drives {:drive 0.8}})
             :step (fn [env _]
                     (let [t (inc (long (:tick env 0)))
                           terminal? (= t 1)
                           h1 (if terminal? 1.0 0.8)
                           am 1.0]
                       {:env (assoc env :tick t :health h1 :ammo am)
                        :reward 0.0 :terminal? terminal?
                        :need-values (if terminal?
                                       {:health 0.0 :ammo 0.0}
                                       {:health h1 :ammo am})
                        :need-deltas {:health 0.0 :ammo 0.0}
                        :outcome-signals {:health 0.0 :ammo 0.0}
                        :drive-reduction 0.0
                        :signals {:drive-reduction 0.0 :env-reward 0.0
                                  :feedback 0.0 :curiosity 0.0}
                        :transition {:action 0 :state 0 :next-state 0 :outcome 0
                                     :state-id (:room env)
                                     :next-state-id (:room env) :reward 0.0}}))}
        opts (assoc base :env env)
        r1 (rt/step (rt/make-runtime opts))
        snap1 (rt/snapshot r1)
        r2 (rt/step (rt/restore snap1))
        r2-restored (rt/step (rt/restore snap1))
        r3 (rt/step (rt/restore (rt/snapshot r2)))]
    (is (true? (:terminal? r1)))
    (is (= {} (:prev-need-values r1))
        "terminal soft reset clears prior needs instead of storing terminal-frame values")
    (is (= {:health 0.0 :ammo 0.0} (:need-values r1)))
    (is (sm/validate-state (dissoc r1 :holon.sensorimotor.runtime/config
                                   :holon.sensorimotor.runtime/collaborators)))
    (is (sm/validate-state (dissoc r2 :holon.sensorimotor.runtime/config
                                   :holon.sensorimotor.runtime/collaborators)))
    (is (zero? (double (get-in r2 [:observation :drive-features :needs
                                   :health :urgency])))
        "episode-start frame has zero need urgency after terminal reset")
    (is (zero? (double (get-in r2 [:observation :drive-features :needs
                                   :ammo :urgency])))
        "episode-start frame has zero secondary need urgency after terminal reset")
    (is (= {:health 1.0 :ammo 1.0} (:prev-need-values r2))
        "non-terminal step stores observed need values as before")
    (is (pos? (double (get-in r3 [:observation :drive-features :needs
                                  :health :urgency])))
        "later ticks still compute urgency against prior needs")
    (is (= (runtime-key r2) (runtime-key r2-restored))
        "snapshot/restore preserves terminal soft-reset state")))


(defn- hierarchy-runtime-opts []
  (let [base (synthetic-opts)
        env {:initial {:micro 0 :tick 0}
             :observe (fn [{:keys [micro]}]
                        {:inputs {:cam (slice-frame :a)}
                         :state-id micro :decision-state micro
                         :needs {:energy 0.5} :drives {:drive 0.8}
                         :attention {:focus []}})
             :step (fn [env _]
                     (let [t (inc (long (:tick env 0)))
                           next-micro (case (mod t 4) 1 0 2 1 3 1 0 0)
                           m (long (:micro env 0))]
                       {:env (assoc env :micro next-micro :tick t)
                        :reward 0.0 :terminal? false
                        :outcome 0
                        :transition {:action 0 :state m :next-state next-micro
                                     :outcome 0 :reward 0.0
                                     :state-id m :next-state-id next-micro}}))}
        ground {:max-active 4 :threshold 0.05
                :outcome-schema (grounding/make-outcome-schema [] [:e1 :e2])
                :state-fn (fn [ctx] (get-in ctx [:env-observation :state-id]))}
        hcfg {:enabled? true :max-levels 2 :max-basins 4
              :min-basin-size 1 :min-clusters 2 :max-clusters 2
              :min-timescale-separation 1.2 :min-dwell-ratio 0.4
              :max-boundary-flux 0.65 :min-edge-count 1.0
              :consolidation-interval 4 :min-evidence-observations 4
              :partition-hysteresis {:cadences 1 :min-overlap 0.5}
              :level-horizon 2 :option-exploration-weight 1.0}]
    (-> base
        (assoc :env env)
        (assoc-in [:config :grounding] ground)
        (assoc-in [:config :hierarchy] hcfg))))

(deftest runtime-default-off-has-no-hierarchy-state
  (let [r (rt/advance (rt/make-runtime (synthetic-opts)) 2)]
    (is (not (contains? r :hierarchy)))
    (is (not (contains? (:telemetry r) :hierarchy)))
    (is (not (contains? (:observation r) :hierarchy)))))

(deftest runtime-opt-in-hierarchy-discovers-level-and-persists
  (let [opts (hierarchy-runtime-opts)
        r0 (rt/make-runtime opts)
        r4 (rt/advance r0 4)
        h4 (:hierarchy r4)
        l1 (get-in h4 [:levels 1])]
    (is (some? h4))
    (is (= 1 (count (:levels (:hierarchy r0))))
        "starts with primitive level 0 only")
    (is (= 2 (count (:levels h4)))
        "consolidation cadence attaches level 1 after observed transitions")
    (is (= :relational (:kind l1)))
    (is (= 1 (:source-level (:top-down h4))))
    (is (> (double (get-in h4 [:top-down :precision-raw])) 0.0))
    (is (sm/validate-state (dissoc r4 :holon.sensorimotor.runtime/config
                                   :holon.sensorimotor.runtime/collaborators)))
    (is (contains? (:telemetry r4) :hierarchy))
    (is (= 2 (:level-count (:hierarchy (:telemetry r4)))))
    (is (= (:active-option (:hierarchy (:telemetry r4)))
           (get-in h4 [:levels 1 :current :option])))
    (let [r6 (rt/advance r4 2)
          effe-cands (vals (get-in r6 [:decision :efe :candidate-scores]))]
      (is (some #(contains? (:terms %) :top-down) effe-cands)
          "lower-level EFE receives the projected top-down state-prior term")
      (is (some #(not (zero? (double (:top-down (:terms %))))) effe-cands))
      (is (> (long (get-in r6 [:hierarchy :clock :event-clock])) 0)
          "hierarchy event clock advances on boundary crossings")
      (testing "snapshot/restore/reset include hierarchy deterministically"
        (let [snap (rt/snapshot r6)
              restored (rt/restore snap)
              reset (rt/reset r6)]
          (is (= (runtime-key r6) (runtime-key restored)))
          (is (= (:hierarchy r6) (:hierarchy restored)))
          (is (= 1 (count (:levels (:hierarchy reset))))
              "full runtime reset rebuilds hierarchy from config")
          (is (= (:hierarchy (rt/make-runtime opts)) (:hierarchy reset)))))
      (testing "malformed hierarchy state is rejected by validation"
        (is (thrown? Exception
                     (sm/validate-state
                      (dissoc (assoc-in r6 [:hierarchy :levels] [])
                              :holon.sensorimotor.runtime/config
                              :holon.sensorimotor.runtime/collaborators))))))))


(defn- hierarchy-threat-opts [health]
  (let [base (hierarchy-runtime-opts)
        base-observe (:observe (:env base))]
    (-> base
        (assoc-in [:config :needs]
                  [{:id :health :setpoint 1.0 :range [0.5 1.0]
                    :weight 1.0 :exponent 1.0 :floor 0.1}])
        (update :env
                (fn [env]
                  (assoc env
                         :observe
                         (fn [e]
                           (assoc (base-observe e)
                                  :need-values {:health (double @health)}
                                  :needs {:health (double @health)}))))))))

(deftest runtime-opt-in-hierarchy-validate-flag-and-config-validation
  (testing "invalid or disabled hierarchy configs are handled deterministically"
    (doseq [h ["bad" {:max-levels 0} {:level-gamma 2.0}
               {:duration-discount-mode :bad}]]
      (let [err (try (rt/make-runtime
                      (assoc-in (synthetic-opts) [:config :hierarchy] h))
                     nil (catch Exception e (ex-data e)))]
        (is (= :invalid-hierarchy (:error err)) (pr-str h))))
    (let [r (rt/advance
             (rt/make-runtime
              (assoc-in (synthetic-opts) [:config :hierarchy] false)) 1)]
      (is (not (contains? r :hierarchy)))
      (is (not (contains? (:telemetry r) :hierarchy)))))
  (testing ":validate? gates full state validation while hierarchy is active"
    (let [opts (assoc-in (hierarchy-runtime-opts) [:config :validate?] true)
          r4 (rt/advance (rt/make-runtime opts) 4)
          restored (rt/restore (rt/snapshot r4))]
      (is (= 2 (count (:levels (:hierarchy r4)))))
      (is (sm/validate-state
           (dissoc r4 :holon.sensorimotor.runtime/config
                   :holon.sensorimotor.runtime/collaborators)))
      (is (= (:hierarchy r4) (:hierarchy restored)))
      (is (= (:telemetry r4) (:telemetry restored))))))

(deftest runtime-hierarchy-top-down-threat-attenuation-and-recovery
  (let [health (atom 0.5)
        opts (hierarchy-threat-opts health)
        r4 (rt/advance (rt/make-runtime opts) 4)
        raw4 (double (get-in r4 [:hierarchy :top-down :precision-raw]))
        eff4 (double (get-in r4 [:hierarchy :top-down :precision-effective]))]
    (is (= 2 (count (:levels (:hierarchy r4)))))
    (is (pos? raw4))
    (is (< (Math/abs (- raw4 eff4)) 1.0e-8))
    (reset! health 0.0)
    (let [r5 (rt/advance r4 1)
          h5 (:hierarchy r5)
          cands5 (vals (get-in r5 [:decision :efe :candidate-scores]))]
      (is (= 0.0 (double (get-in h5 [:top-down :precision-effective])))
          "floor/drive threat vetoes top-down precision smoothly")
      (is (some #(contains? (:terms %) :top-down) cands5)
          "state-prior term remains wired at zero precision")
      (is (every? #(zero? (double (:top-down (:terms %)))) cands5)
          "low-level threat removes top-down bias without mode switch")
      (reset! health 0.5)
      (let [r6 (rt/advance r5 2)
            h6 (:hierarchy r6)
            raw6 (double (get-in h6 [:top-down :precision-raw]))
            eff6 (double (get-in h6 [:top-down :precision-effective]))]
        (is (pos? raw6))
        (is (< (Math/abs (- raw6 eff6)) 1.0e-8)
            "top-down bias resumes when the local threat clears")
        (is (sm/validate-state
             (dissoc r6 :holon.sensorimotor.runtime/config
                     :holon.sensorimotor.runtime/collaborators)))))))


(defn- hierarchy-shock-opts [shock-atom]
  (let [base (hierarchy-runtime-opts)
        base-step (:step (:env base))]
    (update base :env
            (fn [env]
              (assoc env
                     :step
                     (fn [e action-ctx]
                       (cond-> (base-step e action-ctx)
                         @shock-atom (assoc :shock? true))))))))

(deftest runtime-hierarchy-shock-signal-interrupts-option
  (let [shock? (atom false)
        opts (hierarchy-shock-opts shock?)
        r4 (rt/advance (rt/make-runtime opts) 4)]
    (is (= 2 (count (:levels (:hierarchy r4)))))
    (is (= 0 (long (get-in r4 [:hierarchy :shock :shock-count]))))
    (reset! shock? true)
    (let [r5 (rt/advance r4 1)
          h5 (:hierarchy r5)
          ev (first (filter #(= :option-interrupted (:kind %))
                            (:events h5)))]
      (is (= 1 (long (get-in h5 [:shock :shock-count]))))
      (is (= :shock (:cause ev)))
      (is (= 1 (long (get-in h5 [:stats :interrupts]))))
      (is (sm/validate-state
           (dissoc r5 :holon.sensorimotor.runtime/config
                   :holon.sensorimotor.runtime/collaborators)))
      (is (= (:hierarchy r5) (:hierarchy (rt/restore (rt/snapshot r5))))))))


(deftest runtime-hierarchy-goal-blocks-habitual-and-default-off-parity
  (let [base (synthetic-opts)
        env (:env (hierarchy-runtime-opts))
        opts (assoc-in (hierarchy-runtime-opts) [:env]
                       (assoc env :step
                              (fn [e action-ctx]
                                (assoc ((:step env) e action-ctx)
                                       :reward 1.0))))
        r10 (rt/advance (rt/make-runtime opts) 10)
        cfg (get-in r10 [:holon.sensorimotor.runtime/config])
        desc (:descriptor cfg)
        space (:feature-space cfg)
        goal1 (get-in desc [:blocks :goal/level-1])
        goal2 (get-in desc [:blocks :goal/level-2])
        phi (vec (get-in r10 [:decision :phi]))
        block-bits (fn [b]
                     (filter #(and (>= (long %) (long (:offset b)))
                                   (< (long %) (+ (long (:offset b))
                                                  (long (:width b)))))
                             phi))
        off (rt/make-runtime base)
        off-cfg (get-in off [:holon.sensorimotor.runtime/config])]
    (testing "default-off descriptor, feature space and state widths unchanged"
      (is (= (:descriptor base) (:descriptor off-cfg)))
      (is (= (:feature-space base) (:feature-space off-cfg)))
      (is (= (:n-inputs (get-in base [:initial :habitual]))
             (:n-inputs (:habitual off))))
      (is (= (:feature-width (get-in base [:initial :arbiter]))
             (:feature-width (:arbiter off))))
      (is (not (contains? (:blocks (:descriptor off-cfg))
                          (hierarchy-runtime/goal-block-id 0)))))
    (testing "hierarchy-enabled shared descriptor/space goal blocks and widths"
      (is (= :goal (:modality goal1)))
      (is (= 64 (long (:width goal1))))
      (is (= 64 (long (:width goal2))))
      (doseq [lvl [0 1 2]]
        (let [bid (hierarchy-runtime/goal-block-id lvl)]
          (is (= 64 (long (get-in desc [:blocks bid :width]))))
          (is (= 64 (long (get-in space [:blocks bid :width]))))
          (is (= :goal (get-in desc [:blocks bid :modality])))))
      (is (= (long (:n desc)) (long (:n-inputs (:habitual r10)))))
      (is (= (long (:n desc)) (long (:feature-width (:arbiter r10)))))
      (is (every? #(contains? (:blocks space) %)
                  [(hierarchy-runtime/goal-block-id 0)
                   (hierarchy-runtime/goal-block-id 1)
                   (hierarchy-runtime/goal-block-id 2)])
          "shared observation feature space adds matching goal blocks")
      (is (seq (block-bits goal1))
          "joint SDR includes sparse active goal block bits"))
    (testing "goal-conditioned habitual learns goal-block feature weights"
      (let [goal-feature? (fn [f] (and (>= (long f) (long (:offset goal1)))
                                       (< (long f) (+ (long (:offset goal1))
                                                      (long (:width goal1))))))]
        (is (some (fn [[_ row]] (some goal-feature? (keys row)))
                  (get-in r10 [:habitual :weights]))
            "Q(lambda) weights accumulate on option/goal block features")
        (is (= (long (:n desc)) (long (:n-inputs (:habitual r10)))))))
    (testing "telemetry exposes goal SDRs, active option and habitual info"
      (let [tel (:telemetry r10)
            htel (:hierarchy tel)]
        (is (= (get-in r10 [:hierarchy :goal-sdrs]) (:goal-sdrs htel)))
        (is (= (get-in r10 [:hierarchy :active :option])
               (:active-option htel)))
        (is (contains? htel :habitual-confidence))
        (is (contains? htel :habitual-proposal))
        (is (contains? tel :habitual-confidence))
        (is (contains? tel :habitual-proposal))))
    (testing "snapshot/restore preserves widened learner and goal context"
      (let [snap (rt/snapshot r10)
            restored (rt/restore snap)]
        (is (= (:habitual r10) (:habitual restored)))
        (is (= (:feature-width (:arbiter r10))
               (:feature-width (:arbiter restored))))
        (is (= (:active (:arbiter r10)) (:active (:arbiter restored))))
        (is (= (vec (:rng (:arbiter r10)))
               (vec (:rng (:arbiter restored)))))
        (is (= (:hierarchy r10) (:hierarchy restored)))
        (is (= (:telemetry r10) (:telemetry restored)))
        (is (= (:n-inputs (:habitual restored))
               (long (:n desc))))))))

(defn- hierarchy-apical-opts []
  (let [base (hierarchy-runtime-opts)
        as (:action-space base)
        tm0 (tm/sequence-memory
             {:column-count 16 :cells-per-column 1
              :min-threshold 4 :activation-threshold 4
              :reduced-basal-threshold 4 :sample-size 4
              :initial-permanence 0.5 :connected-permanence 0.6
              :permanence-increment 0.1 :permanence-decrement 0.02
              :basal-predicted-segment-decrement 0.05
              :apical-input-size 256 :action-input-size (:n as) :seed 42})]
    (assoc-in base [:initial :htm] tm0)))

(deftest runtime-hierarchy-feeds-goal-sdr-into-tm-apical-input
  (let [opts (hierarchy-apical-opts)
        r5 (rt/advance (rt/make-runtime opts) 5)
        h5 (:hierarchy r5)
        ap (vec (get-in r5 [:htm :prev-apical-input]))
        mapped (fn [sdrs]
                 (vec (sort (distinct
                             (for [[lvl bits] sdrs b bits]
                               (mod (+ (* 64 (long lvl)) (long b)) 256))))))
        want (mapped (:goal-sdrs h5))]
    (is (seq (:goal-sdrs h5)))
    (is (seq ap))
    (is (= want ap) "active goal SDR bits mapped into TM apical range")
    (is (every? #(and (>= (long %) 0) (< (long %) 256)) ap))
    (is (empty? (vec (get-in opts [:initial :htm :prev-apical-input])))
        "TM starts without apical context")
    (testing "changing active goal SDR changes the fed apical input next step"
      (let [r4 (rt/advance (rt/make-runtime opts) 4)
            changed (assoc-in r4 [:hierarchy :goal-sdrs 1] [4 5 6 7])
            r5b (rt/step changed)]
        (is (= (mapped (:goal-sdrs (:hierarchy r5b)))
               (vec (get-in r5b [:htm :prev-apical-input]))))
        (is (not= ap (vec (get-in r5b [:htm :prev-apical-input]))))))
    (testing "snapshot/restore preserves TM apical context and hierarchy"
      (let [restored (rt/restore (rt/snapshot r5))]
        (is (= (vec (get-in r5 [:htm :prev-apical-input]))
               (vec (get-in restored [:htm :prev-apical-input]))))
        (is (= (:hierarchy r5) (:hierarchy restored)))))))

(deftest runtime-hierarchy-agenda-and-attention-goal-concern
  (let [agenda-cfg {:max-entries 8 :floor 0.001 :decay-rate 0.0
                    :aging-rate 0.0 :hysteresis 0.0
                    :weights {:drive 1.0 :magnitude 1.0 :surprise 0.0
                              :assoc 0.0 :curiosity 0.0 :cost 0.0}}
        opts (assoc-in (hierarchy-runtime-opts) [:config :agenda] agenda-cfg)
        r (rt/advance (rt/make-runtime opts) 6)
        ag (:agenda r)
        focus (:agenda-focus (:telemetry r))
        attn-focus (vec (get-in r [:attention :prev-focus]))]
    (is (contains? (:entries ag) :hierarchy/goal))
    (is (contains? #{:hierarchy/goal} (:active ag)))
    (is (some #{:hierarchy/goal} focus))
    (is (= :hierarchy (get-in ag [:entries :hierarchy/goal :kind])))
    (is (pos? (double (get-in ag [:entries :hierarchy/goal :confidence]))))
    (is (contains? (get-in r [:telemetry :hierarchy]) :active-option))
    (is (pos? (double (get-in r [:telemetry :inference :free-energy]))))
    (is (vector? attn-focus))
    (testing "focus gating via goal concern keeps sensory features usable"
      (let [opts2 (-> opts
                      (assoc-in [:config :focus-gating?] true)
                      (update :env
                              (fn [env]
                                (update env :observe
                                        (fn [f]
                                          (fn [e]
                                            (assoc (f e)
                                                   :attention
                                                   {:focus [:hierarchy/goal]})))))))
            r2 (rt/step (rt/make-runtime opts2))]
        (is (sm/validate-state
             (dissoc r2 :holon.sensorimotor.runtime/config
                     :holon.sensorimotor.runtime/collaborators)))))))


(defn- hierarchy-episode-opts []
  (let [base (hierarchy-runtime-opts)
        ground (-> (get-in base [:config :grounding])
                   (dissoc :state-fn)
                   (assoc :next-state-fn
                          (fn [ctx] (get-in ctx [:env-result :env :micro]))))
        env {:initial {:micro 0 :tick 0}
             :observe (fn [{:keys [micro]}]
                        {:inputs {:cam (slice-frame :a)}
                         :state-id micro :decision-state micro
                         :needs {:energy 0.5} :drives {:drive 0.8}
                         :attention {:focus []}})
             :step (fn [env _]
                     (let [t (inc (long (:tick env 0)))
                           m (long (:micro env 0))
                           terminal? (= t 5)
                           next-micro (cond terminal? 1
                                            (> t 5) 1
                                            :else (case (mod t 4)
                                                    1 0 2 1 3 1 0 0))]
                       {:env (assoc env :tick t :micro next-micro)
                        :reward 0.0 :terminal? terminal?
                        :outcome 0
                        :transition {:action 0 :outcome 0 :reward 0.0}}))}]
    (-> base
        (assoc-in [:config :grounding] ground)
        (assoc :env env))))

(deftest runtime-hierarchy-terminal-soft-reset-clears-episode-state
  (let [opts (hierarchy-episode-opts)
        r4 (rt/advance (rt/make-runtime opts) 4)
        h4 (:hierarchy r4)
        model-before (get-in h4 [:levels 1 :semimarkov])
        conf-before (get-in h4 [:levels 1 :confidence])
        part-before (get-in h4 [:consolidation :partitioner])
        crossings-before (long (get-in h4 [:levels 1 :stats :boundary-crossings]))
        r5 (rt/step r4)
        h5 (:hierarchy r5)
        model-term (get-in h5 [:levels 1 :semimarkov])
        r6 (rt/step (rt/restore (rt/snapshot r5)))
        h6 (:hierarchy r6)
        model6 (get-in h6 [:levels 1 :semimarkov])
        part6 (get-in h6 [:consolidation :partitioner])]
    (is (= 2 (count (:levels h4))))
    (is (true? (:terminal? r5)))
    (testing "terminal frame clears grounding current-id and transient hierarchy"
      (is (nil? (:current-id (:grounding r5))))
      (is (nil? (get-in h5 [:levels 1 :current :basin])))
      (is (nil? (get-in h5 [:levels 1 :current :option])))
      (is (nil? (get-in h5 [:active :option])))
      (is (= part-before (get-in h5 [:consolidation :partitioner]))
          "terminal frame records no cross-episode transition")
      (is (> (long (:observations model-term 0))
             (long (:observations model-before 0)))
          "terminal frame records terminal transition/outcome/sojourn")
      (is (= conf-before (get-in h5 [:levels 1 :confidence]))
          "confidence/visits survive terminal episode reset")
      (is (= 1 (get-in r5 [:grounding :last-grounded :next-state-id]))
          "last-grounded retains terminal next external state id"))
    (testing "fresh episode resolves new state without phantom transition"
      (is (= 1 (:current-id (:grounding r6))))
      (is (= 1 (get-in r6 [:env :micro])))
      (is (some? (get-in h6 [:levels 1 :current :basin])))
      (is (some? (get-in h6 [:levels 1 :current :option]))
          "fresh option selected on episode-start frame")
      (is (= model-term model6)
          "learned semimarkov stats preserved until a boundary crossing")
      (is (= (inc (long (:tick part-before))) (long (:tick part6)))
          "fresh-episode first transition is counted by the partitioner")
      (is (= (inc (long (get-in part-before [:counts 1 1] 0)))
             (long (get-in part6 [:counts 1 1]))))
      (is (= (long (get-in part-before [:counts 0 1] 0))
             (long (get-in part6 [:counts 0 1])))
          "no phantom previous-episode to fresh-state partitioner edge")
      (is (= crossings-before
             (long (get-in h6 [:levels 1 :stats :boundary-crossings])))
          "no spurious boundary crossing on episode-start frame")
      (is (sm/validate-state
           (dissoc r6 :holon.sensorimotor.runtime/config
                   :holon.sensorimotor.runtime/collaborators)))
      (is (= (runtime-key r6) (runtime-key (rt/restore (rt/snapshot r6))))))))


(defn- hierarchy-region-shock-opts []
  (let [base (hierarchy-runtime-opts)
        base-observe (:observe (:env base))]
    (-> base
        (update :config dissoc :regions-event-fn)
        (update :env
                (fn [env]
                  (assoc env
                         :observe
                         (fn [e]
                           (let [obs (base-observe e)
                                 t (inc (long (:tick e 0)))]
                             (assoc obs :channels
                                    {:reward (case t 1 2.0 2 1.0 5 1000.0 1.0)})))))))))

(deftest runtime-hierarchy-region-action-model-shock-propagates
  (let [opts (hierarchy-region-shock-opts)
        r4 (rt/advance (rt/make-runtime opts) 4)
        h4 (:hierarchy r4)]
    (is (= 2 (count (:levels h4))))
    (let [r5 (rt/step r4)
          h5 (:hierarchy r5)
          cal (:channel-calibration (:regions r5))
          intr (first (filter #(= :option-interrupted (:kind %))
                              (:events h5)))]
      (is (some #(= :shock (:regime %)) (vals cal))
          "region channel calibration persists a shock regime")
      (is (= 1 (long (get-in h5 [:shock :shock-count])))
          "persistent region shock reaches hierarchy CUSUM")
      (is (= :shock (:cause intr)))
      (is (>= (long (get-in h5 [:stats :interrupts])) 1))
      (is (= 1 (long (get-in r5 [:telemetry :hierarchy :shock :shock-count]))))
      (is (sm/validate-state
           (dissoc r5 :holon.sensorimotor.runtime/config
                   :holon.sensorimotor.runtime/collaborators)))
      (is (= (runtime-key r5) (runtime-key (rt/restore (rt/snapshot r5))))))))

(deftest runtime-hierarchy-decision-uses-inference-control-precision
  (let [opts (-> (hierarchy-runtime-opts)
                 (assoc-in [:config :hierarchy :top-down :surprise-scale] 0.5)
                 (update :env
                         (fn [env]
                           (update env :observe
                                   (fn [f]
                                     (fn [e]
                                       (assoc (f e) :uncertainty 0.5)))))))
        r4 (rt/advance (rt/make-runtime opts) 4)
        r5 (rt/step r4)
        cands (vals (get-in r5 [:decision :efe :candidate-scores]))
        cand (first (filter #(not (zero? (double (get-in % [:terms
                                                            :state-prior-scalar] 0.0))))
                            cands))
        scalar (double (get-in cand [:terms :state-prior-scalar]))
        actual (- (/ (double (get-in cand [:terms :top-down])) scalar))
        control (double (get-in r5 [:inference :last-decision
                                    :state-prior-precision]))
        tel (double (get-in r5 [:telemetry :inference :pi-control]))]
    (is (= 2 (count (:levels (:hierarchy r5)))))
    (is (pos? (double (get-in r5 [:hierarchy :top-down :precision-raw]))))
    (is (< (Math/abs (- control actual)) 1.0e-8)
        "EFE state-prior precision equals unified control precision")
    (is (< (Math/abs (- control tel)) 1.0e-8)
        "inference telemetry reports the same control precision")
    (is (contains? (:terms cand) :top-down))))

(deftest hierarchy-runtime-prefs-fallback-to-level0-outcome-schema
  (let [need {:id :energy :setpoint 1.0 :range [0.7 1.0]
              :weight 1.0 :exponent 1.0}
        A [:basin :a] B [:basin :b]
        part {:schema-version 1 :type :partition
              :micro->basin {0 A 1 B}
              :basin->micros {A [0] B [1]}
              :basins {A {:id A :members [0] :size 1 :confidence 1.0}
                       B {:id B :members [1] :size 1 :confidence 1.0}}
              :adjacency {A #{B} B #{A}}
              :portals {}
              :metrics {:n-micro 2 :n-basins 2 :micro-diameter 1
                        :basin-diameter 1 :internal-dwell-ratio 0.9
                        :boundary-flux 0.1 :spectral-gap 0.2
                        :timescale-separation 2.0}
              :status :partition :canonical-order [0 1]}
        schema (grounding/make-outcome-schema [need] [])
        hcfg {:enabled? true :max-levels 2 :max-basins 4
              :min-basin-size 1 :min-clusters 2 :max-clusters 2
              :min-timescale-separation 1.2 :min-dwell-ratio 0.4
              :max-boundary-flux 0.65 :min-edge-count 1.0
              :consolidation-interval 100 :level-horizon 2 :forget 1.0}
        coord (-> (h/make-coordinator
                   {:config hcfg :outcome-schema schema
                    :registry (grounding/make-state-registry {:max-active 4})
                    :actions 2 :needs [need]})
                  (h/attach-partition part {:current-micro 0}))
        ctx {:config {:needs [need]}
             :next-need-values {:energy 0.6}
             :grounding nil :runtime nil
             :env-observation {:state-id 0}
             :env-result {:reward 0.0
                          :transition {:state-id 0 :next-state-id 1}}
             :action 0 :terminal? false
             :drive-features nil :uncertainty 0.0}
        next (hierarchy-runtime/step-coordinator coord ctx)
        prefs (get-in next [:levels 1 :cache :efe :preferences])
        expected-p (grounding/preferences-from-needs
                    schema [need] {:energy 0.6} 1.0)
        expected (mapv #(Math/log (max 1.0e-12 (double %))) expected-p)]
    (is (= 3 (long (:size schema))))
    (is (= 3 (count prefs)))
    (is (> (count (set (map double prefs))) 1)
        "preferences are grounded, not flat zero defaults")
    (is (every? true?
                (map (fn [a b] (< (Math/abs (- (double a) (double b)))
                                  1.0e-8))
                     prefs expected))
        "preferences match level0 need-derived schema utilities")
    (is (some? (get-in next [:levels 1 :current :option])))
    (is (h/validate-coordinator next))
    (is (= next (h/restore (h/snapshot next))))))
