(ns holon.sensorimotor.runtime-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.attention :as attention]
            [holon.agent.credit :as credit]
            [holon.agent.habitual :as habitual]
            [holon.agent.state :as agent-state]
            [holon.columns.checkpoint :as ck]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.region.checkpoint :as rcp]
            [holon.region.decision :as region-decision]
            [holon.region.state :as rst]
            [holon.scope.runtime :as srt]
            [holon.sdr :as sdr]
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
             :combine {:planning-uncertainty-threshold 0.35}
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
     :pipeline-state (mapv #(get-in % [:instance :state]) (:sensors (:pipeline rt-state)))}))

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
    (is (= 1 (long (:step (:habitual r1)))))
    (is (not= {} (:weights (:habitual r1))))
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
