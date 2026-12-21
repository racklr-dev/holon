(ns holon.architecture-eow8-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.agenda :as agenda]
            [holon.agent.attention :as attention]
            [holon.agent.curiosity :as curiosity]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- e8-synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(defn- e8-slice-frame [kind]
  (vec (for [y (range 4) x (range 4)]
         (case kind
           :a 0.2
           :b (if (< y 2) 0.9 0.1)))))

(deftest agenda-blocked-deferred-concerns-excluded-from-election
  (let [a0 (agenda/make-agenda
            {:max-entries 8 :floor 0.001 :decay-rate 0.0
             :aging-rate 0.0 :ttl 100 :hysteresis 0.0})
        a1 (agenda/update-agenda
            a0 {:incumbent {:drive 0.5 :kind :need}
                :parked {:drive 5.0 :kind :need :status :deferred}
                :blocked {:drive 4.0 :kind :need :status :blocked}})
        a2 (agenda/resolve-concern a1 :incumbent {:healthy true})
        a3 (agenda/update-agenda a2 {})]
    (is (= :incumbent (:active a1))
        "deferred/blocked high-score concerns cannot preempt active")
    (is (not-any? #{:parked :blocked}
                  (map :id (agenda/ranking a1)))
        "ranking excludes deferred and blocked entries")
    (is (not-any? #{:parked :blocked} (agenda/focus a1 8)))
    (is (nil? (:active a3))
        "deferred/blocked entries cannot re-elect when active resolves")
    (is (empty? (agenda/ranking a3)))
    (is (= :deferred (get-in a3 [:entries :parked :status])))
    (is (= :blocked (get-in a3 [:entries :blocked :status])))
    (testing "candidate status updates can pin existing concerns"
      (let [b0 (agenda/make-agenda {:max-entries 8 :floor 0.001
                                    :decay-rate 0.0 :aging-rate 0.0
                                    :ttl 100 :hysteresis 0.0})
            b1 (agenda/update-agenda b0 {:health {:drive 0.8 :kind :need}
                                         :ammo {:drive 0.2 :kind :need}})
            b2 (agenda/update-agenda b1 {:health {:drive 0.8 :kind :need
                                                  :status :blocked}
                                         :ammo {:drive 0.2 :kind :need}})]
        (is (= :blocked (get-in b2 [:entries :health :status])))
        (is (not= :health (:active b2)))
        (is (not-any? #{:health} (map :id (agenda/ranking b2))))))))

(deftest runtime-attention-includes-sensory-blocks-and-regions
  (let [opts (e8-synthetic-opts)
        r1 (rt/step (rt/make-runtime opts))
        items (keys (:items (:attention r1)))
        block-ids (:block-order (:sensory (:observation r1)))
        region-ids (keys (get-in r1 [:regions :regions]))]
    (is (seq block-ids))
    (is (seq region-ids))
    (is (every? #(contains? (set items) %) block-ids)
        "canonical visual tile blocks are ECAN items")
    (is (every? #(contains? (set items) %) region-ids)
        "live region ids are ECAN items")
    (doseq [item [block-ids region-ids]]
      (doseq [bid item]
        (is (number? (get-in r1 [:attention :items bid :sti]))
            (str "item has ECAN currency: " bid))))))

(deftest runtime-agenda-focus-preserves-ecan-prev-focus
  (let [base (e8-synthetic-opts)
        need {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
              :exponent 1.0 :floor 0.1}
        cfg (assoc (:config base)
                   :needs [need]
                   :agenda {:max-entries 8 :floor 0.001 :decay-rate 0.0
                            :aging-rate 0.0 :hysteresis 0.0
                            :weights {:drive 1.0 :magnitude 0.0
                                      :surprise 0.0 :assoc 0.0
                                      :curiosity 0.0 :cost 0.0}})
        opts (assoc base :config cfg)
        r1 (rt/step (rt/make-runtime opts))
        prev1 (vec (get-in r1 [:attention :prev-focus]))
        r2 (rt/step r1)
        obs-focus (vec (get-in r2 [:observation :attention :focus]))
        focus-set (set obs-focus)]
    (is (= :health (:agenda-active (:telemetry r1))))
    (is (seq prev1))
    (is (every? #(contains? focus-set %) prev1)
        "agenda focus does not overwrite ECAN prev-focus")
    (is (contains? focus-set :health)
        "agenda active concern still participates in focus")))

(deftest curiosity-prediction-error-per-key-baseline
  (let [c0 (curiosity/make-curiosity {:progress-rate 0.5})
        c1 (curiosity/observe-prediction-error c0 :a 10.0)
        c2 (curiosity/observe-prediction-error c1 :b 1.0)
        c3 (curiosity/observe-prediction-error c2 :a 5.0)]
    (is (= 0.0 (curiosity/learning-progress-bonus c1 :a))
        "first error observation has zero learning progress")
    (is (= 0.0 (double (get-in c2 [:progress :b])))
        "unseen key does not inherit previous key's raw error baseline")
    (is (= 0.0 (curiosity/learning-progress-bonus c2 :b)))
    (is (pos? (curiosity/learning-progress-bonus c3 :a))
        "real error reduction on the same key yields positive progress")
    (testing "intrinsic bonus uses novelty/progress/uncertainty terms"
      (let [c (curiosity/observe-count
               (curiosity/make-curiosity {:decay 0.5 :max-bonus 2.0
                                          :uncertainty-weight 0.5})
               :seen)
            expected (+ (curiosity/count-novelty c :seen) 0.2)]
        (is (< (Math/abs (- expected (double (curiosity/intrinsic-bonus
                                             c :seen {:drive 0.0
                                                      :uncertainty 0.4}))))
               1.0e-12))))))

(deftest runtime-curiosity-key-wiring
  (testing "grounded state-fn supplies curiosity key without env state ids"
    (let [base (e8-synthetic-opts)
          env' {:initial {:state 0}
                :observe (fn [{:keys [state]}]
                           (let [s (long state)]
                             {:inputs {:cam (e8-slice-frame
                                             (if (zero? s) :a :b))}
                              :room (if (zero? s) :scope/a :scope/b)
                              :needs {:energy 0.5} :drives {:drive 0.8}}))
                :step (fn [env _]
                        (let [s (long (:state env 0))]
                          {:env (assoc env :state (- 1 s))
                           :reward 0.0 :terminal? false :outcome 0
                           :transition {:action 0 :state 0 :next-state 0
                                        :outcome 0 :reward 0.0}}))}
          cfg (assoc (:config base)
                     :curiosity {:beta 0.5 :max-bonus 1.0
                                 :critical-drive 10.0 :max-keys 16}
                     :grounding {:max-active 4 :threshold 0.05
                                 :state-fn (fn [ctx]
                                             (get-in ctx
                                                     [:env-observation :room]))})
          opts (assoc base :env env' :config cfg)
          r (rt/advance (rt/make-runtime opts) 3)
          keys (keys (:visits (:curiosity r)))
          firsts (set (map first keys))]
      (is (= #{:scope/a :scope/b} firsts)
          "curiosity keys follow grounded state-fn ids")))
  (testing "without grounded ids keys fall back to stable observation keys"
    (let [base (e8-synthetic-opts)
          env' {:initial {:state 0}
                :observe (fn [{:keys [state]}]
                           (let [s (long state)]
                             {:inputs {:cam (e8-slice-frame
                                             (if (zero? s) :a :b))}
                              :needs {:energy 0.5} :drives {:drive 0.8}}))
                :step (fn [env _]
                        (let [s (long (:state env 0))]
                          {:env (assoc env :state (- 1 s))
                           :reward 0.0 :terminal? false :outcome 0
                           :transition {:action 0 :state 0 :next-state 0
                                        :outcome 0 :reward 0.0}}))}
          cfg (assoc (:config base)
                     :curiosity {:beta 0.5 :max-bonus 1.0
                                 :critical-drive 10.0 :max-keys 16})
          opts (assoc base :env env' :config cfg)
          r (rt/advance (rt/make-runtime opts) 4)
          keys (keys (:visits (:curiosity r)))
          firsts (set (map first keys))]
      (is (> (count firsts) 1)
          "distinct observations do not collapse to :default")
      (is (not-any? #{:default} firsts)))))

(deftest loop-terminal-reset-merges-over-initial-need-values
  (let [ep (atom 0)
        step-no (atom 0)
        env-inst (reify env/Env
                   (reset-env [_]
                     (swap! ep inc)
                     (reset! step-no 0)
                     (if (= 1 (long @ep))
                       {:features (long-array [0])
                        :need-values {:health 100.0 :ammo 10.0}}
                       {:features (long-array [1])
                        :need-values {:ammo 10.0}}))
                   (step-env [_ _]
                     (let [n (swap! step-no inc)]
                       (if (= 1 (long @ep))
                         (if (= 1 (long n))
                           {:observation
                            {:features (long-array [0])
                             :need-values {:health 60.0 :ammo 10.0}}
                            :reward 0.0 :done? false}
                           {:observation
                            {:features (long-array [0])
                             :need-values {:health 20.0 :ammo 10.0}}
                            :reward 0.0 :done? true})
                         {:observation
                          {:features (long-array [1])
                           :need-values {:ammo 10.0}}
                          :reward 0.0 :done? false}))))
        a0 (loop/make-agent
            env-inst {:groups [{:id :act :actions 2}]
                      :n-inputs 2 :seed 1
                      :policy {:eta 0.0 :tau 1.0}
                      :critic {:alpha 0.0 :gamma 0.0}})
        [a1 _] (loop/step! a0)
        [a2 _] (loop/step! a1)]
    (is (= 60.0 (get-in a1 [:values :health])))
    (is (= 100.0 (get-in a2 [:values :health]))
        "terminal reset restores initial health baseline instead of depleting")
    (is (= 10.0 (get-in a2 [:values :ammo])))
    (let [[a3 _] (loop/step! a2)]
      (is (= 100.0 (get-in a3 [:values :health]))
          "restored baseline persists into the new episode"))))

;; PARKED S1b-2 guard (do not test/modify src/holon/spatial/online.clj here):
;; rebuild-skip-masks uses `(dotimes [j (inc i) n] ...)`, which ignores the
;; third binding form and iterates j from 0 through i (setting diagonal
;; self-skip bits and duplicate pairs). When the parked path is unparked,
;; replace it with `(doseq [j (range (inc i) n)] ...)` and add a guarded test
;; asserting diagonal skip-mask bits clear and off-diagonal bits symmetric iff
;; the pair shares :rel-partners, :id-groups, or :id-roots.
