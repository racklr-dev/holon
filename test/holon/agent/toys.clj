(ns holon.agent.toys
  "Small in-process seek/avoid environments for the agent layers: contextual
  delayed seek/avoid (T1), delayed-credit T-maze (T2), contingency flip (T4),
  teacher feedback (T7) and TM cue-dependent context (T8). Domain-generic tests."
  (:require [holon.agent.credit :as credit]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.agent.policy :as p]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]
            [holon.sdr :as sdr]))

;; --- T1 contextual seek/avoid, delayed 3 steps -------------------------------------------

(defn- with-robustness-policy [opts robustness]
  (cond-> opts
    (:advantage-baseline robustness)
    (assoc :advantage-baseline (:advantage-baseline robustness))

    (:advantage-scale robustness)
    (assoc :advantage-scale (:advantage-scale robustness))))

(defn- with-robustness-credit [opts robustness]
  (cond-> opts
    (:reward-centering robustness)
    (assoc :reward-centering (:reward-centering robustness))

    (:channel-normalize robustness)
    (assoc :channel-normalize (:channel-normalize robustness))))

(defn- with-robustness-critic [opts policy-opts robustness]
  (cond-> opts
    (:critic robustness)
    (merge (:critic robustness))

    (:critic-lambda-from-policy? robustness)
    (assoc :lambda (:lambda policy-opts))))

(def t1-n-inputs 48)
(def t1-decoration 3)

(defn- t1-ctx-bits [c] (mapv #(+ (* 8 c) %) (range 4)))
(defn- t1-ctx-base [c] (long-array (t1-ctx-bits c)))
(defn- t1-phi [c r]
  (long-array (sort (distinct (concat (t1-ctx-bits c)
                                      (repeatedly 2 #(+ 32 (rng/next-int! r 16))))))))

(defn- t1-reward [c a]
  (cond
    (= a (mod c 3)) 1.0
    (= a (mod (inc c) 3)) -1.0
    :else 0.0))

(defn t1-train
  [{:keys [steps seed lambda eta gamma tau delay robustness]
    :or {steps 6000 seed 3 lambda 0.8 eta 0.05 gamma 0.95 tau 1.0 delay 3}}]
  (let [pol (p/make-policy [{:id :act :actions 3}] t1-n-inputs
                            (with-robustness-policy
                              {:eta eta :lambda lambda :gamma gamma :tau tau
                               :trace-cap 512 :trace-prune 1e-5}
                              robustness))
        r (rng/make-rng seed)]
    (loop [pol pol q [] i 0]
      (if (< i steps)
        (let [c (rng/next-int! r 3)
              [pol' out] (p/act! pol (t1-phi c r) r)
              a (first (:actions out))
              q (conj q [c a])
              [pol'' q'] (if (>= (count q) (inc delay))
                           (let [[pc pa] (first q)]
                             [(p/update! pol' (t1-reward pc pa))
                              (subvec q 1)])
                           [pol' q])]
          (recur pol'' q' (inc i)))
        pol))))

(defn t1-probs [pol]
  (into {}
        (for [c (range 3)]
          [c (vec (first (p/probabilities pol (t1-ctx-base c))))])))

;; --- T2 delayed-credit T-maze ------------------------------------------------------------

(defn t2-train
  [{:keys [trials seed lambda eta gamma tau robustness]
    :or {trials 800 seed 9 lambda 0.9 eta 0.15 gamma 1.0 tau 1.0}}]
  (let [pol (p/make-policy [{:id :act :actions 2}] 4
                            (with-robustness-policy
                              {:eta eta :lambda lambda :gamma gamma :tau tau
                               :trace-cap 64 :trace-prune 1e-5}
                              robustness))
        r (rng/make-rng seed)]
    (loop [pol pol i 0 start-a 0]
      (if (< i (* 4 trials))
        (let [k (mod i 4)
              [pol' out] (p/act! pol (long-array [k]) r)
              a (first (:actions out))
              [pol'' start-a'] (if (= k 0)
                                 [pol' a]
                                 (if (= k 3)
                                   [(p/update! pol' (if (= start-a 0) 1.0 -1.0))
                                    start-a]
                                   [pol' start-a]))]
          (recur pol'' (inc i) start-a'))
        pol))))

(defn t2-start-probs [pol]
  (vec (first (p/probabilities pol (long-array [0])))))

;; --- T4 contingency flip -----------------------------------------------------------------

(defn t4-flip
  [{:keys [phase1 phase2 seed eta lambda gamma tau robustness]
    :or {phase1 400 phase2 1200 seed 5 eta 0.08 lambda 0.7 gamma 0.95 tau 1.0}}]
  (let [phi (long-array [0 1])
        mk (fn [] (p/make-policy [{:id :act :actions 2}] 2
                                     (with-robustness-policy
                                       {:eta eta :lambda lambda :gamma gamma :tau tau
                                        :trace-cap 32 :trace-prune 1e-5}
                                       robustness)))
        r (rng/make-rng seed)
        reward (fn [best a] (if (= a best) 1.0 -1.0))
        train (fn [pol n best]
                (loop [pol pol i 0]
                  (if (< i n)
                    (let [[pol' out] (p/act! pol phi r)
                          a (first (:actions out))]
                      (recur (p/update! pol' (reward best a)) (inc i)))
                    pol)))
        p (train (mk) phase1 0)
        before (vec (first (p/probabilities p phi)))
        p' (train p phase2 1)
        after (vec (first (p/probabilities p' phi)))]
    {:before before :after after}))

;; --- T7 teacher feedback only ------------------------------------------------------------

(defn t7-train
  [{:keys [steps seed eta lambda gamma tau robustness]
    :or {steps 1800 seed 7 eta 0.1 lambda 0.7 gamma 0.9 tau 1.0}}]
  (let [pol (p/make-policy [{:id :act :actions 2}] 1
                            (with-robustness-policy
                              {:eta eta :lambda lambda :gamma gamma :tau tau
                               :trace-cap 32 :trace-prune 1e-5}
                              robustness))
        cr (credit/make-credit
            (with-robustness-credit
              {:w-drive 0.0 :w-env 0.0 :w-feedback 1.0
               :scale-rate 0.1 :scale-floor 1.0}
              robustness))
        r (rng/make-rng seed)
        phi (long-array [0])]
    (loop [pol pol cr cr i 0]
      (if (< i steps)
        (let [[pol' out] (p/act! pol phi r)
              a (first (:actions out))
              [cr' delta] (credit/compose cr {:feedback (if (= a 0) 1.0 -1.0)})]
          (recur (p/update! pol' delta) cr' (inc i)))
        pol))))

(defn t7-probs [pol]
  (vec (first (p/probabilities pol (long-array [0])))))

;; --- T8 cue-dependent context via temporal memory ----------------------------------------

(def t8-params
  {:column-count 64 :cells-per-column 4 :min-threshold 4
   :activation-threshold 4 :reduced-basal-threshold 4 :sample-size 10
   :initial-permanence 0.21 :connected-permanence 0.5
   :permanence-increment 0.1 :permanence-decrement 0.1 :seed 42})

(def t8-cue-a (long-array [0 1 2 3]))
(def t8-cue-b (long-array [8 9 10 11]))
(def t8-probe (long-array [24 25 26 27]))

(defn t8-train
  [{:keys [trials seed eta lambda gamma tau robustness]
    :or {trials 700 seed 11 eta 0.08 lambda 0.7 gamma 0.9 tau 1.0}}]
  (let [pol (p/make-policy [{:id :act :actions 2}] 256
                            (with-robustness-policy
                              {:eta eta :lambda lambda :gamma gamma :tau tau
                               :trace-cap 2048 :trace-prune 1e-5}
                              robustness))
        r (rng/make-rng seed)
        tm0 (reduce (fn [m i]
                      (-> m
                          (tm/compute (if (even? i) t8-cue-a t8-cue-b) nil nil true)
                          (tm/compute t8-probe nil nil true)))
                    (tm/sequence-memory t8-params) (range 20))]
    (loop [pol pol m tm0 i 0]
      (if (< i trials)
        (let [a? (even? i)
              m (-> m
                    (tm/compute (if a? t8-cue-a t8-cue-b) nil nil true)
                    (tm/compute t8-probe nil nil true))
              phi (tm/get-active-cells m)
              [pol' out] (p/act! pol phi r)
              a (first (:actions out))
              want (if a? 0 1)
              reward (if (= a want) 1.0 -1.0)]
          (recur (p/update! pol' reward) m (inc i)))
        [pol m]))))

(defn t8-eval
  "Accuracy over alternating cue/probe inference steps (no learning)."
  [[pol m] n]
  (loop [m m i 0 ok 0]
    (if (< i n)
      (let [a? (even? i)
            m (-> m
                  (tm/compute (if a? t8-cue-a t8-cue-b) nil nil false)
                  (tm/compute t8-probe nil nil false))
            phi (tm/get-active-cells m)
            probs ^doubles (first (p/probabilities pol phi))
            a (if (>= (aget probs 1) (aget probs 0)) 1 0)
            want (if a? 0 1)]
        (recur m (inc i) (if (= a want) (inc ok) ok)))
      (/ (double ok) (double n)))))

;; --- T3 goal switch: same environment, different need specs ------------------------------

(defn need-bandit-env
  "Two-action environment: action 0 moves health to 99, action 1 moves ammo to
  99; no extrinsic reward. Only the agent's need spec decides which is good."
  []
  (reify env/Env
    (reset-env [_]
      {:features (long-array [0])
       :need-values {:health 20.0 :ammo 20.0}})
    (step-env [_ action]
      (let [a (first action)
            vals (if (= a 0)
                   {:health 99.0 :ammo 20.0}
                   {:health 20.0 :ammo 99.0})]
        {:observation {:features (long-array [0]) :need-values vals}
         :reward 0.0 :done? false}))))

(defn t3-agent
  ([health-weight ammo-weight seed] (t3-agent health-weight ammo-weight seed nil))
  ([health-weight ammo-weight seed robustness]
   (let [health {:id :health :kind :physiological :setpoint 100.0
                 :range [95.0 100.0] :weight health-weight :exponent 2.0}
         ammo {:id :ammo :kind :supply :setpoint 100.0
               :range [95.0 100.0] :weight ammo-weight :exponent 2.0}
         credit (with-robustness-credit
                  {:scale-rate 0.05 :scale-floor 1.0} robustness)
         policy-opts (with-robustness-policy
                       {:eta 0.1 :lambda 0.7 :gamma 0.95 :tau 1.0} robustness)
         critic-opts (with-robustness-critic
                       {:gamma 0.0 :alpha 0.2} policy-opts robustness)]
     (loop/make-agent
      (need-bandit-env)
      {:groups [{:id :act :actions 2}]
       :n-inputs 1
       :needs [health ammo]
       :critic critic-opts
       :policy policy-opts
       :credit credit
       :seed seed}))))

(defn t3-train
  ([health-weight ammo-weight steps]
   (t3-train health-weight ammo-weight steps nil))
  ([health-weight ammo-weight steps robustness]
   (let [a (t3-agent health-weight ammo-weight 31 robustness)]
     (reduce (fn [a _] (first (loop/step! a))) a (range steps)))))

(defn t3-probs [agent]
  (vec (first (p/probabilities (:policy agent) (long-array [0])))))

;; --- T5 intrinsic only: uncertainty-reduction need, no extrinsic reward ------------------

(defn intrinsic-uncertainty-env
  "Action 0 reduces uncertainty by 0.05 toward 0; action 1 raises it by 0.02
  toward 1. Observation reports uncertainty as the only need value; there is
  no extrinsic reward."
  []
  (let [u (atom 1.0)]
    (reify env/Env
      (reset-env [_]
        (reset! u 1.0)
        {:features (long-array [0]) :need-values {:uncertainty @u}})
      (step-env [_ action]
        (let [a (first action)]
          (swap! u (fn [v]
                     (if (= a 0)
                       (max 0.0 (- v 0.01))
                       (min 1.0 (+ v 0.01)))))
          {:observation {:features (long-array [0])
                         :need-values {:uncertainty @u}}
           :reward 0.0 :done? false})))))

(defn t5-agent
  ([seed] (t5-agent seed nil))
  ([seed robustness]
   (let [uncertainty {:id :uncertainty :setpoint 0.0 :range [0.0 0.0]
                      :weight 50.0 :exponent 2.0}
         credit (with-robustness-credit
                  {:scale-rate 0.05 :scale-floor 1.0} robustness)
         policy-opts (with-robustness-policy
                       {:eta 0.3 :lambda 0.7 :gamma 0.95 :tau 1.0} robustness)
         critic-opts (with-robustness-critic
                       {:gamma 0.0 :alpha 0.05} policy-opts robustness)]
     (loop/make-agent
      (intrinsic-uncertainty-env)
      {:groups [{:id :act :actions 2}]
       :n-inputs 1
       :needs [uncertainty]
       :critic critic-opts
       :policy policy-opts
       :credit credit
       :seed seed}))))

(defn t5-run
  ([steps] (t5-run steps nil))
  ([steps robustness]
   (let [[a infos] (reduce (fn [[a infos] _]
                             (let [[a' info] (loop/step! a)]
                               [a' (conj infos info)]))
                           [(t5-agent 37 robustness) []] (range steps))]
    {:agent a
     :final-uncertainty (get-in a [:values :uncertainty])
     :probs (vec (first (p/probabilities (:policy a) (long-array [0]))))
     :last-reward (:reward (peek infos))})))

;; --- T6 attention ablation: contextual seek/avoid with many distractors ------------------

(defn- t6-obs [ctx step]
  (let [items (into {}
                    (for [i (range 16)]
                      [(keyword (str "d" i))
                       {:code (long-array [(+ 16 (mod (+ (* i 7) step 13) 48))])
                        :salience 0.01 :novelty 1.0}]))
        items (assoc items
                     (keyword (str "ctx" ctx))
                     {:code (long-array [ctx])
                      :salience 1.0 :novelty 1.0})]
    {:items items}))

(defn t6-env
  "Each step draws one of three contexts with fixed best/worst actions; the
  observation has the context item plus 16 low-salience distractor items.
  Reward is scored against the context the agent acted on (the visible
  observation), then the next context/observation is drawn (seed 23 stream
  preserved)."
  []
  (let [r (rng/make-rng 23)
        st (atom {:step 0 :ctx 0})
        reward-for (fn [ctx a]
                     (cond (= a (mod ctx 3)) 1.0
                           (= a (mod (inc ctx) 3)) -1.0
                           :else 0.0))]
    (reify env/Env
      (reset-env [_]
        (reset! st {:step 0 :ctx 0})
        (t6-obs 0 0))
      (step-env [_ action]
        (let [{:keys [step ctx]} @st
              i (inc (long step))
              reward (reward-for ctx (first action))
              next-ctx (rng/next-int! r 3)
              _ (reset! st {:step i :ctx next-ctx})]
          {:observation (t6-obs next-ctx i)
           :reward reward
           :done? false})))))

(defn t6-agent
  ([attention? seed] (t6-agent attention? seed nil))
  ([attention? seed robustness]
   (let [credit (with-robustness-credit
                  {:scale-rate 0.05 :scale-floor 1.0} robustness)
         policy-opts (with-robustness-policy
                       {:eta 0.1 :lambda 0.0 :gamma 0.95 :tau 1.0} robustness)
         critic-opts (with-robustness-critic
                       {:gamma 0.0 :alpha 0.02} policy-opts robustness)]
     (loop/make-agent
      (t6-env)
      {:groups [{:id :act :actions 3}]
       :n-inputs 64
       :attention (when attention?
                    {:budget 1 :fund 100.0
                     :bottom-up-rate 0.5
                     :wage-rate 0.2
                     :rent-rate 0.01
                     :lti-floor 0.0})
       :critic critic-opts
       :policy policy-opts
       :credit credit
       :seed seed}))))

(defn t6-score
  "Fraction of contexts whose greedy action is best."
  [agent]
  (let [pol (:policy agent)]
    (/ (reduce + (for [ctx (range 3)
                       :let [probs ^doubles (first (p/probabilities pol (long-array [ctx])))
                             a (if (> (aget probs 1) (aget probs 0))
                                 (if (> (aget probs 2) (aget probs 1)) 2 1)
                                 (if (> (aget probs 2) (aget probs 0)) 2 0))]
                       :when (= a ctx)]
                       1.0))
       (double 3))))

(defn t6-train
  ([attention? steps seed] (t6-train attention? steps seed nil))
  ([attention? steps seed robustness]
   (let [a (t6-agent attention? seed robustness)]
     (reduce (fn [a _] (first (loop/step! a))) a (range steps)))))

;; --- T6b attention necessity (pre-registered in docs/AGENT-RESULTS.md) -----------------

(defn- t6b-obs [ctx step]
  (let [base (into {} (for [c (range 3)]
                        [(keyword (str "d" c))
                         {:code (long-array [c])
                          :salience 0.1 :novelty 1.0}]))]
    {:items (assoc base
                   (keyword (str "ctx" ctx))
                   {:code (long-array [ctx])
                    :salience 1.0 :novelty 1.0})}))

(defn t6b-env
  "T6b: 3 contexts/actions, reward against visible/acted context, then draw
  next context (seed 23 stream). Distractors d0/d1/d2 have codes overlapping
  the context codes [0]/[1]/[2] at lower salience 0.1, so without attention
  the feature union is always [0 1 2] and context is unidentifiable."
  []
  (let [r (rng/make-rng 23)
        st (atom {:step 0 :ctx 0})
        reward-for (fn [ctx a]
                     (cond (= a (mod ctx 3)) 1.0
                           (= a (mod (inc ctx) 3)) -1.0
                           :else 0.0))]
    (reify env/Env
      (reset-env [_]
        (reset! st {:step 0 :ctx 0})
        (t6b-obs 0 0))
      (step-env [_ action]
        (let [{:keys [step ctx]} @st
              i (inc (long step))
              reward (reward-for ctx (first action))
              next-ctx (rng/next-int! r 3)
              _ (reset! st {:step i :ctx next-ctx})]
          {:observation (t6b-obs next-ctx i)
           :reward reward
           :done? false})))))

(defn t6b-agent
  ([attention? seed] (t6b-agent attention? seed nil))
  ([attention? seed robustness]
   (let [credit (with-robustness-credit
                  {:scale-rate 0.05 :scale-floor 1.0} robustness)
         policy-opts (with-robustness-policy
                       {:eta 0.1 :lambda 0.0 :gamma 0.95 :tau 1.0} robustness)
         critic-opts (with-robustness-critic
                       {:gamma 0.0 :alpha 0.02} policy-opts robustness)]
     (loop/make-agent
      (t6b-env)
      {:groups [{:id :act :actions 3}]
       :n-inputs 64
       :attention (when attention?
                    {:budget 1 :fund 100.0
                     :bottom-up-rate 0.5
                     :wage-rate 0.2
                     :rent-rate 0.01
                     :lti-floor 0.0})
       :critic critic-opts
       :policy policy-opts
       :credit credit
       :seed seed}))))

(defn t6b-score
  "Fraction of contexts whose greedy action is best (same scoring rule as T6)."
  [agent]
  (let [pol (:policy agent)]
    (/ (reduce + (for [ctx (range 3)
                       :let [probs ^doubles (first (p/probabilities pol (long-array [ctx])))
                             a (if (> (aget probs 1) (aget probs 0))
                                 (if (> (aget probs 2) (aget probs 1)) 2 1)
                                 (if (> (aget probs 2) (aget probs 0)) 2 0))]
                       :when (= a ctx)]
                       1.0))
       (double 3))))

(defn t6b-train
  ([attention? steps seed] (t6b-train attention? steps seed nil))
  ([attention? steps seed robustness]
   (let [a (t6b-agent attention? seed robustness)]
     (reduce (fn [a _] (first (loop/step! a))) a (range steps)))))
