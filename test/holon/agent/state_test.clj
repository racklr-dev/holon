(ns holon.agent.state-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.agent.policy :as policy]
            [holon.agent.state :as state]
            [holon.agent.value :as value]
            [holon.store :as store]))

(def ^:private dcls (Class/forName "[D"))
(def ^:private jcls (Class/forName "[J"))

(defn- bit-array-equal? [a b]
  (and (= (class a) (class b))
       (cond
         (instance? dcls a)
         (and (= (alength ^doubles a) (alength ^doubles b))
              (every? true? (for [i (range (alength ^doubles a))]
                              (= (Double/doubleToLongBits (aget ^doubles a i))
                                 (Double/doubleToLongBits (aget ^doubles b i))))))
         (instance? jcls a)
         (and (= (alength ^longs a) (alength ^longs b))
              (every? true? (for [i (range (alength ^longs a))]
                              (= (aget ^longs a i) (aget ^longs b i)))))
         :else (= a b))))

(defn- bit-equal? [a b]
  (cond
    (and (instance? dcls a) (instance? dcls b)) (bit-array-equal? a b)
    (and (instance? jcls a) (instance? jcls b)) (bit-array-equal? a b)
    (map? a)
    (and (map? b)
         (= (set (keys a)) (set (keys b)))
         (every? (fn [k] (bit-equal? (get a k) (get b k))) (keys a)))
    (sequential? a)
    (and (sequential? b) (= (count a) (count b))
         (every? true? (map bit-equal? a b)))
    :else (= a b)))

(defn- make-stateful-env [st]
  (reify env/Env
    (reset-env [_]
      (reset! st {:n 0 :cue 0})
      {:items {:cue {:code (long-array [0]) :salience 1.0 :novelty 1.0}
               :noise {:code (long-array [4]) :salience 0.2 :novelty 1.0}}
       :features (long-array [0])
       :need-values {:health 50.0}})
    (step-env [_ action]
      (let [n (inc (long (:n @st)))
            cue (mod n 2)
            a (first action)
            reward (cond (= a cue) 1.0
                         (= a (mod (inc cue) 3)) -1.0
                         :else 0.0)]
        (swap! st assoc :n n :cue cue)
        {:observation
         {:items {:cue {:code (long-array [cue]) :salience 1.0 :novelty 1.0}
                  :noise {:code (long-array [(+ 4 (mod n 3))]) :salience 0.1
                          :novelty 1.0}}
          :features (long-array [cue])
          :need-values {:health (max 0.0 (- 100.0 (* 3.0 n)))}}
         :reward reward :done? false}))))

(defn- make-agent [st]
  (loop/make-agent
   (make-stateful-env st)
   {:groups [{:id :act :actions 3}]
    :n-inputs 16
    :needs [{:id :health :setpoint 100.0 :range [70.0 100.0]
             :weight 1.0 :exponent 2.0 :floor 0.0}]
    :attention {:budget 2 :fund 5.0 :sti 0.2}
    :modulators {:emo_resolution 0.8 :emo_competence 0.5}
    :policy {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0}
    :critic {:gamma 0.9 :alpha 0.05}
    :seed 123}))

(defn- run [agent n]
  (loop [a agent i 0 out []]
    (if (< i n)
      (let [[a' info] (loop/step! a)]
        (recur a' (inc i) (conj out {:actions (:actions info)
                                     :reward (:reward info)
                                     :focus (:focus info)
                                     :phi (vec (:phi info))})))
      [a out])))

(deftest agent-state-round-trip-mid-episode-bit-exact
  (let [st1 (atom {:n 0 :cue 0})
        a0 (make-agent st1)
        [a1 _] (run a0 7)
        a1 (loop/reinforce! a1 0.5)
        saved (state/agent-state a1)
        saved-edn (state/state->edn saved)
        env-state @st1
        [orig-after orig-log] (run a1 18)
        st2 (atom env-state)
        a2 (state/load-agent (state/edn->state saved-edn) (make-stateful-env st2))
        [restored-after restored-log] (run a2 18)]
    (is (= orig-log restored-log)
        "actions, rewards, focus and encoded features match step for step")
    (is (= @st1 @st2))
    (is (bit-equal? (state/agent-state orig-after)
                    (state/agent-state restored-after))
        "full agent state including policy/critic/attention/RNG is bit-exact")
    (is (bit-equal? (:weights (first (:groups (:policy orig-after))))
                    (:weights (first (:groups (:policy restored-after))))))
    (testing "state survives plain EDN text"
      (is (= saved (state/edn->state saved-edn))))
    (testing "state round-trips through a holon.store/ModelStore part"
      (let [ms (store/memory-store)]
        (is (nil? (state/load-agent! ms (make-stateful-env st2))))
        (state/save-agent! ms a1)
        (let [a3 (state/load-agent! ms (make-stateful-env st2))]
          (is (some? a3))
          (is (bit-equal? (state/agent-state a1)
                          (state/agent-state a3))))))
    (testing "bad format and missing feature-fn are rejected"
      (is (thrown? Exception (state/load-agent {:format :nope} (make-stateful-env st2))))
      (let [s (assoc saved :feature-fn? true)]
        (is (thrown? Exception (state/load-agent s (make-stateful-env st2))))))))

(deftest robustness-state-round-trip-mid-episode-bit-exact
  (let [st1 (atom {:n 0 :cue 0})
        opts {:groups [{:id :act :actions 3}]
              :n-inputs 16
              :needs [{:id :health :setpoint 100.0 :range [70.0 100.0]
                       :weight 1.0 :exponent 2.0 :floor 0.0}]
              :attention {:budget 2 :fund 5.0 :sti 0.2}
              :modulators {:emo_resolution 0.8 :emo_competence 0.5}
              :policy {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0}
              :critic {:gamma 0.9 :alpha 0.05}
              :credit {:scale-rate 0.05 :scale-floor 1.0
                       :reward-centering {:clip 3.0}}
              :advantage-baseline {:window 101}
              :seed 123}
        a0 (loop/make-agent (make-stateful-env st1) opts)
        [a1 _] (run a0 7)
        a1 (loop/reinforce! a1 0.5)
        saved (state/agent-state a1)
        saved-edn (state/state->edn saved)
        env-state @st1
        [orig-after orig-log] (run a1 18)
        st2 (atom env-state)
        a2 (state/load-agent (state/edn->state saved-edn) (make-stateful-env st2))
        [restored-after restored-log] (run a2 18)]
    (is (= orig-log restored-log))
    (is (= @st1 @st2))
    (is (bit-equal? (state/agent-state orig-after)
                    (state/agent-state restored-after)))
    (is (some? (get-in orig-after [:policy :advantage-baseline :baseline])))
    (is (pos? (count (get-in orig-after [:policy :advantage-baseline :history]))))
    (is (number? (get-in orig-after [:credit :reward-centering :loc])))
    (is (= 25 (long (get-in orig-after [:credit :reward-centering :samples]))))
    (testing "state survives plain EDN text with robustness state"
      (is (= saved (state/edn->state saved-edn))))
    (testing "state round-trips through ModelStore part"
      (let [ms (store/memory-store)]
        (state/save-agent! ms a1)
        (let [a3 (state/load-agent! ms (make-stateful-env st2))]
          (is (some? a3))
          (is (bit-equal? (state/agent-state a1)
                          (state/agent-state a3))))))))

(defn- legacy-policy-traces [policy]
  (let [traces (:traces policy)]
    (assoc policy :traces
           (into {}
                 (for [g (:groups policy)]
                   (let [id (:id g)
                         na (long (:actions g))
                         t (get traces id)]
                     [id (if (and t (contains? t :n))
                           (let [^longs ids (:ids t)
                                 ^longs ts (:ts t)
                                 ^doubles vals (:vals t)
                                 m (long (:n t))]
                             (into {}
                                   (for [i (range m)
                                         :let [f (aget ids i)
                                               off (* i na)]]
                                     [f {:step (aget ts i)
                                         :v (double-array
                                             (for [a (range na)]
                                               (aget vals (+ off a))))}])))
                           t)]))))))

(defn- legacy-critic-traces [critic]
  (let [t (:traces critic)]
    (if (and t (contains? t :n))
      (let [^longs ids (:ids t)
            ^longs ts (:ts t)
            ^doubles vals (:vals t)
            m (long (:n t))]
        (assoc critic :traces
               (into {}
                     (for [i (range m)]
                       [(aget ids i) {:step (aget ts i) :v (aget vals i)}]))))
      critic)))

(deftest legacy-v1-trace-state-loads-and-continues
  (let [st1 (atom {:n 0 :cue 0})
        opts {:groups [{:id :act :actions 3}]
              :n-inputs 16
              :needs [{:id :health :setpoint 100.0 :range [70.0 100.0]
                       :weight 1.0 :exponent 2.0 :floor 0.0}]
              :attention {:budget 2 :fund 5.0 :sti 0.2}
              :modulators {:emo_resolution 0.8 :emo_competence 0.5}
              :policy {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0}
              :critic {:gamma 0.9 :alpha 0.05 :lambda 0.8}
              :seed 123}
        a0 (loop/make-agent (make-stateful-env st1) opts)
        [a1 _] (run a0 7)
        a1 (loop/reinforce! a1 0.5)
        saved (state/agent-state a1)
        decoded (state/decode (:agent saved))
        legacy-agent (-> decoded
                         (update :policy legacy-policy-traces)
                         (update :critic legacy-critic-traces))
        legacy-saved (assoc saved :agent (state/encode legacy-agent))
        legacy-edn (state/state->edn legacy-saved)
        env-state @st1
        [orig-after orig-log] (run a1 18)
        st2 (atom env-state)
        a2 (state/load-agent (state/edn->state legacy-edn)
                             (make-stateful-env st2))
        [restored-after restored-log] (run a2 18)]
    (is (not (contains? (get-in legacy-agent [:policy :traces :act]) :n))
        "synthetic legacy state uses persistent map traces")
    (is (pos? (long (get-in a2 [:policy :traces :act :n])))
        "legacy policy traces migrated to table slots")
    (is (pos? (long (get-in a2 [:critic :traces :n])))
        "legacy critic traces migrated to table slots")
    (is (= orig-log restored-log)
        "continuing migrated legacy state matches uninterrupted original")
    (is (= @st1 @st2))
    (is (= (vec (:weights (:critic orig-after)))
           (vec (:weights (:critic restored-after))))
        "critic weights match after legacy migration")
    (doseq [f (range 16)]
      (is (= (value/trace-entry (:critic orig-after) f)
             (value/trace-entry (:critic restored-after) f))
          (str "critic trace " f)))
    (doseq [g [:act]
            f (range 16)]
      (is (= (policy/trace-entry (:policy orig-after) g f)
             (policy/trace-entry (:policy restored-after) g f))
          (str "policy trace " g " " f)))
    (is (= (mapv (fn [g] (vec (:weights g))) (:groups (:policy orig-after)))
           (mapv (fn [g] (vec (:weights g))) (:groups (:policy restored-after))))
        "policy weights match after legacy migration")))
