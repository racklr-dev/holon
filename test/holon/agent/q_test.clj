(ns holon.agent.q-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.agent.q :as q]
            [holon.agent.state :as state]
            [holon.rng :as rng]))

(defn- arr= [a b]
  (and (= (alength ^doubles a) (alength ^doubles b))
       (every? true? (map (fn [i]
                            (< (Math/abs (- (aget ^doubles a (long i))
                                            (aget ^doubles b (long i)))) 1e-12))
                          (range (alength ^doubles a))))))

(defn- tr-val [q group-idx a f]
  (double (or (:v (q/trace-entry q group-idx a f)) 0.0)))

(deftest q-actor-creation-validation-and-epsilon
  (let [groups [{:id :turn :actions 3} {:id :fire :actions 2}]]
    (is (thrown? Exception (q/make-q-actor groups 8 {:epsilon 1.5})))
    (is (thrown? Exception (q/make-q-actor groups 8 {:lambda 1.2})))
    (let [qa (q/make-q-actor groups 8 {:rng-seed 7 :epsilon 1.0 :epsilon-min 0.2
                                       :epsilon-decay 0.9})
          phi (long-array [1 3])
          [qa1 a1] (q/act qa phi)
          [qa2 a2] (q/act qa1 phi)]
      (is (every? #(and (>= (long %) 0) (< (long %) 3)) (first (list a1 a2)))))
    (testing "epsilon decays per decision with floor and probabilities sum to 1"
      (let [qa (q/make-q-actor groups 8 {:rng-seed 7 :epsilon 0.5 :epsilon-min 0.2
                                         :epsilon-decay 0.9})
            [qa1 _] (q/act qa (long-array [1]))
            [qa2 _] (q/act qa1 (long-array [1]))]
        (is (< (Math/abs (- 0.45 (double (:epsilon qa1)))) 1e-12))
        (is (< (Math/abs (- 0.405 (double (:epsilon qa2)))) 1e-12))
        (let [ps (q/action-probabilities qa (long-array [1 4]))]
          (is (= 2 (count ps)))
          (is (every? #(< (Math/abs (- 1.0 (reduce + (vec %)))) 1e-12) ps)))))))

(deftest q-actor-full-qlambda-update-and-trace-reset
  (let [groups [{:id :turn :actions 2} {:id :fire :actions 2}]
        opts {:eta 0.1 :lambda 0.8 :gamma 0.95 :epsilon 0.0
              :epsilon-min 0.0 :epsilon-decay 1.0 :rng-seed 1}
        qa (q/make-q-actor groups 4 opts)
        phi1 (long-array [0 2]) phi2 (long-array [1 2])
        act [1 0]
        r 2.0
        q1 (q/update qa phi1 act r phi2 false)
        ;; manual reference: delta = 2 + .95*max(Q(phi2)) - Q_a(phi1) = 2
        ;; traces: chosen (turn1,fire0) active features 0,2 = 1; update W += eta*delta*trace
        g-turn (first (:groups q1))
        g-fire (second (:groups q1))
        w-turn ^doubles (:w g-turn)
        w-fire ^doubles (:w g-fire)]
    (is (= 1 (:step q1)))
    ;; phi1 has two active features, so eta/|phi| = 0.1/2 = 0.05 -> 0.1/bit
    (is (< (Math/abs (- 0.1 (aget w-turn (+ (* 1 4) 0)))) 1e-12))
    (is (< (Math/abs (- 0.1 (aget w-turn (+ (* 1 4) 2)))) 1e-12))
    (is (< (Math/abs (- 0.1 (aget w-fire (+ (* 0 4) 0)))) 1e-12))
    (is (< (Math/abs (- 0.1 (aget w-fire (+ (* 0 4) 2)))) 1e-12))
    (is (< (Math/abs (- 1.0 (tr-val q1 0 1 0))) 1e-12))
    (is (= #{[1 0] [1 2]} (set (q/trace-keys q1 0)))
        "sparse trace table stores only chosen action active features")
    (is (= #{[0 0] [0 2]} (set (q/trace-keys q1 1))))
    (let [q2 (q/update q1 phi2 [1 0] 1.0 (long-array [3]) false)]
      ;; both chosen actions are greedy at phi2, so traces decay by gamma*lambda
      ;; and active feature 2 on chosen actions gets +1
      (is (< (Math/abs (- 1.76 (tr-val q2 0 1 2))) 1e-12))
      (is (< (Math/abs (- 1.76 (tr-val q2 1 0 2))) 1e-12))
      (is (= 2 (:step q2))))
    (let [qclr (q/clear-traces q1)]
      (doseq [g (:groups qclr)]
        (is (= {} (:tr g)))))))

(deftest q-actor-watkins-trace-cut-on-exploratory-action
  (let [groups [{:id :a :actions 2}]
        opts {:eta 0.01 :lambda 0.8 :gamma 0.9 :epsilon 0.0
              :epsilon-min 0.0 :epsilon-decay 1.0 :rng-seed 1}
        phi (long-array [0])
        qa0 (q/make-q-actor groups 1 opts)
        w0 ^doubles (get-in qa0 [:groups 0 :w])]
    (aset w0 1 10.0) ; action 1 is strongly greedy
    (let [qa1 (q/update qa0 phi [1] 0.0 phi false)
          qa1-keys (set (q/trace-keys qa1 0))
          qa2 (q/update qa1 phi [1] 0.0 phi false)
          qa2-tr12 (tr-val qa2 0 1 0)
          w2 ^doubles (get-in qa2 [:groups 0 :w])
          w2-snap [(aget w2 0) (aget w2 1)]
          qa3 (q/update qa2 phi [0] 0.0 phi false)
          w3 ^doubles (get-in qa3 [:groups 0 :w])]
      ;; Trace tables are single-owner mutable state: snapshot values before
      ;; the next update (older q maps share trace table arrays).
      (is (= #{[1 0]} qa1-keys))
      (is (< (Math/abs (- 1.72 qa2-tr12)) 1e-9)
          "greedy action keeps decayed trace plus active feature")
      (is (= #{[0 0]} (set (q/trace-keys qa3 0)))
          "non-greedy action cuts all prior traces")
      (is (< (Math/abs (- 1.0 (tr-val qa3 0 0 0))) 1e-12))
      (is (= (nth w2-snap 1) (aget w3 1))
          "cut trace no longer updates the previous greedy action weight")
      (is (not= (nth w2-snap 0) (aget w3 0))))))

(deftest q-actor-sparse-trace-storage-bounds-work
  (let [groups [{:id :a :actions 3}]
        qa (q/make-q-actor groups 10000 {:eta 0.1 :rng-seed 1})
        q1 (q/update qa (long-array [7]) [0] 1.0 (long-array [9]) false)]
    (is (= 1 (q/trace-count q1 0))
        "trace table grows with visited features, not na*n-inputs")))

(deftest q-actor-seed-alias-and-eta-override
  (let [groups [{:id :a :actions 2}]
        q-seed (q/make-q-actor groups 2 {:rng-seed 7 :epsilon 1.0 :epsilon-min 1.0
                                         :epsilon-decay 1.0})
        q-alias (q/make-q-actor groups 2 {:seed 7 :epsilon 1.0 :epsilon-min 1.0
                                          :epsilon-decay 1.0})
        draws (fn [q n]
                (loop [q q i 0 out []]
                  (if (< i n)
                    (let [[q' acts] (q/act q (long-array [0]))]
                      (recur q' (inc i) (conj out acts)))
                    out)))]
    (is (= (draws q-seed 20) (draws q-alias 20))
        ":seed is accepted as a seed alias")
    (let [mk #(q/make-q-actor groups 1 {:eta 0.01 :epsilon 0.0 :epsilon-min 0.0
                                        :rng-seed 1})
          phi (long-array [0])
          q-base (q/update (mk) phi [1] 1.0 phi false)
          q-fast (q/update (mk) phi [1] 1.0 phi false {:eta 0.2})
          w-base ^doubles (get-in q-base [:groups 0 :w])
          w-fast ^doubles (get-in q-fast [:groups 0 :w])]
      (is (< (Math/abs (- 0.01 (aget w-base 1))) 1e-12))
      (is (< (Math/abs (- 0.2 (aget w-fast 1))) 1e-12)
          "update accepts an effective eta override"))))

(deftest q-actor-epsilon-mixing-ties-and-probabilities
  (let [groups [{:id :a :actions 3} {:id :b :actions 2}]
        phi (long-array [0])
        draws (fn [q n]
                (loop [q q i 0 out []]
                  (if (< i n)
                    (let [[q' acts] (q/act q phi)]
                      (recur q' (inc i) (conj out acts)))
                    out)))
        q0 (q/make-q-actor groups 1 {:epsilon 0.0 :epsilon-min 0.0
                                     :epsilon-decay 1.0 :rng-seed 1})]
    (testing "greedy ties pick lowest action index"
      (is (every? #(= [0 0] %) (draws q0 25))))
    (testing "epsilon=1 draws uniformly across every action"
      (let [qs (q/make-q-actor groups 1 {:epsilon 1.0 :epsilon-min 1.0
                                         :epsilon-decay 1.0 :rng-seed 9})
            out (draws qs 500)]
        (is (= #{0 1 2} (set (map first out))))
        (is (= #{0 1} (set (map second out))))))
    (testing "epsilon mixing probabilities and seeded draws favor greedy actions"
      (let [q (q/make-q-actor groups 1 {:epsilon 0.3 :epsilon-min 0.3
                                        :epsilon-decay 1.0 :rng-seed 9})
            wa ^doubles (get-in q [:groups 0 :w])
            wb ^doubles (get-in q [:groups 1 :w])]
        (aset wa 2 5.0)  ; group a action 2 (n-inputs 1)
        (aset wb 1 3.0)  ; group b action 1
        (let [ps (q/action-probabilities q phi)
              pa (vec (first ps))
              pb (vec (second ps))
              out (draws q 400)
              ga (count (filter #(= 2 (first %)) out))
              gb (count (filter #(= 1 (second %)) out))]
          (is (every? true? (map (fn [x e] (< (Math/abs (- x e)) 1e-12))
                                 pa [0.1 0.1 0.8])))
          (is (every? true? (map (fn [x e] (< (Math/abs (- x e)) 1e-12))
                                 pb [0.15 0.85])))
          (is (<= 260 ga 370))
          (is (<= 290 gb 390))
          (is (some #(not= 2 (first %)) out))
          (is (some #(not= 1 (second %)) out)))))))

(defn- const-env [reward done?]
  (reify env/Env
    (reset-env [_] {:features (long-array [0]) :need-values {}})
    (step-env [_ _]
      {:observation {:features (long-array [0]) :need-values {}}
       :reward reward :done? done?})))

(deftest q-actor-loop-composed-reward-and-done-trace-clear
  (let [opts {:groups [{:id :act :actions 2}] :n-inputs 1 :seed 1 :needs []
              :policy {:q-actor true :eta 0.1 :lambda 0.8 :gamma 0.95
                       :epsilon 0.0 :epsilon-min 0.0 :epsilon-decay 1.0
                       :rng-seed 17}
              :critic {:alpha 0.1 :gamma 0.0}
              :credit {:w-drive 0.0 :w-env 1.0 :w-feedback 0.0
                       :scale-rate 0.05 :scale-floor 1.0}
              :feature-fn (fn [_ _] (long-array [0]))}
        a0 (loop/make-agent (const-env 100.0 false) opts)
        [a1 i1] (loop/step! a0)
        q1 (:q-actor a1)
        g (first (:groups q1))
        w ^doubles (:w g)]
    (testing "Q target uses composed credit-scaled reward, not raw env reward"
      (is (< (Math/abs (- 100.0 (double (:env-reward i1)))) 1e-12))
      (is (< (Math/abs (- 20.0 (double (:reward i1)))) 1e-12))
      (is (< (Math/abs (- 2.0 (aget w 0))) 1e-12))
      (is (< (Math/abs (aget w 1)) 1e-12))
      (is (< (Math/abs (- 1.0 (tr-val q1 0 0 0))) 1e-12)))
    (testing "terminal step clears Q traces while retaining weights"
      (let [ad (loop/make-agent (const-env 1.0 true) opts)
            [ad1 id1] (loop/step! ad)
            gd (first (:groups (:q-actor ad1)))]
        (is (:done? id1))
        (is (some #(not (zero? (double %))) (:w gd)))
        (is (= {} (:tr gd)))))))

(deftest q-actor-default-off-bit-identical
  (let [base {:groups [{:id :act :actions 2}] :n-inputs 1 :seed 5 :needs []
              :critic {:alpha 0.1 :gamma 0.0}
              :credit {:scale-rate 0.05 :scale-floor 1.0}
              :feature-fn (fn [_ _] (long-array [0]))
              :policy {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0}}
        run (fn [policy]
              (loop [a (loop/make-agent (const-env 1.0 false)
                                        (assoc base :policy policy))
                     i 0 out []]
                (if (< i 25)
                  (let [[a' info] (loop/step! a)]
                    (recur a' (inc i)
                           (conj out [(:actions info) (:reward info)])))
                  [a out])))
        [a0 out0] (run {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0})
        [a1 out1] (run {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0
                        :q-actor false})]
    (is (nil? (:q-actor a0)))
    (is (nil? (:q-actor a1)))
    (is (= out0 out1))
    (is (= (mapv (fn [g] (vec (:weights g))) (:groups (:policy a0)))
           (mapv (fn [g] (vec (:weights g))) (:groups (:policy a1)))))))

(defn- approx-q [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest q-actor-tie-actions-do-not-cut-traces
  (let [groups [{:id :a :actions 3}]
        opts {:eta 0.1 :lambda 0.8 :gamma 0.9 :epsilon 0.0
              :epsilon-min 0.0 :epsilon-decay 1.0 :rng-seed 1}
        phi (long-array [0])
        qa0 (q/make-q-actor groups 1 opts)
        q1 (q/update qa0 phi [0] 0.0 phi false)
        q2 (q/update q1 phi [2] 1.0 phi false)
        g2 (get-in q2 [:groups 0])
        w2 ^doubles (:w g2)
        decay (* 0.9 0.8)]
    (is (= #{[0 0]} (set (q/trace-keys q1 0))))
    (is (contains? (set (q/trace-keys q2 0)) [0 0])
        "choosing a different tied action (qsa == max Q) does not cut traces")
    (is (contains? (set (q/trace-keys q2 0)) [2 0]))
    (is (approx-q (* decay 1.0) (tr-val q2 0 0 0)))
    (is (approx-q 1.0 (tr-val q2 0 2 0)))
    (is (approx-q (* 0.1 1.0 decay) (aget w2 (+ (* 0 1) 0)))
        "prior greedy action trace still contributes on an exact tie")
    (is (approx-q 0.1 (aget w2 (+ (* 2 1) 0))))
    (let [q4 (q/update q2 phi [1] 0.0 phi false)]
      (is (= #{[1 0]} (set (q/trace-keys q4 0)))
          "strict suboptimal action still cuts all prior traces"))))

(deftest q-actor-trace-table-capped-under-greedy-unit-decay
  (let [opts {:eta 0.01 :lambda 1.0 :gamma 1.0 :epsilon 0.0
              :epsilon-min 0.0 :epsilon-decay 1.0 :rng-seed 1
              :trace-cap 8}
        qa (q/make-q-actor [{:id :a :actions 2}] 10000 opts)
        q-def (q/make-q-actor [{:id :a :actions 2}] 8
                              {:epsilon 0.0 :epsilon-min 0.0})]
    (is (= 8 (:trace-cap qa)))
    (is (pos? (long (:trace-cap q-def))))
    (let [qfinal (reduce (fn [q f]
                           (q/update q (long-array [f]) [0] 0.0
                                     (long-array [f]) false))
                         qa (range 50))]
      (is (= 8 (q/trace-count qfinal 0))
          "gamma=lambda=1 greedy updates keep the sparse trace table capped")
      (is (every? (fn [[a f]] (= 1.0 (tr-val qfinal 0 a f)))
                  (q/trace-keys qfinal 0))))))

(defn- q-loop-opts [extra-policy extra]
  (merge {:groups [{:id :act :actions 2}]
          :n-inputs 1 :seed 5 :needs []
          :policy (merge {:q-actor true :eta 0.1 :lambda 0.8 :gamma 0.95
                          :epsilon 0.0 :epsilon-min 0.0 :epsilon-decay 1.0}
                         extra-policy)
          :critic {:alpha 0.0 :gamma 0.0}
          :credit {:w-drive 0.0 :w-env 1.0 :w-feedback 0.0
                   :scale-rate 0.0 :scale-floor 1.0}
          :feature-fn (fn [_ _] (long-array [0]))}
         extra))

(deftest loop-q-actor-seed-fallback-and-explicit-rng-seed-precedence
  (let [a-fallback (loop/make-agent (const-env 1.0 false) (q-loop-opts {} {}))
        a-explicit (loop/make-agent (const-env 1.0 false)
                                    (q-loop-opts {:rng-seed 77} {}))
        a-seed77 (loop/make-agent (const-env 1.0 false)
                                  (q-loop-opts {} {:seed 77}))
        run (fn [a n]
              (loop [a a i 0 out []]
                (if (< i n)
                  (let [[a' info] (loop/step! a)]
                    (recur a' (inc i) (conj out (:actions info))))
                  out)))]
    (is (= 5 (:rng-seed (:q-actor a-fallback)))
        "absent policy :rng-seed falls back to loop :seed")
    (is (= 77 (:rng-seed (:q-actor a-explicit)))
        "explicit policy :rng-seed is not clobbered by loop :seed")
    (is (= 77 (:rng-seed (:q-actor a-seed77))))
    (let [a-ex (loop/make-agent (const-env 1.0 false)
                                (q-loop-opts {:rng-seed 77 :epsilon 1.0
                                              :epsilon-min 1.0} {}))
          a-s77 (loop/make-agent (const-env 1.0 false)
                                 (q-loop-opts {:epsilon 1.0 :epsilon-min 1.0}
                                              {:seed 77}))]
      (is (= (run a-ex 12) (run a-s77 12))
          "explicit policy rng-seed drives the same action stream as loop seed"))))

(deftest loop-q-actor-uses-modulated-effective-eta
  (let [mk (fn [comp]
             (loop/make-agent
              (const-env 1.0 false)
              (q-loop-opts {:eta 0.1}
                           {:modulators {:emo_competence comp}
                            :critic {:alpha 0.5 :gamma 0.5}})))
        run1 (fn [a]
               (let [[a' info] (loop/step! a)
                     w ^doubles (get-in a' [:q-actor :groups 0 :w])]
                 [(aget w 0) (or (:v (q/trace-entry (:q-actor a') 0 0 0)) 0.0)
                  (:eta info)]))
        [w-full tr-full eta-full] (run1 (mk 0.5))
        [w-low tr-low eta-low] (run1 (mk 0.05))]
    (is (approx-q 0.1 (double eta-full)))
    (is (approx-q 0.025 (double eta-low))
        "emo_competence scales effective eta for the q actor")
    (is (approx-q 1.0 (double tr-full)))
    (is (approx-q 1.0 (double tr-low)))
    (is (approx-q (* 0.1 1.0) w-full))
    (is (approx-q (* 0.025 1.0) w-low)
        "q actor weight update uses the modulated eff-eta")))

(deftest loop-q-actor-skips-unused-critic-work-and-stats
  (let [opts (q-loop-opts {}
                          {:critic {:alpha 0.5 :gamma 0.5 :lambda 0.8}})
        a0 (loop/make-agent (const-env 1.0 false) opts)
        critic0 (state/encode (:critic a0))
        [a1 i1] (loop/step! a0)
        [a2 i2] (loop/step! a1)]
    (is (= critic0 (state/encode (:critic a1))))
    (is (= critic0 (state/encode (:critic a2)))
        "critic weights/traces/step untouched while q actor is active")
    (is (nil? (:delta i1)))
    (is (nil? (:v-s i1)))
    (is (nil? (:v-s2 i1)))
    (is (nil? (:group-stats i1)))
    (is (= 0.0 (double (:critic-trace-norm i1))))
    (is (= 0.0 (double (:critic-trace-norm i2))))
    (is (some? (:q-actor a2)))))

;; --- differential parity vs the original persistent-map Q reference --------------------

(defn- ref-q-values [g ^longs phi n]
  (let [na (long (:actions g))
        ^doubles w (:w g)
        out (double-array na)]
    (dotimes [a na]
      (let [off (* a n)]
        (aset out a (loop [i 0 acc 0.0]
                      (if (< i (alength phi))
                        (recur (inc i) (+ acc (aget w (+ off (aget phi i)))))
                        acc)))))
    out))

(defn- ref-q-trace-sort-key [[k e]]
  (let [aa (long (first k))
        ff (long (second k))]
    [(- (Math/abs (double (:v e 0.0)))) aa ff]))

(defn- ref-q-cap-traces [tr cap]
  (let [n (count tr)
        cap (long cap)]
    (if (<= n cap)
      tr
      (let [excess (- n cap)]
        (if (<= excess 4)
          (loop [m tr k (long excess)]
            (if (zero? k)
              m
              (let [worst (reduce (fn [best entry]
                                    (if (pos? (compare (ref-q-trace-sort-key entry)
                                                       (ref-q-trace-sort-key best)))
                                      entry
                                      best))
                                  (first m) m)]
                (recur (dissoc m (first worst)) (dec k)))))
          (into {} (take cap (sort-by ref-q-trace-sort-key tr))))))))

(defn- ref-q-update
  ([q phi action-indices reward next-phi done?]
   (ref-q-update q phi action-indices reward next-phi done? nil))
  ([q ^longs phi action-indices reward ^longs next-phi done? opts]
   (let [gamma (double (:gamma q))
         lam (double (:lambda q))
         eta (double (if (and opts (number? (:eta opts)))
                       (:eta opts)
                       (:eta q)))
         dec (* gamma lam)
         n (long (:n-inputs q))
         m (alength phi)
         norm (if (false? (:step-normalize? q)) 1.0 (max 1.0 (double m)))
         eta (if (== norm 1.0) eta (/ eta norm))
         t (inc (long (or (:step q) 0)))
         prune (double (or (:trace-prune q) 1e-12))
         cap (long (or (:trace-cap q) 4096))
         active (vec (distinct (for [i (range m)] (long (aget phi i)))))
         groups' (loop [gs (:groups q) acts action-indices out []]
                   (if (seq gs)
                     (let [g (first gs)
                           a (long (first acts))
                           ^doubles w (:w g)
                           old-tr (or (:tr g) {})
                           qs (ref-q-values g phi n)
                           qsa (aget qs a)
                           maxq (loop [ai 1 mx (aget qs 0)]
                                  (if (< ai (alength qs))
                                    (recur (inc ai) (Math/max mx (aget qs ai)))
                                    mx))
                           next-max (if done? 0.0
                                        (let [qs2 (ref-q-values g next-phi n)]
                                          (loop [ai 1 mx (aget qs2 0)]
                                            (if (< ai (alength qs2))
                                              (recur (inc ai) (Math/max mx (aget qs2 ai)))
                                              mx))))
                           delta (+ (double reward) (* gamma next-max) (- qsa))
                           cut? (< qsa maxq)
                           decayed (cond
                                     cut? {}
                                     (== dec 1.0) old-tr
                                     :else
                                     (into {}
                                           (for [[k e] old-tr
                                                 :let [gap (- t (long (:step e 0)))
                                                       factor (if (zero? gap) 1.0
                                                                  (Math/pow dec (double gap)))
                                                       v (* factor (double (:v e 0.0)))]
                                                 :when (> (Math/abs v) prune)]
                                             [k {:step t :v v}])))
                           updated (reduce (fn [tr f]
                                             (let [k [a f]
                                                   v (+ 1.0 (double (or (:v (get tr k)) 0.0)))]
                                               (assoc tr k {:step t :v v})))
                                           decayed active)]
                       (when (not= delta 0.0)
                         (let [step (* eta delta)]
                           (doseq [[k e] updated]
                             (let [aa (long (nth k 0))
                                   ff (long (nth k 1))
                                   idx (+ (* aa n) ff)]
                               (aset w idx (+ (aget w idx)
                                              (* step (double (:v e)))))))))
                       (let [stored (ref-q-cap-traces updated cap)]
                         (recur (next gs) (rest acts)
                                (conj out (assoc g :tr stored)))))
                     out))]
     (assoc q :step t :groups groups'))))

(defn- trace-snapshot-q [q group-idx]
  (into {}
        (for [k (q/trace-keys q group-idx)]
          (let [[a f] k
                e (q/trace-entry q group-idx a f)]
            [[(long a) (long f)] {:step (long (:step e)) :v (double (:v e))}]))))

(defn- ref-trace-snapshot-q [q group-idx]
  (let [tr (get-in q [:groups group-idx :tr])]
    (into {}
          (for [[[a f] e] tr]
            [[(long a) (long f)] {:step (long (:step e))
                                  :v (double (:v e 0.0))}]))))

(deftest sparse-traces-match-map-reference-parity
  (doseq [[label opts]
          [["qlambda+epsilon"
            {:eta 0.02 :lambda 0.8 :gamma 0.9 :epsilon 0.4 :epsilon-min 0.05
             :epsilon-decay 0.99 :rng-seed 31 :trace-cap 5 :trace-prune 1e-4}]
           ["unit-decay"
            {:eta 0.05 :lambda 1.0 :gamma 1.0 :epsilon 0.0 :epsilon-min 0.0
             :epsilon-decay 1.0 :rng-seed 7 :trace-cap 3 :trace-prune 0.0}]
           ["prune-cut"
            {:eta 0.1 :lambda 0.5 :gamma 0.5 :epsilon 0.2 :epsilon-min 0.1
             :epsilon-decay 1.0 :rng-seed 3 :trace-cap 4 :trace-prune 0.2}]]]
    (testing label
      (let [groups [{:id :a :actions 3} {:id :b :actions 2}]
            n 8
            real0 (q/make-q-actor groups n opts)
            ref0 (q/make-q-actor groups n opts)
            fr (rng/make-rng 404)]
        (loop [i 0 real real0 ref ref0]
          (when (< i 90)
            (let [k (+ 1 (rng/next-int! fr 4))
                  phi (long-array (sort (distinct (repeatedly k #(rng/next-int! fr n)))))
                  next-phi (long-array (sort (distinct (repeatedly k #(rng/next-int! fr n)))))
                  [real1 acts1] (q/act real phi)
                  [ref1 acts2] (q/act ref phi)
                  _ (is (= acts1 acts2) (str label " acts step " i))
                  _ (is (= (double (:epsilon real1)) (double (:epsilon ref1))))
                  _ (is (= (long (:steps real1)) (long (:steps ref1))))
                  reward (- (* 2.0 (rng/next-double! fr)) 1.0)
                  done? (zero? (mod (inc i) 17))
                  eta-override (when (zero? (mod i 3)) {:eta (+ 0.01 (* 0.02 (mod i 5)))})
                  real2 (q/update real1 phi acts1 reward next-phi done? eta-override)
                  ref2 (ref-q-update ref1 phi acts1 reward next-phi done? eta-override)]
              (is (= (vec (:w (first (:groups real2))))
                     (vec (:w (first (:groups ref2)))))
                  (str label " weights a step " i))
              (is (= (vec (:w (second (:groups real2))))
                     (vec (:w (second (:groups ref2)))))
                  (str label " weights b step " i))
              (is (= (trace-snapshot-q real2 0)
                     (ref-trace-snapshot-q ref2 0))
                  (str label " traces a step " i))
              (is (= (trace-snapshot-q real2 1)
                     (ref-trace-snapshot-q ref2 1))
                  (str label " traces b step " i))
              (recur (inc i) real2 ref2))))))))

(deftest q-cap-eviction-parity-both-paths
  (let [opts {:eta 0.01 :lambda 1.0 :gamma 1.0 :epsilon 0.0 :epsilon-min 0.0
              :epsilon-decay 1.0 :rng-seed 1 :trace-cap 2 :trace-prune 0.0}
        groups [{:id :a :actions 2}]
        real0 (q/make-q-actor groups 10 opts)
        ref0 (q/make-q-actor groups 10 opts)
        cases [[[0 1 2 3 4 5 6 7] [0] 1.0]   ; excess 6 > 4 fallback sort
               [[0 1] [0] 0.5]               ; excess 0 / small
               [[2 3] [0] 0.0]]]             ; excess 2 <= 4 remove-worst
    (reduce (fn [[real ref] [fs acts reward]]
              (let [phi (long-array fs)
                    next-phi (long-array [9])
                    [real1 _] (q/act real phi)
                    [ref1 _] (q/act ref phi)
                    real2 (q/update real1 phi acts reward next-phi false)
                    ref2 (ref-q-update ref1 phi acts reward next-phi false)]
                (is (= (trace-snapshot-q real2 0)
                       (ref-trace-snapshot-q ref2 0)))
                (is (= (vec (:w (first (:groups real2))))
                       (vec (:w (first (:groups ref2))))))
                [real2 ref2]))
            [real0 ref0] cases)))

;; --- read purity / ownership contract tests --------------------------------------------

(defn- snapshot-q-state [q]
  {:weights (mapv #(vec (:w %)) (:groups q))
   :traces (into {}
                 (for [g (:groups q)
                       :let [t (:tr g)]]
                   [(:id g)
                    (if (contains? t :n)
                      {:ids (vec (:ids t))
                       :lookup (vec (:lookup t))
                       :vals (vec (:vals t))
                       :ts (vec (:ts t))
                       :n (long (:n t))}
                      {})]))
   :rng (rng/state (:rng q))
   :steps (long (:steps q))
   :step (long (:step q))
   :epsilon (double (:epsilon q))})

(deftest q-read-functions-are-pure
  (let [q0 (q/make-q-actor [{:id :a :actions 3}] 8
                           {:eta 0.05 :lambda 0.8 :gamma 0.9
                            :epsilon 0.3 :rng-seed 5})
        phi (long-array [1 3])
        next-phi (long-array [2])
        [q1 acts] (q/act q0 phi)
        q2 (q/update q1 phi acts 0.5 next-phi false)
        before (snapshot-q-state q2)
        phi-before (vec phi)]
    (let [[[ka kf]] (q/trace-keys q2 0)]
      (is (some? (q/action-probabilities q2 phi)))
      (is (pos? (q/trace-count q2 0)))
      (is (q/trace-contains? q2 0 ka kf))
      (is (some? (q/trace-entry q2 0 ka kf))))
    (is (seq (q/trace-keys q2 0)))
    (is (= before (snapshot-q-state q2))
        "action-probabilities/trace inspection must not mutate q/weights/traces/rng")
    (is (= phi-before (vec phi)))
    (testing "clear-traces returns empty tables without mutating prior table"
      (let [q3 (q/clear-traces q2)]
        (is (zero? (q/trace-count q3 0)))
        (is (= before (snapshot-q-state q2)))
        (is (= (mapv #(vec (:w %)) (:groups q2))
               (mapv #(vec (:w %)) (:groups q3))))
        (is (= (:step q2) (:step q3)))
        (is (= (:epsilon q2) (:epsilon q3)))))
    (testing "documented single-owner aliasing: weights/traces arrays are shared"
      (let [w0 ^doubles (get-in q0 [:groups 0 :w])
            w2 ^doubles (get-in q2 [:groups 0 :w])]
        (is (identical? w0 w2) "weights array is single-owner mutable state")
        (is (= (rng/state (:rng q0)) (rng/state (:rng q2)))
            "act advances shared RNG state in place")))))

(defn- q-table->legacy-tables [q]
  (let [n (long (:n-inputs q))]
    (assoc q :groups
           (mapv (fn [g]
                   (let [t (:tr g)]
                     (assoc g :tr
                            (if (and t (contains? t :n))
                              (let [^longs ids (:ids t)
                                    ^longs ts (:ts t)
                                    ^doubles vals (:vals t)
                                    m (long (:n t))]
                                (into {}
                                      (for [i (range m)
                                            :let [key (aget ids i)
                                                  a (quot key n)
                                                  f (mod key n)]]
                                        [[a f] {:step (aget ts i)
                                                :v (aget vals i)}])))
                              t))))
                 (:groups q)))))

(deftest legacy-trace-maps-migrate-exactly
  (let [groups [{:id :g :actions 2}]
        mk #(q/make-q-actor groups 8 {:eta 0.1 :lambda 0.8 :gamma 0.9
                                      :epsilon 0.0 :epsilon-min 0.0 :rng-seed 7})
        phi (long-array [1 3])
        phi2 (long-array [2 4])
        step (fn [qa]
               (q/update qa phi [0] 1.0 phi2 false))
        q1 (step (step (mk)))
        q2 (step (step (mk)))
        legacy (q-table->legacy-tables q2)
        q2m (q/migrate-legacy-state legacy)]
    (is (every? #(not (contains? (:tr (first (:groups legacy))) %))
                [:ids :vals :ts :n]))
    (doseq [gidx [0] [a f] [[0 1] [0 3] [0 2] [0 4]]]
      (is (= (q/trace-entry q1 gidx a f)
             (q/trace-entry q2m gidx a f))))
    (is (= (vec (q/trace-keys q1 0)) (vec (q/trace-keys q2m 0))))
    (let [q1b (step q1)
          q2b (step q2m)]
      (doseq [[g1 g2] (map vector (:groups q1b) (:groups q2b))]
        (is (= (vec (:w g1)) (vec (:w g2)))))
      (is (= (vec (q/trace-keys q1b 0)) (vec (q/trace-keys q2b 0)))))))

(deftest q-actor-dense-sdr-normalizes-step-and-legacy-opt-out
  (let [groups [{:id :a :actions 2}]
        phi (long-array (range 40))
        qa (q/make-q-actor groups 40 {:eta 0.1 :lambda 0.8 :gamma 0.9
                                      :epsilon 0.0 :epsilon-min 0.0
                                      :epsilon-decay 1.0 :rng-seed 1})
        q1 (q/update qa phi [1] 1.0 (long-array []) true)
        w ^doubles (get-in q1 [:groups 0 :w])]
    (is (< (Math/abs (- (/ 0.1 40.0) (aget w (+ (* 1 40) 0)))) 1e-12)
        "dense Q step update scales eta by 1/|phi|")
    (is (< (Math/abs (- (/ 0.1 40.0) (aget w (+ (* 1 40) 39)))) 1e-12))
    (is (< (Math/abs (aget w (+ (* 0 40) 0))) 1e-12)))
  (let [groups [{:id :a :actions 2}]
        phi (long-array (range 40))
        qa (q/make-q-actor groups 40 {:eta 0.1 :lambda 0.8 :gamma 0.9
                                      :epsilon 0.0 :epsilon-min 0.0
                                      :epsilon-decay 1.0 :rng-seed 1
                                      :step-normalize? false})
        q1 (q/update qa phi [1] 1.0 (long-array []) true)
        w ^doubles (get-in q1 [:groups 0 :w])]
    (is (< (Math/abs (- 0.1 (aget w (+ (* 1 40) 0)))) 1e-12)
        "legacy opt-in preserves unscaled Q updates")
    (is (< (Math/abs (- 4.0 (reduce + (for [i (range 40)]
                                        (aget w (+ (* 1 40) i))))))
           1e-9))))
