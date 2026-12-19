(ns holon.agent.q-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.agent.q :as q]
            [holon.rng :as rng]))

(defn- arr= [a b]
  (and (= (alength ^doubles a) (alength ^doubles b))
       (every? true? (map (fn [i]
                            (< (Math/abs (- (aget ^doubles a (long i))
                                            (aget ^doubles b (long i)))) 1e-12))
                          (range (alength ^doubles a))))))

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
        w-fire ^doubles (:w g-fire)
        tr-turn ^doubles (:tr g-turn)]
    (is (< (Math/abs (- 0.2 (aget w-turn (+ (* 1 4) 0)))) 1e-12))
    (is (< (Math/abs (- 0.2 (aget w-turn (+ (* 1 4) 2)))) 1e-12))
    (is (< (Math/abs (- 0.2 (aget w-fire (+ (* 0 4) 0)))) 1e-12))
    (is (< (Math/abs (- 0.2 (aget w-fire (+ (* 0 4) 2)))) 1e-12))
    (is (< (Math/abs (- 1.0 (aget tr-turn (+ (* 1 4) 0)))) 1e-12))
    (let [q2 (q/update q1 phi2 [0 1] 1.0 (long-array [3]) false)
          ;; traces decay by gamma*lambda then active features on chosen actions set 1
          tr-turn2 ^doubles (:tr (first (:groups q2)))
          tr-fire2 ^doubles (:tr (second (:groups q2)))]
      (is (< (Math/abs (- 0.76 (aget tr-turn2 (+ (* 1 4) 2)))) 1e-12))
      (is (< (Math/abs (- 1.0 (aget tr-fire2 (+ (* 1 4) 2)))) 1e-12)))
    (let [qclr (q/clear-traces q1)]
      (doseq [g (:groups qclr)
              x (:tr g)]
        (is (zero? (double x)))))))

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
        g (first (:groups (:q-actor a1)))
        w ^doubles (:w g)
        tr ^doubles (:tr g)]
    (testing "Q target uses composed credit-scaled reward, not raw env reward"
      (is (< (Math/abs (- 100.0 (double (:env-reward i1)))) 1e-12))
      (is (< (Math/abs (- 20.0 (double (:reward i1)))) 1e-12))
      (is (< (Math/abs (- 2.0 (aget w 0))) 1e-12))
      (is (< (Math/abs (aget w 1)) 1e-12))
      (is (< (Math/abs (- 1.0 (aget tr 0))) 1e-12)))
    (testing "terminal step clears Q traces while retaining weights"
      (let [ad (loop/make-agent (const-env 1.0 true) opts)
            [ad1 id1] (loop/step! ad)
            gd (first (:groups (:q-actor ad1)))]
        (is (:done? id1))
        (is (some #(not (zero? (double %))) (:w gd)))
        (is (every? zero? (map double (:tr gd))))))))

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
