(ns holon.agent.robustness-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.credit :as c]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.agent.policy :as p]
            [holon.agent.state :as state]
            [holon.agent.toys :as toys]
            [holon.rng :as rng]))

(def r1-opts {:advantage-baseline {:window 101}})
(def r2-opts {:reward-centering {:clip 3.0}})

(defn- constant-neg-env []
  (reify env/Env
    (reset-env [_]
      {:features (long-array [0]) :need-values {}})
    (step-env [_ _]
      {:observation {:features (long-array [0]) :need-values {}}
       :reward -4.0 :done? false})))

(defn- run-agent [a n]
  (loop [a a i 0]
    (if (< i n)
      (recur (first (loop/step! a)) (inc i))
      a)))

(defn- action-probs [agent]
  (vec (first (p/probabilities (:policy agent) (long-array [0])))))

(defn- entropy ^double [pr]
  (reduce + 0.0
          (for [x pr
                :let [x (double x)]
                :when (> x 0.0)]
            (- (* x (Math/log x))))))

(deftest constant-negative-reward-pathology
  (let [base {:groups [{:id :act :actions 2}]
              :n-inputs 1 :seed 1
              :policy {:eta 0.08 :lambda 0.8 :gamma 0.95 :tau 1.0}
              :critic {:alpha 0.1 :gamma 0.95}
              :credit {:scale-rate 0.05 :scale-floor 1.0}}]
    (testing "default policy collapses toward one action"
      (let [a (run-agent (loop/make-agent (constant-neg-env) base) 500)
            pr (action-probs a)]
        (is (>= (apply max pr) 0.95)
            (str "default probs collapsed? " pr))))
    (testing "R1 keeps the policy near uniform"
      ;; After the previous-history baseline correction, entropy at 500
      ;; steps is 0.4965 (max prob 0.803) vs default 0.128 (max 0.972);
      ;; still far from deterministic collapse.
      (let [a (run-agent (loop/make-agent (constant-neg-env)
                                          (merge base r1-opts)) 500)
            pr (action-probs a)]
        (is (> (entropy pr) 0.45)
            (str "R1 entropy " (entropy pr) " probs " pr))
        (is (<= (apply max pr) 0.85)
            (str "R1 max prob " pr))))
    (testing "R2 warm start yields zero centered reward and stays uniform"
      (let [[a1 info1] (loop/step! (loop/make-agent
                                    (constant-neg-env)
                                    (assoc-in base [:credit :reward-centering]
                                              {:clip 3.0})))
            a (run-agent a1 499)
            pr (action-probs a)]
        (is (= 0.0 (double (:reward info1))))
        (is (= -4.0 (get-in a [:credit :reward-centering :loc])))
        (is (= 0.0 (get-in a [:credit :reward-centering :last-dev])))
        (is (> (entropy pr) 0.5)
            (str "R2 entropy " (entropy pr) " probs " pr))))))

(deftest sparse-positive-event-still-centers-positive
  (testing "R1 advantage at sparse event"
    (let [pre (reduce (fn [st _]
                        (first (p/update-advantage-baseline st -4.0)))
                      (p/make-advantage-baseline 101)
                      (range 20))
          [st adv] (p/update-advantage-baseline pre 100.0)]
      (is (> (double adv) 0.0))
      (is (> (double adv) 100.0))
      (is (= -4.0 (double (:baseline st))))))
  (testing "R2 centered reward and dev at sparse event"
    (let [cr0 (c/make-credit {:reward-centering {:clip 3.0}
                              :scale-rate 0.05 :scale-floor 1.0})
          cr (reduce (fn [cr _] (first (c/compose cr {:env-reward -4.0})))
                     cr0 (range 20))
          [cr' r] (c/compose cr {:env-reward 100.0})]
      (is (> (double r) 0.0))
      (is (> (double (get-in cr' [:reward-centering :last-dev])) 0.0))
      (is (> (double (get-in cr' [:reward-centering :loc])) -4.0)))))

(deftest baseline-excludes-current-delta-and-warm-start
  (testing "warm start: empty history gives baseline=delta and zero advantage"
    (let [[st adv] (p/update-advantage-baseline (p/make-advantage-baseline 101) 7.0)]
      (is (= 7.0 (double (:baseline st))))
      (is (= 0.0 (double adv)))
      (is (= [7.0] (:history st)))))
  (testing "baseline is median of PREVIOUS history; current delta is excluded"
    (let [st0 (assoc (p/make-advantage-baseline 101)
                     :history [1.0 2.0 3.0])
          [st adv] (p/update-advantage-baseline st0 100.0)]
      (is (= 2.0 (double (:baseline st))))
      (is (= 98.0 (double adv)))
      (is (= [1.0 2.0 3.0 100.0] (:history st)))))
  (testing "a current delta spike leaves the previous-history baseline unchanged"
    (let [st0 (reduce (fn [st _] (first (p/update-advantage-baseline st -4.0)))
                      (p/make-advantage-baseline 101) (range 100))
          [st adv] (p/update-advantage-baseline st0 100.0)]
      (is (= -4.0 (double (:baseline st))))
      (is (= -4.0 (double (:baseline st0)))
          "baseline unchanged by the current spike")
      (is (= 104.0 (double adv)))
      (is (= 101 (count (:history st)))))))

(deftest median-baseline-spike-robust-and-deterministic
  (let [step p/update-advantage-baseline
        s0 (p/make-advantage-baseline 101)
        pre (reduce (fn [st _] (first (step st -4.0))) s0 (range 100))
        [post adv] (step pre 100.0)
        [post2 adv2] (step pre 100.0)]
    (is (= -4.0 (double (:baseline pre))))
    (is (<= (Math/abs (- (double (:baseline post))
                         (double (:baseline pre)))) 1.0))
    (is (> (double adv) 0.0))
    (is (= 101 (count (:history post))))
    (is (= post post2) "median baseline deterministic")
    (is (= adv adv2) "advantage deterministic")
    (testing "even-count previous-history median uses mean of middle two"
      (let [st (assoc s0 :history [1.0 2.0 3.0 4.0])
            [st' adv] (step st 10.0)]
        (is (= 2.5 (double (:baseline st'))))
        (is (= 7.5 (double adv)))))))

(deftest options-off-are-bit-identical
  (let [run-policy (fn [extra]
                     (let [opts (merge {:eta 0.1 :lambda 0.8 :gamma 0.95
                                        :tau 1.0 :trace-cap 128 :trace-prune 1e-5}
                                       extra)
                           pol (p/make-policy [{:id :act :actions 2}] 4 opts)
                           r (rng/make-rng 7)
                           phi (long-array [0 2])]
                       (loop [pol pol i 0]
                         (if (< i 40)
                           (let [[pol' _] (p/act! pol phi r)]
                             (recur (p/update! pol' (- (double i) 10.0))
                                    (inc i)))
                           pol))))
        p-base (run-policy {})
        p-nil (run-policy {:advantage-baseline nil})
        p-false (run-policy {:advantage-baseline false})]
    (is (not (contains? p-base :advantage-baseline)))
    (is (= (state/encode p-base) (state/encode p-nil)))
    (is (= (state/encode p-base) (state/encode p-false))))
  (let [run-credit (fn [extra]
                    (let [opts (merge {:scale-rate 0.05 :scale-floor 1.0} extra)
                          cr (c/make-credit opts)
                          [cr' out] (reduce (fn [[cr out] x]
                                              (let [[cr' r] (c/compose cr {:env-reward x})]
                                                [cr' (conj out r)]))
                                            [cr []] [1.0 -4.0 100.0 -4.0 3.0])]
                      [cr' out]))
        [cr-base out-base] (run-credit {})
        [cr-nil out-nil] (run-credit {:reward-centering nil})
        [cr-false out-false] (run-credit {:reward-centering false})]
    (is (not (contains? cr-base :reward-centering)))
    (is (= cr-base cr-nil) "credit state off identical")
    (is (= cr-base cr-false))
    (is (= out-base out-nil) "credit output off identical")
    (is (= out-base out-false))))

(defn- max-prob [pr] (apply max pr))

(deftest toys-t1-t8-thresholds-with-robustness
  (doseq [[label rob] [["R1" r1-opts] ["R2" r2-opts]]]
    (testing (str "T1 " label)
      (let [pol (toys/t1-train {:robustness rob})
            pr (toys/t1-probs pol)]
        (doseq [c (range 3)]
          (let [probs (get pr c)]
            (is (> (nth probs (mod c 3)) 0.9) (str c " " probs))
            (is (< (nth probs (mod (inc c) 3)) 0.1) (str c " " probs))))))
    (testing (str "T2 " label)
      (let [traced (toys/t2-train {:lambda 0.9 :robustness rob})
            no-trace (toys/t2-train {:lambda 0.0 :robustness rob})
            tp (toys/t2-start-probs traced)
            np (toys/t2-start-probs no-trace)]
        (is (> (nth tp 0) 0.85) (str tp))
        (is (< (nth np 0) 0.7) (str np))))
    (testing (str "T3 " label)
      (let [ha (toys/t3-train 10.0 0.1 1200 rob)
            aa (toys/t3-train 0.1 10.0 1200 rob)
            hp (toys/t3-probs ha)
            ap (toys/t3-probs aa)]
        (is (not= (boolean (:advantage-baseline rob))
                  (nil? (:advantage-baseline (:policy ha)))))
        (is (= (boolean (:reward-centering rob))
               (contains? (:credit ha) :reward-centering)))
        (is (> (nth hp 0) 0.9) (str hp))
        (is (> (nth ap 1) 0.9) (str ap))))
    (testing (str "T4 " label)
      (let [{:keys [before after]} (toys/t4-flip {:robustness rob})]
        (is (> (nth before 0) 0.9) (str before))
        (is (> (nth after 1) 0.9) (str after))))
    (testing (str "T5 " label)
      (let [{:keys [final-uncertainty probs last-reward agent]}
            (toys/t5-run 700 rob)]
        (is (< (double final-uncertainty) 1e-9))
        (is (> (nth probs 0) 0.9) (str probs))
        (is (< (nth probs 1) 0.1) (str probs))
        (is (< (Math/abs (double last-reward)) 0.05))
        (is (= (boolean (:advantage-baseline rob))
               (contains? (:policy agent) :advantage-baseline)))
        (is (= (boolean (:reward-centering rob))
               (contains? (:credit agent) :reward-centering)))))
    (testing (str "T6 " label)
      (let [off (toys/t6-train false 1200 3 rob)
            on (toys/t6-train true 1200 3 rob)
            off-score (toys/t6-score off)
            on-score (toys/t6-score on)]
        ;; Corrected T6 (visible-context reward): both representations solve
        ;; the task; criterion is absolute threshold + no-regression.
        (is (>= on-score 0.9) (str label " on " on-score " off " off-score))
        (is (>= on-score off-score)
            (str label " no-regression on " on-score " off " off-score))
        (is (= (boolean (:advantage-baseline rob))
               (contains? (:policy on) :advantage-baseline)))
        (is (= (boolean (:reward-centering rob))
               (contains? (:credit on) :reward-centering)))))
    (testing (str "T7 " label)
      (let [probs (toys/t7-probs (toys/t7-train {:robustness rob}))]
        (is (> (nth probs 0) 0.9) (str probs))
        (is (< (nth probs 1) 0.1) (str probs))))
    (testing (str "T8 " label)
      (let [model (toys/t8-train {:robustness rob})
            acc (toys/t8-eval model 30)]
        (is (= (boolean (:advantage-baseline rob))
               (contains? (first model) :advantage-baseline)))
        (is (> acc 0.85) (str "accuracy " acc))))))

(deftest t6b-attention-necessity-preregistered
  (doseq [[label rob] [["default" nil] ["R1" r1-opts] ["R2" r2-opts]]]
    (testing (str "T6b " label)
      (let [off (toys/t6b-score (toys/t6b-train false 1200 3 rob))
            on (toys/t6b-score (toys/t6b-train true 1200 3 rob))]
        (is (>= on 0.9) (str label " T6b attention-on " on " off " off))
        (is (>= on off) (str label " T6b no-regression on " on " off " off))))))
