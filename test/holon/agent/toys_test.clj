(ns holon.agent.toys-test
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is]]
            [holon.agent.env :as env]
            [holon.agent.policy :as p]
            [holon.agent.toys :as toys]
            [holon.rng :as rng]))

(defn- t6-visible-ctx [obs]
  (let [k (->> (keys (:items obs))
               (map name)
               (filter #(str/starts-with? % "ctx"))
               (first))]
    (parse-long (subs k 3))))

(deftest t1-contextual-seek-avoid-with-delayed-reward
  (let [pol (toys/t1-train {})
        pr (toys/t1-probs pol)]
    (doseq [c (range 3)]
      (let [best (mod c 3)
            worst (mod (inc c) 3)
            probs (get pr c)]
        (is (> (nth probs best) 0.9)
            (str "context " c " best " best " probs " probs))
        (is (< (nth probs worst) 0.1)
            (str "context " c " worst " worst " probs " probs))))))

(deftest t2-delayed-credit-needs-traces
  (let [no-trace (toys/t2-start-probs (toys/t2-train {:lambda 0.0}))
        traced (toys/t2-start-probs (toys/t2-train {:lambda 0.9}))]
    (is (> (nth traced 0) 0.85) (str "lambda>0 " traced))
    (is (< (nth no-trace 0) 0.7) (str "lambda=0 " no-trace))))

(deftest t4-contingency-flip-relearns
  (let [{:keys [before after]} (toys/t4-flip {})]
    (is (> (nth before 0) 0.9) (str "before " before))
    (is (> (nth after 1) 0.9) (str "after " after))))

(deftest t7-teacher-feedback-only-learns
  (let [probs (toys/t7-probs (toys/t7-train {}))]
    (is (> (nth probs 0) 0.9) (str probs))
    (is (< (nth probs 1) 0.1) (str probs))))

(deftest t8-cue-dependent-context-with-tm-memory
  (let [model (toys/t8-train {})
        acc (toys/t8-eval model 30)]
    (is (> acc 0.85) (str "accuracy " acc))))

(deftest t3-goal-switch-follows-need-spec
  (let [health-agent (toys/t3-train 10.0 0.1 1200)
        ammo-agent (toys/t3-train 0.1 10.0 1200)
        hp (toys/t3-probs health-agent)
        ap (toys/t3-probs ammo-agent)]
    (is (> (nth hp 0) 0.9) (str "health spec " hp))
    (is (> (nth ap 1) 0.9) (str "ammo spec " ap))))

(deftest t5-intrinsic-uncertainty-only-explores-then-stops
  (let [{:keys [final-uncertainty probs last-reward]} (toys/t5-run 700)]
    (is (< (double final-uncertainty) 1e-9))
    (is (> (nth probs 0) 0.9) (str probs))
    (is (< (nth probs 1) 0.1) (str probs))
    (is (< (Math/abs (double last-reward)) 0.05))))

(deftest t6-env-rewards-visible-context-oracle
  (let [e (toys/t6-env)
        rewards (loop [obs (env/reset-env e) i 0 acc []]
                  (if (< i 24)
                    (let [ctx (t6-visible-ctx obs)
                          res (env/step-env e [(mod ctx 3)])]
                      (recur (:observation res) (inc i)
                             (conj acc (double (:reward res)))))
                    acc))
        hits (count (filter #(= 1.0 %) rewards))]
    (is (>= hits 23)
        (str "visible-context oracle +1 count " hits "/24, rewards "
             (pr-str (mapv #(Math/round %) rewards))))))

(deftest t6-attention-ablation
  (let [off (toys/t6-train false 1200 3)
        on (toys/t6-train true 1200 3)
        off-score (toys/t6-score off)
        on-score (toys/t6-score on)]
    ;; Corrected T6: both representations solve the task; attention benefit
    ;; is not established (T6b is the pre-registered attention-necessity task).
    (is (>= on-score 0.9) (str "attention on " on-score " off " off-score))
    (is (>= on-score off-score)
        (str "attention no-regression on " on-score " off " off-score))))
