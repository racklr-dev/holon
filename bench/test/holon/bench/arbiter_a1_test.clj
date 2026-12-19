(ns holon.bench.arbiter-a1-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.arbiter-a1 :as a1]
            [holon.rng :as rng]))

(defn- approx?
  ([a b] (approx? a b 1e-9))
  ([a b tol] (< (Math/abs (- (double a) (double b))) (double tol))))

(defn- argmax-lowest [vals]
  (loop [a 1 bi 0 bv (double (nth vals 0))]
    (if (< a (count vals))
      (let [v (double (nth vals a))]
        (recur (inc a) (if (> v bv) a bi) (if (> v bv) v bv)))
      bi)))

(deftest a1-constants-matrices-arms-and-features
  (is (= [1 2 3 4 5] a1/seeds))
  (is (= [[0.95 0.50 0.10] [0.10 0.95 0.50]
          [0.50 0.10 0.95] [0.50 0.95 0.10]]
         a1/p1))
  (is (= [[0.10 0.50 0.95] [0.50 0.95 0.10]
          [0.95 0.10 0.50] [0.10 0.95 0.50]]
         a1/p2))
  (is (= ["bayes-arbiter" "bayes-no-forget" "bayes-greedy"
          "bayes-no-conjunction" "bayes-no-context" "bayes-no-need"
          "fixed-headroom-avg" "fixed-urgency" "myopic-oracle"]
         a1/arms))
  (let [s a1/arm-specs]
    (is (= {:type :arbiter :mode :full :feature-width 30
            :explore :thompson :tau 1.0 :forget 0.999
            :prior-var 0.01 :sigma2 0.02}
           (get s "bayes-arbiter")))
    (is (= 1.0 (get-in s ["bayes-no-forget" :forget])))
    (is (= :greedy (get-in s ["bayes-greedy" :explore])))
    (is (= 8 (get-in s ["bayes-no-conjunction" :feature-width])))
    (is (= :no-conjunction (get-in s ["bayes-no-conjunction" :mode])))
    (is (= 6 (get-in s ["bayes-no-context" :feature-width])))
    (is (= 5 (get-in s ["bayes-no-need" :feature-width])))
    (is (= :fixed-headroom (get-in s ["fixed-headroom-avg" :type])))
    (is (= :fixed-urgency (get-in s ["fixed-urgency" :type])))
    (is (= :myopic-oracle (get-in s ["myopic-oracle" :type]))))
  (testing "needs, buckets, context bits, and candidate feature indices"
    (is (approx? 0.0 (a1/D [1.0 1.0 1.0])))
    (is (approx? 0.25 (a1/D [0.5 1.0 1.0])))
    (is (= 0 (a1/bucket 0.0)))
    (is (= 1 (a1/bucket 0.2)))
    (is (= 3 (a1/bucket 0.79)))
    (is (= 4 (a1/bucket 0.80)))
    (is (= 4 (a1/bucket 1.0)))
    (is (= [0 0] (a1/context-bits 0)))
    (is (= [0 1] (a1/context-bits 1)))
    (is (= [1 0] (a1/context-bits 2)))
    (is (= [1 1] (a1/context-bits 3)))
    (let [h [0.8 0.4 0.2]]
      (is (= [0 5 7 27] (a1/candidate-features "bayes-arbiter" h 1 0)))
      (is (= [0 3 7 19] (a1/candidate-features "bayes-arbiter" h 1 1)))
      (is (= [0 2 7 15] (a1/candidate-features "bayes-arbiter" h 1 2)))
      (is (= {0 [0 5 7 27] 1 [0 3 7 19] 2 [0 2 7 15]}
             (a1/features-by-id "bayes-arbiter" h 1)))
      (is (= [0 5 6 7]
             (a1/candidate-features "bayes-no-conjunction" h 3 0)))
      (is (= [0 5 7]
             (a1/candidate-features "bayes-no-conjunction" h 1 0)))
      (is (= [0 5] (a1/candidate-features "bayes-no-context" h 1 0)))
      (is (= [0 8] (a1/candidate-features "bayes-no-need" h 3 0))))))

(deftest a1-environment-step-and-fixed-actions
  (testing "episode initial needs and deterministic RNG streams"
    (let [r1 (rng/make-rng 5) r2 (rng/make-rng 5)
          h1 (a1/start-episode r1) h2 (a1/start-episode r2)]
      (is (= h1 h2))
      (is (= 3 (count h1)))
      (is (every? #(and (>= % 0.55) (<= % 0.75)) h1))
      (is (not= (rng/state (rng/make-rng 5)) (rng/state r1)))))
  (testing "decay, success/failure, reward D(before)-D(after), critical flag"
    (let [r1 (rng/make-rng 7)
          p1mat (vec (repeat 4 [1.0 1.0 1.0]))
          h [0.6 0.5 0.4]
          s1 (a1/env-step h 1 2 p1mat r1)]
      (is (= [0.55 0.95 0.35] (:h s1)))
      (is (approx? (- (a1/D h) (a1/D [0.55 0.95 0.35])) (:reward s1)))
      (is (false? (:critical? s1)))
      (is (not= (rng/state (rng/make-rng 7)) (rng/state r1))))
    (let [r1 (rng/make-rng 9) r2 (rng/make-rng 9)
          pmat (vec (repeat 4 [0.5 0.5 0.5]))]
      (a1/env-step [0.6 0.5 0.4] 0 1 pmat r1)
      (a1/env-step [0.2 0.9 0.9] 2 1 pmat r2)
      (is (= (rng/state r1) (rng/state r2))
          "common random number draw consumed once per step"))
    (let [r (rng/make-rng 3)
          p0mat (vec (repeat 4 [0.0 0.0 0.0]))
          sf (a1/env-step [0.6 0.5 0.4] 1 0 p0mat r)]
      (is (= [0.55 0.45 0.35] (:h sf)))
      (is (approx? (- (a1/D [0.6 0.5 0.4]) (a1/D [0.55 0.45 0.35]))
                    (:reward sf))))
    (let [p0mat (vec (repeat 4 [0.0 0.0 0.0]))]
      (is (true? (:critical?
                  (a1/env-step [0.14 0.5 0.5] 0 0 p0mat (rng/make-rng 3)))))
      (is (false? (:critical?
                   (a1/env-step [0.15 0.5 0.5] 0 0 p0mat (rng/make-rng 3)))))))
  (testing "fixed-headroom, fixed-urgency, and myopic-oracle action rules"
    (is (= 1 (a1/fixed-urgency-action [0.4 0.2 0.7])))
    (is (= 0 (a1/fixed-urgency-action [0.4 0.4 0.7])))
    (let [h [0.6 0.3 0.8]
          hd (mapv #(max 0.0 (- (double %) 0.05)) h)
          val (fn [a]
                (let [hs (assoc hd a (min 1.0 (+ (double (nth hd a)) 0.5)))]
                  (- (a1/D h) (+ (* 0.5 (a1/D hs)) (* 0.5 (a1/D hd))))))
          vals (mapv val [0 1 2])]
      (is (= (argmax-lowest vals) (a1/fixed-headroom-action h))))
    (let [h [0.2 0.5 0.5]
          c 1
          expected (fn [P]
                     (let [hd (mapv #(max 0.0 (- (double %) 0.05)) h)
                           val (fn [a]
                                 (let [hs (assoc hd a (min 1.0 (+ (double (nth hd a)) 0.5)))
                                       p (get-in P [c a])]
                                   (- (a1/D h) (+ (* p (a1/D hs))
                                                  (* (- 1.0 p) (a1/D hd))))))
                           vals (mapv val [0 1 2])]
                       (argmax-lowest vals)))]
      (is (= (expected a1/p1) (a1/myopic-oracle-action h c a1/p1)))
      (is (= (expected a1/p2) (a1/myopic-oracle-action h c a1/p2))))))

(deftest a1-run-arm-shape-determinism-and-gates
  (testing "per-arm-per-seed result shape and determinism"
    (let [r1 (a1/run-arm-seed "fixed-urgency" 1)
          r2 (a1/run-arm-seed "fixed-urgency" 1)]
      (is (= r1 r2))
      (is (= "fixed-urgency" (:arm r1)))
      (is (= 1 (:seed r1)))
      (is (= 120 (count (get-in r1 [:training :returns]))))
      (is (= 12 (count (get-in r1 [:training :block-means]))))
      (is (number? (get-in r1 [:pre :mean-return])))
      (is (number? (get-in r1 [:post :mean-return])))
      (is (<= 0.0 (get-in r1 [:pre :critical-step-fraction]) 1.0))
      (is (<= 0.0 (get-in r1 [:post :critical-step-fraction]) 1.0)))
    (let [r (a1/run-arm-seed "bayes-greedy" 1)]
      (is (= "bayes-greedy" (:arm r)))
      (is (= 120 (count (get-in r [:training :returns]))))
      (is (= 12 (count (get-in r [:training :block-means]))))
      (is (number? (get-in r [:pre :mean-return])))))
  (testing "paired diff CI uses 10k resamples seed 20261217 and per-seed diffs"
    (let [c (a1/paired-diff-ci [2 3 4 5 6] [1 2 3 4 5])]
      (is (= [1 1 1 1 1] (:per-seed c)))
      (is (approx? 1.0 (:mean c)))
      (is (approx? 1.0 (:lo c)))
      (is (approx? 1.0 (:hi c)))
      (is (= 10000 (:reps c)))
      (is (= 20261217 (:seed c)))
      (is (= c (a1/paired-diff-ci [2 3 4 5 6] [1 2 3 4 5])))))
  (testing "gate logic passes and fails in the pre-registered directions"
    (let [mk-results (fn [overrides]
                       (into {}
                             (for [arm a1/arms]
                               [arm (vec (for [seed a1/seeds]
                                           (let [{:keys [pre post]}
                                                 (merge {:pre 10.0 :post 21.0}
                                                        (get overrides arm))]
                                             {:arm arm :seed seed
                                              :pre {:mean-return pre
                                                    :critical-step-fraction 0.1}
                                              :post {:mean-return post
                                                     :critical-step-fraction 0.1}
                                              :training {:returns (vec (repeat 120 0.0))
                                                         :block-means (vec (repeat 12 0.0))}}))])))]
          base {"bayes-arbiter" {:pre 10.0 :post 21.0}
                "fixed-headroom-avg" {:pre 8.0 :post 17.0}
                "bayes-no-context" {:pre 8.0 :post 19.0}
                "bayes-no-conjunction" {:pre 8.0 :post 19.0}
                "bayes-no-forget" {:pre 10.0 :post 19.0}
                "bayes-greedy" {:pre 9.0 :post 18.0}}
          g (a1/compute-gates (mk-results base))]
      (doseq [k [:g1 :g2 :g3 :g4]]
        (is (true? (get-in g [k :passed?])) (str k)))
      (is (true? (get-in g [:g1 :pre-vs-fixed-headroom :passed?])))
      (is (true? (get-in g [:g1 :pre-vs-no-context :passed?])))
      (is (true? (get-in g [:g2 :pre-vs-no-conjunction :passed?])))
      (is (true? (get-in g [:g3 :post-vs-no-forget :passed?])))
      (is (true? (get-in g [:g3 :pre-vs-no-forget :passed?])))
      (is (true? (get-in g [:g3 :post-vs-fixed-headroom :passed?])))
      (is (true? (get-in g [:g4 :post-vs-greedy :passed?])))
      (is (number? (get-in g [:g4 :pre-vs-greedy :mean])))
      (is (false? (get-in (a1/compute-gates
                           (mk-results {"fixed-headroom-avg" {:pre 10.0 :post 23.0}}))
                          [:g1 :passed?])))
      (is (false? (get-in (a1/compute-gates
                           (mk-results {"bayes-no-conjunction" {:pre 10.0 :post 19.0}}))
                          [:g2 :passed?])))
      (is (false? (get-in (a1/compute-gates
                           (mk-results {"bayes-no-forget" {:pre 10.5 :post 21.0}}))
                          [:g3 :passed?])
            "pre non-inferiority violates delta 0.02"))
      (is (false? (get-in (a1/compute-gates
                           (mk-results {"bayes-greedy" {:pre 9.0 :post 21.0}}))
                          [:g4 :passed?]))))))
