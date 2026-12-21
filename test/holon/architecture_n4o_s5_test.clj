(ns holon.architecture-n4o-s5-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.attention :as attention]
            [holon.sweep :as sweep]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-7))

(deftest precision-gain-and-kl-surprise-helpers
  (let [uniform [0.5 0.5]
        peaked [0.95 0.05]]
    (is (approx= 0.0 (attention/kl-surprise uniform uniform)))
    (is (> (double (attention/kl-surprise uniform peaked)) 0.4))
    (is (> (double (attention/kl-surprise peaked uniform)) 0.4))
    (is (thrown? Exception (attention/kl-surprise [1.0 -1.0] uniform)))
    (is (thrown? Exception (attention/kl-surprise [1.0] uniform)))
    (is (approx= 0.1 (attention/precision-gain 0.0 0.0)))
    (is (approx= 1.0 (attention/precision-gain 1.0 0.0)))
    (is (> (double (attention/precision-gain 1.0 0.5))
           (double (attention/precision-gain 0.5 0.5))))
    (is (> (double (attention/precision-gain 0.5 1.0))
           (double (attention/precision-gain 0.5 0.1))))
    (is (<= (double (attention/precision-gain 1.0 100.0)) 2.0))
    (let [base {:a 0.4 :b 0.4}
          scaled (attention/precision-salience-map
                  base {:a 1.0 :b 0.0} {:a 0.0 :b 0.0})]
      (is (approx= 0.4 (get scaled :a)))
      (is (approx= 0.04 (get scaled :b))))))

(deftest precision-salience-attention-retains-peripheral-threat-and-conserves-sti
  (let [base (attention/make-attention
              [:center :peripheral]
              {:sti 0.0 :fund 10.0 :budget 1 :bottom-up-rate 1.0
               :rent-rate 0.0 :diffusion-rate 0.0 :hebbian-rate 0.0
               :wage-rate 0.0 :lti-floor 0.0 :salience-rate 0.0
               :assoc-rate 0.0})
        base-total (attention/total-sti base)
        common {:salience {:center 0.8 :peripheral 0.2}
                :novelty {:center 1.0 :peripheral 1.0}
                :drives {} :reward 0.0}
        [off-a off-info] (attention/cycle base common)
        [on-a on-info] (attention/cycle
                        base (assoc common
                                    :precision-salience? true
                                    :precision {:center 0.1 :peripheral 0.98}
                                    :surprise {:center 0.0 :peripheral 2.0}))]
    (is (= [:center] (:focus off-info)))
    (is (= [:peripheral] (:focus on-info))
        "precision-salience lifts the peripheral threat into focus")
    (is (approx= base-total (attention/total-sti off-a)))
    (is (approx= base-total (attention/total-sti on-a))
        "precision salience preserves conserved STI accounting")
    (is (> (double (get-in on-a [:items :peripheral :observed-salience]))
           (double (get-in on-a [:items :center :observed-salience])))
        "precision surprise boosts the peripheral threat salience")))

(deftest sweep-on-off-placebo-paired-bootstrap
  (let [configs [{:mode :off} {:mode :on} {:mode :placebo}]
        sw (sweep/run-sweep
            {:configs configs :seeds [1 2 3]
             :run-fn (fn [config seed]
                       (let [m (:mode config)
                             gain (case m :on 0.25 :placebo 0.05 0.0)
                             threat (case m :on 0.9 :placebo 0.2 0.3)]
                         {:metrics {:reward (+ gain (* 0.01 (double seed)))
                                    :threat-retention
                                    (+ threat (* 0.005 (double seed)))}}))})
        sum (sweep/summarize-sweep
             sw {:primary-metric :reward
                 :metrics [:reward :threat-retention]
                 :baseline-config {:mode :off}
                 :seed 20261217 :reps 100})
        key-of #(pr-str (sorted-map :mode %))]
    (is (= 9 (count (:results sw))))
    (is (= 3 (count (:configs sum))))
    (is (:baseline? (get-in sum [:comparisons (key-of :off)])))
    (is (contains? (:comparisons sum) (key-of :on)))
    (is (contains? (:comparisons sum) (key-of :placebo)))
    (is (> (double (get-in sum [:configs (key-of :on) :mean]))
           (double (get-in sum [:configs (key-of :off) :mean]))))
    (let [cmp (get-in sum [:comparisons (key-of :on)])]
      (is (contains? cmp :diff))
      (is (contains? cmp :ci)))))
