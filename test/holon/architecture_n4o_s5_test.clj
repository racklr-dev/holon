(ns holon.architecture-n4o-s5-test
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.attention :as attention]
            [holon.region.belief :as belief]
            [holon.sensorimotor.precision-attention :as precision]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]
            [holon.sweep :as sweep]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-7))

(defn- synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(defn- chan-schema []
  {:channel-id :seen :type :binary :K 2 :prior {:alpha 1.0 :beta 1.0}
   :support-bins [{:outcome 0} {:outcome 1}]})

(defn- precision-ctx []
  (let [pre (belief/make-channel-node (chan-schema))
        post (reduce (fn [n _] (belief/update-node n 1)) pre (range 10))]
    {:regions {:regions {:region:threat {:channels {:seen post}}}}
     :runtime {:regions {:regions {:region:threat
                                   {:channels {:seen pre}}}}}
     :sensory-observation {:block-order [:cam/tile-mean]}}))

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

(deftest continuous-precision-gain-gate-and-runtime-mapping
  (let [base (synthetic-opts)
        space (:feature-space base)
        features (vec (range (long (:n space))))
        gate (var-get (resolve 'holon.sensorimotor.runtime/gate-features))
        focus [:cam/tile-mean]
        hard (gate space features focus {:focus-gating? true})
        soft (gate space features focus {:focus-gating? true
                                         :precision-gain? true})]
    (is (< (count hard) (count features))
        "hard focus gating drops peripheral features")
    (is (= (set features) (set soft))
        "precision-gain path retains peripheral threat features without width change"))
  (let [ctx (precision-ctx)
        dao (var-get (resolve 'holon.sensorimotor.runtime/default-attention-opts))
        call (fn [cfg]
               (dao {:config cfg :ctx ctx :env-result {}
                     :reward 0.0 :credited 0.0 :curiosity? false
                     :outcome-goals {}}))
        off (call {})
        on (call {:precision-salience? true :precision-gain? true})
        pgf precision/gain-factor
        peo precision/efe-opts
        factor (pgf {:precision-gain? true} ctx)]
    (is (not (contains? off :precision-salience?)))
    (is (true? (:precision-salience? on)))
    (is (> (double (get-in on [:precision :region:threat])) 0.5))
    (is (pos? (double (get-in on [:surprise :region:threat]))))
    (is (> (double (get-in on [:precision :cam/tile-mean])) 0.5))
    (is (approx= 1.0 (pgf {} ctx)))
    (is (not (approx= 1.0 factor)))
    (is (< 0.1 (double factor) 2.0))
    (is (approx= 1.0 (double (:risk-weight (peo {} ctx {:risk-weight 1.0})))))
    (is (approx= factor (double (:risk-weight
                                 (peo {:precision-gain? true} ctx
                                      {:risk-weight 1.0})))))))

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

(deftest default-precision-flags-avoid-precision-resolution
  (let [base (synthetic-opts)
        orig requiring-resolve
        called (atom [])]
    (with-redefs [requiring-resolve
                  (fn [sym]
                    (when (str/includes? (str sym) "precision-attention")
                      (swap! called conj sym)
                      (throw (ex-info "unexpected precision resolve" {})))
                    (orig sym))]
      (is (some? (rt/step (rt/make-runtime base)))))
    (is (empty? @called)
        "default-off precision flags do not resolve precision-attention helpers"))
  (let [ctx (precision-ctx)
        orig requiring-resolve
        calls (atom 0)]
    (with-redefs [requiring-resolve
                  (fn [sym]
                    (when (str/includes? (str sym) "holon.region.belief")
                      (swap! calls inc))
                    (orig sym))]
      (precision/gain-factor {:precision-gain? true} ctx)
      (precision/gain-factor {:precision-gain? true} ctx))
    (is (<= (long @calls) 2)
        "belief precision helpers are cached once per process")))
