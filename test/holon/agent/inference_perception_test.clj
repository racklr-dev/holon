(ns holon.agent.inference-perception-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.emission :as em]
            [holon.agent.inference :as inf]
            [holon.agent.inference-perception :as ip]
            [holon.agent.semimarkov :as sm]
            [holon.region.belief :as belief]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- approx-vec? [a b tol]
  (every? true? (map #(approx? %1 %2 tol) a b)))

(defn- trained-action-model []
  (let [m0 (belief/make-action-model
            {:actions 2 :states 3 :outcomes 2 :prior 1.0 :forget 1.0})]
    (reduce (fn [m [a s sp o]]
              (belief/action-model-update m a s sp o))
            m0
            [[0 0 1 0] [0 0 1 0] [0 0 2 0]
             [0 1 0 0] [0 1 2 0]
             [0 2 0 0] [0 2 1 0]
             [1 0 0 0] [1 1 1 0] [1 2 2 0]])))

(defn- emission-model []
  (em/make-model
   {:width 8 :alpha0 1.0 :beta0 2.0 :pi-emit 1.5 :kbar 3.0
    :states {:r0 {:n 4.0 :counts {0 2.0 1 1.0}}
             :r1 {:n 4.0 :counts {2 2.0 3 1.0}}
             :r2 {:n 2.0 :counts {4 1.0}}}}))

(deftest level0-log-psi-combines-emission-transition-and-channels
  (let [em (emission-model)
        states [:r0 :r1 :r2]
        bits [0 1 2]
        am (trained-action-model)
        prev-q {:r0 0.6 :r1 0.3 :r2 0.1}
        action 0
        floor 1.0e-12
        rows (mapv #(belief/transition-probs am action %) (range 3))
        pred (reduce (fn [acc [q row]]
                       (mapv (fn [a b] (+ (double a) (* (double q) (double b))))
                             acc row))
                     [0.0 0.0 0.0]
                     [[0.6 (nth rows 0)] [0.3 (nth rows 1)]
                      [0.1 (nth rows 2)]])
        expected (mapv (fn [i s]
                         (+ (* (em/sdr-precision em bits)
                               (em/log-likelihood em s bits))
                            (Math/log (Math/max floor (nth pred i)))))
                       (range 3) states)
        got (ip/level0-log-psi
             {:emission em :states states :bits bits
              :action-model am :action action :prev-q prev-q})
        bnode (reduce (fn [n o] (belief/update-node n o))
                      (belief/make-channel-node
                       {:channel-id :seen :type :binary :K 2
                        :prior {:alpha 1.0 :beta 1.0}
                        :support-bins [{:outcome 0} {:outcome 1}]})
                      [1 1 0])
        ch-extra (* 1.5 (em/channel-log-prob bnode 1))
        with-ch (ip/level0-log-psi
                 {:emission em :states states :bits bits
                  :action-model am :action action :prev-q prev-q
                  :channels {:seen bnode} :observations {:seen 1}
                  :weights {:seen 1.5}})]
    (is (approx-vec? expected got 1e-12))
    (is (approx-vec? (mapv #(+ (double %) ch-extra) expected)
                     with-ch 1e-12))
    (testing "state-specific channel maps override shared channels"
      (let [bnode2 (reduce (fn [n o] (belief/update-node n o))
                           (belief/make-channel-node
                            {:channel-id :seen :type :binary :K 2
                             :prior {:alpha 1.0 :beta 1.0}
                             :support-bins [{:outcome 0} {:outcome 1}]})
                           [0 0 0])
            out (ip/level0-log-psi
                 {:emission em :states states :bits bits
                  :action-model am :action action :prev-q prev-q
                  :channels-by-state {:r1 {:seen bnode2}}
                  :observations {:seen 0} :weights {:seen 1.0}})]
        (is (approx? (nth expected 0) (nth out 0) 1e-12))
        (is (approx? (+ (nth expected 1)
                        (em/channel-log-prob bnode2 0))
                     (nth out 1) 1e-12))
        (is (approx? (nth expected 2) (nth out 2) 1e-12))))))

(deftest observation-precision-is-external-and-state-independent
  (let [model (em/make-model
               {:width 8 :alpha0 1.0 :beta0 1.0 :pi-emit 1.0 :kbar 1.0
                :states {:expected {:n 20.0 :counts {1 19.0}}
                         :other {:n 20.0 :counts {2 19.0}}}})
        blocks [{:id :a :offset 0 :width 8}]
        states [:expected :other]
        bits [3]
        base {:emission model :states states :bits bits :blocks blocks}
        attenuation 0.25
        got (ip/level0-log-psi
             (assoc base :observation-precision attenuation))
        expected (mapv (fn [state]
                         (* attenuation
                            (em/sdr-precision model bits)
                            (double (get (em/block-log-likelihoods
                                          model state blocks bits) :a))))
                       states)]
    (is (approx-vec? expected got 1.0e-12))
    (is (not= got (ip/level0-log-psi base)))))

(defn- hazard-model []
  (let [m0 (sm/make-model
            {:outcomes 2 :states [:b0 :b1 :b2]
             :prior 1.0 :forget 1.0 :duration-prior {:shape 2.0 :rate 1.0}})]
    (-> m0
        (sm/set-local-options :b0 [:b1 :b2])
        (sm/set-local-options :b1 [:b0])
        (sm/set-local-options :b2 [:b0])
        (sm/observe-option :b0 (sm/stay-option-id :b0) :b0 0 1)
        (sm/observe-option :b0 (sm/stay-option-id :b0) :b0 0 1)
        (sm/update-transition :b0 (sm/reach-option-id :b0 :b1) :b1)
        (sm/update-transition :b0 (sm/reach-option-id :b0 :b1) :b1)
        (sm/update-transition :b0 (sm/reach-option-id :b0 :b1) :b1)
        (sm/update-transition :b0 (sm/reach-option-id :b0 :b2) :b2))))

(deftest semimarkov-hazard-prior-mixes-stay-and-transitions
  (let [model (hazard-model)
        states [:b0 :b1 :b2]
        {:keys [hazards phi]} (ip/semimarkov-hazard-matrix model states)
        row0 (get phi :b0)]
    (is (approx? 0.6 (ip/sojourn-hazard {:shape 2.0 :rate 3.0}) 1e-12))
    (is (approx? 0.6 (get hazards :b0) 1e-12)
        "hazard comes from Gamma-Poisson duration node rate/(shape+rate)")
    (is (approx? 0.4 (get row0 :b0) 1e-12))
    (is (approx? 0.4 (get row0 :b1) 1e-12)
        "exit counts smoothed by symmetric Dirichlet prior: (3+1)/(4+2)")
    (is (approx? 0.2 (get row0 :b2) 1e-12))
    (is (approx? 1.0 (reduce + 0.0 (vals row0)) 1e-12))
    (let [row1 (get phi :b1)]
      (is (approx? (+ (/ 1.0 3.0) 0.0) (get hazards :b1) 1e-12))
      (is (approx? (/ 2.0 3.0) (get row1 :b1) 1e-12))
      (is (approx? (/ 1.0 3.0) (get row1 :b0) 1e-12)))
    (doseq [s states]
      (is (approx? 1.0 (reduce + 0.0 (vals (get phi s))) 1e-12)))
    (testing "temporal log prior uses C-SM Markov hazard transition rows"
      (let [prev-q {:b0 0.7 :b1 0.2 :b2 0.1}
            expected (let [rows (mapv #(get phi %) states)]
                       (mapv (fn [s]
                               (Math/log (Math/max
                                          1.0e-12
                                          (reduce + 0.0
                                                  (for [[i p] (map-indexed vector states)]
                                                    (* (double (get prev-q p 0.0))
                                                       (double (get (nth rows i) s 0.0))))))))
                             states))
            got (ip/semimarkov-log-prior
                 {:semimarkov model :states states :prev-q prev-q})]
        (is (approx-vec? expected got 1e-12))))))

(deftest semimarkov-hazard-matrix-conditions-on-active-option
  (let [model0 (hazard-model)
        reach (sm/reach-option-id :b0 :b1)
        model (sm/update-duration model0 :b0 reach 4)
        states [:b0 :b1 :b2]
        {:keys [hazards phi]} (ip/semimarkov-hazard-matrix
                               model states reach)
        row (get phi :b0)]
    (is (approx? (/ 2.0 7.0) (get hazards :b0) 1e-12)
        "active reach option duration node replaces stay hazard")
    (is (approx? (/ 2.0 7.0) (double (get row :b1)) 1e-12)
        "active reach transition kernel exits to its observed target")
    (is (approx? (/ 5.0 7.0) (double (get row :b0)) 1e-12))
    (is (zero? (double (get row :b2 0.0)))
        "other reach options are not marginalized into the active kernel")
    (is (approx? (/ 1.0 3.0) (get hazards :b1) 1e-12)
        "non-active states keep their stay hazard")
    (testing "temporal prior forwards active option"
      (let [prev-q {:b0 1.0 :b1 0.0 :b2 0.0}
            got (ip/semimarkov-log-prior
                 {:semimarkov model :states states :prev-q prev-q
                  :active-option reach})]
        (is (= 3 (count got)))
        (is (approx? (Math/log (/ 5.0 7.0)) (double (nth got 0)) 1e-12))
        (is (approx? (Math/log (/ 2.0 7.0)) (double (nth got 1)) 1e-12))
        (is (< (double (nth got 2)) (Math/log 1.0e-9))
            "inactive reach exits are not folded into the active kernel")))))

(defn- two-level-model []
  (let [g [[0.8 0.1 0.1] [0.1 0.8 0.1]]]
    (inf/make-model {:sizes [3 2] :G [g] :precisions [1.0]})))

(defn- brute-two-level [model psi]
  (let [{:keys [log-Gtilde]} (inf/tree-bp model psi)
        tempered (first log-Gtilde)
        entries (for [c0 (range 3) c1 (range 2)]
                  [c0 c1 (+ (double (get-in psi [0 c0]))
                            (double (get-in psi [1 c1]))
                            (double (get-in tempered [c1 c0])))])
        logz (Math/log (reduce + 0.0 (map #(Math/exp (double (nth % 2))) entries)))]
    {:log-Z logz
     :marginals [(vec (for [c0 (range 3)]
                        (reduce + 0.0
                                (for [[a b lw] entries :when (= a c0)]
                                  (Math/exp (- (double lw) logz))))))
                 (vec (for [c1 (range 2)]
                        (reduce + 0.0
                                (for [[a b2 lw] entries :when (= b2 c1)]
                                  (Math/exp (- (double lw) logz))))))]
     :entries entries}))

(deftest tree-inference-integrates-emission-and-semimarkov-hazards
  (let [em (emission-model)
        sm (hazard-model)
        states [:r0 :r1 :r2]
        basins [:b0 :b1]
        am (trained-action-model)
        restarted (em/update em [0 1] {:r0 1.0})
        psi0 (ip/level0-log-psi
              {:emission restarted :states states :bits [0 1]
               :action-model am :action 0
               :prev-q {:r0 0.5 :r1 0.3 :r2 0.2}})
        psi1 (ip/semimarkov-log-prior
              {:semimarkov sm :states basins
               :prev-q {:b0 0.6 :b1 0.4}})
        model (two-level-model)
        res (inf/tree-bp model [psi0 psi1])
        brute (brute-two-level model [psi0 psi1])]
    (is (approx? (:log-Z brute) (:log-Z res) 1e-10))
    (is (approx-vec? (nth (:marginals brute) 0)
                     (nth (:marginals res) 0) 1e-10))
    (is (approx-vec? (nth (:marginals brute) 1)
                     (nth (:marginals res) 1) 1e-10))
    (testing "shuffled top-down coupling changes posterior/evidence"
      (let [shuffled (inf/make-model
                      {:sizes [3 2]
                       :G [[[0.1 0.8 0.1] [0.8 0.1 0.1]]]
                       :precisions [1.0]})
            res2 (inf/tree-bp shuffled [psi0 psi1])]
        (is (not (approx-vec? (nth (:marginals res) 1)
                              (nth (:marginals res2) 1) 1e-6)))
        (is (not (approx? (:log-Z res) (:log-Z res2) 1e-6)))))))

(deftest seed-coupling-counts-from-partition
  (let [partition {:micro->basin {:r0 :b0 :r1 :b0 :r2 :b1}}
        counts {:r0 {:r0 1.0 :r1 3.0}
                :r1 {:r0 2.0}
                :r2 {:r0 4.0}}
        seeded (ip/seed-coupling-counts partition [:r0 :r1 :r2]
                                         [:b0 :b1] counts)
        plain (ip/seed-coupling-counts partition [:r0 :r1 :r2] [:b0 :b1])
        model (inf/make-model
               {:sizes [3 2]
                :G [[[0.8 0.1 0.1] [0.1 0.8 0.1]]]
                :coupling-counts [seeded]})]
    (is (= {[0 0] 4.0 [0 1] 2.0 [1 2] 4.0} seeded))
    (is (= {[0 0] 1.0 [0 1] 1.0 [1 2] 1.0} plain))
    (is (= [seeded] (:coupling-counts model)))
    (is (= {} (ip/seed-coupling-counts
               {:micro->basin {:x :outside}} [:r0] [:b0])))))
