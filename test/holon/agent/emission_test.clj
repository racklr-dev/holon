(ns holon.agent.emission-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.emission :as em]
            [holon.region.belief :as belief]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- bit-rate [model node j]
  (let [a (double (:alpha0 model))
        b (double (:beta0 model))
        n (double (:n node))]
    (/ (+ a (double (get (:counts node) (long j) 0.0)))
       (+ a b n))))

(defn- dense-log-likelihood [model state bits]
  (let [node (em/state-node model state)
        active (set (map long bits))]
    (reduce + 0.0
            (for [j (range (long (:width model)))
                  :let [p (double (bit-rate model node j))]]
              (Math/log (if (contains? active j) p (- 1.0 p)))))))

(deftest log-likelihood-matches-dense-product-and-novelty
  (let [model (em/make-model
               {:width 16 :alpha0 1.0 :beta0 3.0
                :states {:a {:n 5.0 :counts {1 3.0 4 1.0 9 2.0}}
                         :b {:n 2.0 :counts {2 2.0}}}})
        bits [1 4 7 15]
        ll-a (em/log-likelihood model :a bits)
        ll-b (em/log-likelihood model :b bits)
        ll-c (em/log-likelihood model :c bits)
        nov (em/novelty-log-likelihood model bits)
        all (em/log-likelihoods model [:a :b :c] bits)]
    (is (approx? (dense-log-likelihood model :a bits) ll-a 1e-10))
    (is (approx? (dense-log-likelihood model :b bits) ll-b 1e-10))
    (is (approx? (dense-log-likelihood model :c bits) ll-c 1e-10))
    (is (approx? (dense-log-likelihood model :c bits) nov 1e-10))
    (is (approx? 0.25 (em/prior-rate model) 1e-12))
    (is (approx? ll-a (get all :a) 1e-12))
    (is (approx? ll-c (get all :c) 1e-12))
    (is (approx? (em/baseline-Z model 5.0 {1 3.0 4 1.0 9 2.0})
                 (get-in (em/state-node model :a) [:Z]) 1e-12))
    (testing "wide sparse universe remains O(|x|) and finite"
      (let [wide (em/make-model
                  {:width 100000 :alpha0 1.0 :beta0 9.0
                   :states {:s {:n 4.0 :counts {3 2.0 99999 1.0}}}})
            ll (em/log-likelihood wide :s [3 50 99999])]
        (is (and (== (double ll) (double ll))
                 (< (Math/abs (double ll)) Double/POSITIVE_INFINITY))))
      (is (thrown? Exception (em/log-likelihood model :a [16])))
      (is (thrown? Exception (em/log-likelihood model :a [-1]))))))

(deftest redundancy-scaled-sdr-precision-and-channel-potentials
  (let [model (em/make-model {:width 8 :pi-emit 2.4 :kbar 3.0})
        default-pi-model (em/make-model {:width 8 :pi-emit 1.5})]
    (is (approx? 0.8 (em/sdr-precision model [0 1 2]) 1e-12))
    (is (approx? 0.5 (em/sdr-precision default-pi-model [0 1 2]) 1e-12))
    (is (approx? 1.5 (em/sdr-precision default-pi-model [0]) 1e-12)))
  (let [bnode (reduce (fn [n o] (belief/update-node n o))
                      (belief/make-channel-node
                       {:channel-id :bin :type :binary :K 2
                        :prior {:alpha 1.0 :beta 1.0}
                        :support-bins [{:outcome 0} {:outcome 1}]})
                      [1 1 0])
        cnode (reduce (fn [n o] (belief/update-node n o))
                      (belief/make-channel-node
                       {:channel-id :cat :type :categorical :K 3
                        :prior [1.0 1.0 1.0]
                        :support-bins [{:outcome 0} {:outcome 1}
                                       {:outcome 2}]})
                      [0 2 2])
        binned (reduce (fn [n o] (belief/update-node n o))
                       (belief/make-channel-node
                        {:channel-id :binned :type :binned :K 2
                         :prior [1.0 1.0]
                         :bin-edges [0.0 1.0 2.0]
                         :support-bins [{:outcome 0} {:outcome 1}]})
                       [0 1 1])
        channels {:bin bnode :cat cnode :binned binned}
        observations {:bin 1 :cat 2 :binned 1}
        weights {:bin 2.0 :cat 1.0 :binned 0.5}
        expected (+ (* 2.0 (Math/log (double (get (belief/predictive-probs bnode) 1))))
                    (* 1.0 (Math/log (double (get (belief/predictive-probs cnode) 2))))
                    (* 0.5 (Math/log (double (get (belief/predictive-probs binned) 1)))))
        ch-pot (em/channel-potential channels observations weights)
        model (em/make-model {:width 8 :alpha0 1.0 :beta0 2.0
                              :pi-emit 1.6 :kbar 4.0})]
    (is (approx? (Math/log (double (get (belief/predictive-probs bnode) 1)))
                 (em/channel-log-prob bnode 1) 1e-12))
    (is (approx? expected ch-pot 1e-12))
    (is (approx? (+ (* (em/sdr-precision model [0 1 2 3])
                       (em/log-likelihood model :s [0 1 2 3]))
                    ch-pot)
                 (em/local-potential model :s [0 1 2 3]
                                     {:channels channels
                                      :observations observations
                                      :weights weights})
                 1e-12))
    (is (thrown? Exception (em/channel-log-prob bnode 2)))))

(deftest responsibility-scaled-forgetting-bounds-and-refresh
  (let [model (em/make-model {:width 8 :alpha0 1.0 :beta0 2.0
                              :forget 0.5 :support-threshold 1e-6
                              :count-prune 1e-8})
        bits [0 1 4]
        u1 (em/update model bits {:s 1.0 :zero 0.0 :tiny 1e-9})
        s1 (em/state-node u1 :s)]
    (is (= 1.0 (double (:n s1))))
    (is (= {0 1.0 1 1.0 4 1.0} (:counts s1)))
    (is (approx? (em/baseline-Z u1 1.0 (:counts s1)) (:Z s1) 1e-12))
    (is (not (contains? (:states u1) :zero)))
    (is (not (contains? (:states u1) :tiny)))
    (let [u2 (em/update u1 [1 2] {:s 0.25})
          s2 (em/state-node u2 :s)
          rho-eff (- 1.0 (* 0.25 (- 1.0 0.5)))
          n2 (+ (* rho-eff 1.0) 0.25)
          counts2 {0 (* rho-eff 1.0) 1 (+ (* rho-eff 1.0) 0.25)
                   2 0.25 4 (* rho-eff 1.0)}]
      (is (approx? n2 (:n s2) 1e-12))
      (doseq [[j c] counts2]
        (is (approx? c (double (get (:counts s2) j 0.0)) 1e-12)))
      (is (approx? (em/baseline-Z u2 n2 (:counts s2)) (:Z s2) 1e-12))
      (is (every? #(<= (double %)
                       (+ (double (:n s2)) 1e-12))
                  (vals (:counts s2))))
      (testing "unsupported states remain unchanged and pruning drops tiny bits"
        (let [u3 (em/update u2 [2] {:s 0.0})
              u4 (em/update u2 [3] {:s 1.0} {:count-prune 0.5})
              s4 (em/state-node u4 :s)]
          (is (= u2 u3) "zero responsibility skips state update")
          (is (< (count (:counts s4)) (count (:counts (em/state-node u2 :s))))
              "counts below prune are removed sparsely")
          (is (approx? (em/baseline-Z u4 (:n s4) (:counts s4))
                       (:Z s4) 1e-12)))))
    (testing "forgetting bounds under sustained responsibility"
      (let [m2 (em/make-model {:width 4 :forget 0.5})
            final (reduce (fn [m _]
                            (em/update m [0] {:s 1.0}))
                          m2 (range 20))
            node (em/state-node final :s)]
        (is (<= (double (:n node)) 2.0))
        (is (pos? (double (:n node))))
        (is (<= (double (get (:counts node) 0 0.0))
                (+ (double (:n node)) 1e-12)))))
    (is (thrown? Exception (em/update model [8] {:s 1.0})))
    (is (thrown? Exception (em/update model [0] {:s -0.1})))))

(deftest edn-snapshot-roundtrip-and-validation
  (let [model (em/make-model {:width 6 :alpha0 1.0 :beta0 2.0})
        updated (-> model
                    (em/update [0 3] {:s 1.0})
                    (em/update [3 5] {:s 0.5 :t 0.5}))
        snap (em/snapshot updated)
        restored (em/restore (edn/read-string (pr-str snap)))]
    (is (= snap (em/snapshot restored)))
    (is (= updated restored))
    (is (= updated (edn/read-string (pr-str updated))))
    (is (= (em/log-likelihood updated :s [0 3]) (em/log-likelihood restored :s [0 3])))
    (is (thrown? Exception (em/restore (assoc snap :format-version 99))))
    (is (thrown? Exception (em/make-model {:width 0})))
    (is (thrown? Exception (em/make-model {:width 4 :alpha0 0.0})))
    (is (thrown? Exception (em/make-model {:width 4 :forget 1.5})))))
