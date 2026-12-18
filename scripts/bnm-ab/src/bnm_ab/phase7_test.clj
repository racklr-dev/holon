(ns bnm-ab.phase7-test
  (:require [bnm-ab.b2 :as b2]
            [bnm-ab.lattice-adapter :as la]
            [bnm-ab.newsroom-stream :as ns]
            [bnm-ab.phase7-report :as report]
            [bnm-ab.sequence-expert :as se]
            [clojure.test :refer [deftest is testing]]
            [holon.experts.blend :as blend]
            [holon.lattice.eval :as heval]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(deftest escalation-predicate-boundaries-and-fixtures
  (testing "expert predicate matches holon.lattice.eval/escalated? exactly"
    (doseq [[a b h] [[3.0 2 13]       ; ratio boundary (1.5*2), diff passes
                     [1.56 1.04 13]   ; both boundaries exactly: 1.5*b and 0.04*h
                     [1.5 1 13]       ; ratio boundary, floor fails (.5 < .52)
                     [10.52 10 13]    ; floor boundary, ratio fails
                     [0.52 0 13]      ; floor boundary with zero last
                     [15.0 10 13]     ; both pass
                     [0.0 1 13]
                     [2.9 2 13]
                     [3.0 2 1]
                     [1.5599999 1.04 13]
                     [1.5600001 1.04 13]]]
      (is (= (heval/escalated? a b h se/expert-eval-options)
             (se/escalated? a b h))
          (str a " " b " " h))))
  (testing "explicit expected boundary labels (a >= 1.5*b AND a-b >= 0.04*h)"
    (is (true? (se/escalated? 3.0 2 13))
        "a = 1.5*b, diff 1.0 >= 0.52")
    (is (true? (se/escalated? 1.56 1.04 13))
        "a = 1.5*b and a-b = 0.04*h = 0.52 simultaneously")
    (is (false? (se/escalated? 1.5599999 1.04 13))
        "just below the exact ratio boundary")
    (is (true? (se/escalated? 1.5600001 1.04 13)))
    (is (false? (se/escalated? 1.5 1 13))
        "ratio 1.5 but diff 0.5 < 0.04*13=0.52")
    (is (false? (se/escalated? 10.52 10 13))
        "diff 0.52 but ratio < 1.5")
    (is (true? (se/escalated? 0.52 0 13)))
    (is (false? (se/escalated? 0.5199999 0 13))))
  (testing "fixture rows match eval predicate"
    (let [rows [{:actual 30.0 :last 20.0 :horizon 13 :escalated true}
                {:actual 29.0 :last 20.0 :horizon 13 :escalated false}
                {:actual 15.0 :last 10.0 :horizon 13 :escalated true}
                {:actual 1.56 :last 1.04 :horizon 13 :escalated true}
                {:actual 1.5599 :last 1.04 :horizon 13 :escalated false}
                {:actual 10.52 :last 10.0 :horizon 13 :escalated false}]]
      (doseq [{:keys [actual last horizon escalated]} rows]
        (let [el (boolean (se/escalated? actual last horizon))
              vl (boolean (heval/escalated? actual last horizon
                                            se/expert-eval-options))]
          (is (= (boolean escalated) el))
          (is (= el vl)))))))

(deftest expert-probability-mapping-uses-bucket-reps-and-predicate
  (let [edges [0.0 2.0 4.0 6.0] ; reps [0 1 3 5 8]
        reps (se/bucket-reps edges)
        ;; last=2 h=13 -> thresholds a>=3 and a-2>=0.52 => a>=3
        expected-reps-escalated (mapv #(se/escalated? % 2 13) reps)
        probs (double-array [0.1 0.2 0.3 0.2 0.2])]
    (is (= [false false true true true] expected-reps-escalated))
    (is (approx? (se/expert-escalation-prob probs edges 2 13) 0.7 1e-12))
    (testing "exact ratio boundary bucket rep 3 is included, rep 1 excluded"
      (is (true? (se/escalated? 3.0 2 13)))
      (is (false? (se/escalated? 1.0 2 13))))))

(deftest bucket-edges-come-only-from-supplied-history
  (let [hist [0 0 1 2 3 5 8 13 21 34]
        edges (se/quantile-edges hist)]
    (is (= 4 (count edges)))
    (is (= (vec (sort edges)) edges))
    (is (every? #(>= (double %) 0.0) edges))
    (testing "pre-eval edges ignore future outcomes entirely"
      (let [cut 5
            pre (subvec hist 0 cut)
            mutated (into pre [100000 200000 300000])
            e1 (se/pre-eval-edges hist cut)
            e2 (se/pre-eval-edges mutated cut)]
        (is (= e1 e2))
        (is (= e1 (se/quantile-edges pre)))
        (is (not= e1 (se/quantile-edges mutated))
            "test fixture detects if future values were included")))
    (testing "symbolization uses edge boundaries and stays in 0..4"
      (doseq [x (range -1 50)]
        (is (<= 0 (se/symbolize edges x) 4))))
    (is (= 0 (se/symbolize [0 0 0 0] 0)))
    (is (= 4 (se/symbolize [0 0 0 0] 1)))))

(deftest blend-identity-and-pinned-params
  (testing "pinned params"
    (is (= {:initial-log-weights [0.0 0.0] :discount 0.99 :temper 1.0}
           se/blend-params))
    (let [p (se/make-blend-pool)]
      (is (= 2 (long (:n p))))
      (is (= 0.99 (double (:discount p))))
      (is (= 1.0 (double (:temper p))))
      (is (= [0.0 0.0] (vec (:log-weights p))))))
  (testing "one-expert pool reproduces lattice probability"
    (let [pool (blend/make-pool 1 {:initial-log-weights (double-array [0.0])
                                   :discount 0.99 :temper 1.0})]
      (doseq [p [0.0 0.1 0.5 0.9 1.0]]
        (let [mix (blend/pool-probs pool [(se/categorical p)])]
          (is (approx? (aget ^doubles mix 1) p 1e-12))))))
  (testing "two-expert uniform pool with equal expert probabilities is identity"
    (let [pool (se/make-blend-pool)]
      (doseq [p [0.0 0.25 0.5 0.75 1.0]]
        (is (approx? (se/blend-escalation-prob pool p p) p 1e-12)))))
  (testing "explicit zero-weight initial sequence expert reproduces lattice only"
    (let [pool (blend/make-pool 2 {:initial-log-weights (double-array [0.0 -700.0])
                                   :discount 0.99 :temper 1.0})]
      (doseq [pl [0.2 0.5 0.8]
              ps [0.0 0.9 1.0]]
        (is (approx? (se/blend-escalation-prob pool pl ps) pl 1e-10)))))
  (testing "observe returns pre-update mixture then updates weights"
    (let [pool (se/make-blend-pool)
          before (se/blend-escalation-prob pool 0.8 0.2)
          issued (se/blend-observe! pool 0.8 0.2 true)
          after (se/blend-escalation-prob pool 0.8 0.2)]
      (is (approx? before issued 1e-12))
      (is (not= before after))
      (is (> after before) "lattice was right on outcome true"))))

(deftest newsroom-like-stream-deterministic
  (let [a (ns/generate)
        b (ns/generate)
        meta (:meta a)]
    (is (= 20261218 (:seed meta)))
    (is (= 364 (:bins meta)))
    (is (= 13 (:period-bins meta)))
    (is (= 13 (:eval-period-start meta)))
    (is (= 13 (:node-count meta)))
    (is (= 6 (count ns/channels)))
    (is (= ["gdelt" "icews"] (:source-names meta)))
    (is (= (keys (:bins-by-source a)) (keys (:bins-by-source b))))
    (is (= (count (:bins a)) (count (:bins b))))
    (is (= (mapv (fn [bin] (into {} (for [[k v] bin] [k (vec v)]))) (:bins a))
           (mapv (fn [bin] (into {} (for [[k v] bin] [k (vec v)]))) (:bins b))))
    (let [tot (ns/period-totals (:bins a))]
      (is (= 28 (count tot))
          "364 bins = 28 full 13-bin periods"))))

(deftest b2-newsroom-tokenization-and-unified-smoke
  (testing "newsroom-like tokenization matches pinned counts"
    (let [spec (b2/newsroom-sequences)
          seqs (:seqs spec)]
      (is (= 40 (count seqs)))
      (is (= 1120 (reduce + (map (comp count :symbols) seqs))))
      (is (every? #(= 28 (count (:symbols %))) seqs))
      (is (every? #(= (set (range 13 28)) (:eval-idxs %)) seqs))
      (is (every? #(= 4 (count (:edges %))) seqs))
      (is (every? #(every? (fn [s] (<= 0 (long s) 4)) (:symbols %)) seqs))))
  (testing "unified loop and hybrid-only loop run on a small stream"
    (let [seqs [{:symbols [0 1 2 3 4 0 1] :eval-idxs #{1 2 3 4 5 6}}]
          u (b2/run-unified-loop seqs)
          h (b2/run-hybrid-only-loop seqs)]
      (is (= 6 (:n u) (:n h)))
      (is (>= (double (:loss u)) 0.0))
      (is (>= (double (:loss h)) 0.0))
      (is (<= 0.0 (double (:ece u)) 1.0))
      (is (>= (:lattice-nodes u) 1))
      (is (>= (:fine-scopes u) 1))
      (is (>= (:coarse-scopes u) 1))
      (is (> (double (:runtime-ms u)) 0.0))
      (is (> (double (:runtime-ms h)) 0.0)))))

(deftest pit-ece-definition
  (is (approx? (report/pit-ece (vec (repeat 10 0.1))) 0.0 1e-12))
  (is (approx? (report/pit-ece [0.2 0.0 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1])
               0.02 1e-12)))

(defn -main [& _]
  (let [r (clojure.test/run-tests 'bnm-ab.phase7-test)]
    (System/exit (if (zero? (+ (:fail r 0) (:error r 0))) 0 1))))
