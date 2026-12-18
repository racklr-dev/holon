(ns holon.agent.policy-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.policy :as p]
            [holon.rng :as rng]))

(defn- rand-arr [r n scale]
  (double-array (repeatedly n #(* scale (- (rng/next-double! r) 0.5)))))

(deftest native-kernels-match-pure
  (let [r (rng/make-rng 11)
        na 3 ni 17 m 5
        w0 (rand-arr r (* na ni) 2.0)
        w1 (double-array w0)
        active (long-array (sort (take m (distinct (repeatedly #(rng/next-int! r ni))))))
        l0 (double-array na) l1 (double-array na)
        _ (p/logits-pure! l0 w0 active ni)
        _ (p/logits! l1 w0 active ni)
        _ (is (= (vec l0) (vec l1)))
        s0 (double-array na) s1 (double-array na)
        _ (p/softmax-pure! s0 l0 0.7)
        _ (p/softmax! s1 l0 0.7)
        _ (is (= (vec s0) (vec s1)))
        tr0 (rand-arr r (* m na) 1.0)
        tr1 (double-array tr0)
        factors (double-array (repeatedly m #(Math/pow 0.8 (+ 1 (rng/next-int! r 3)))))
        chosen (long-array [(rng/next-int! r na)])
        _ (p/trace-step-pure! tr0 factors s0 chosen m na)
        _ (p/trace-step! tr1 factors s0 chosen m na)
        _ (is (= (vec tr0) (vec tr1)))
        _ (p/weight-update-pure! w0 active tr0 ni na 0.1 0.3)
        _ (p/weight-update! w1 active tr1 ni na 0.1 0.3)
        _ (is (= (vec w0) (vec w1)))]
    (is (= (count active) m))
    (is (< (Math/abs (- 1.0 (reduce + (vec s0)))) 1e-12))))

(deftest seeded-runs-are-deterministic
  (let [run (fn []
              (let [pol (p/make-policy [{:id :move :actions 3} {:id :fire :actions 2}]
                                       12 {:eta 0.2 :lambda 0.8 :gamma 0.9 :tau 1.0})
                    r (rng/make-rng 42)
                    phi (long-array [1 3 5 9])]
                (reduce (fn [[pol _] i]
                          (let [[pol' out] (p/act! pol phi r)
                                delta (- (if (even? i) 1.0 -0.5) 0.2)]
                            [(p/update! pol' delta) out]))
                        [pol nil] (range 30))))
        [pa oa] (run)
        [pb ob] (run)]
    (is (= (:actions oa) (:actions ob)))
    (dotimes [g 2]
      (is (= (vec (nth (:probs oa) g))
             (vec (nth (:probs ob) g)))))
    (is (= (mapv #(vec (:weights %)) (:groups pa))
           (mapv #(vec (:weights %)) (:groups pb))))))

(deftest contextual-bandit-learns-best-and-avoids-worst
  (let [pol0 (p/make-policy [{:id :arm :actions 2}] 2
                             {:eta 0.08 :lambda 0.7 :gamma 0.9 :tau 1.0})
        r (rng/make-rng 5)
        best [0 1]
        pol (loop [pol pol0 i 0]
              (if (< i 2500)
                (let [ctx (rng/next-int! r 2)
                      phi (long-array [ctx])
                      [pol' out] (p/act! pol phi r)
                      a (first (:actions out))
                      reward (if (= a (best ctx)) 1.0 -1.0)]
                  (recur (p/update! pol' reward) (inc i)))
                pol))]
    (doseq [ctx [0 1]]
      (let [[_ out] (p/act! pol (long-array [ctx]) nil)
            probs (first (:probs out))
            best-a (best ctx)
            worst-a (- 1 best-a)]
        (is (> (aget ^doubles probs best-a) 0.9) (str "ctx " ctx " " (vec probs)))
        (is (< (aget ^doubles probs worst-a) 0.1) (str "ctx " ctx " " (vec probs)))))))

(deftest delayed-credit-needs-traces
  (let [train (fn [lambda]
                (let [pol (p/make-policy [{:id :arm :actions 2}] 2
                                         {:eta 0.08 :lambda lambda :gamma 0.9 :tau 1.0})
                      r (rng/make-rng 9)
                      hist (atom (vec (repeat 3 0)))]
                  (loop [pol pol i 0]
                    (if (< i 2500)
                      (let [feat (mod i 2)
                            phi (long-array [feat])
                            [pol' out] (p/act! pol phi r)
                            a (first (:actions out))
                            old (first @hist)
                            reward (if (= old 0) 1.0 -1.0)
                            _ (swap! hist (fn [h] (conj (subvec h 1) a)))]
                        (recur (p/update! pol' reward) (inc i)))
                      pol))))
        probs-of (fn [pol feat]
                   (let [[_ out] (p/act! pol (long-array [feat]) nil)]
                     (vec (first (:probs out)))))
        p0 (train 0.0)
        p1 (train 0.9)
        b0 (mapv #(nth (probs-of p0 %) 0) [0 1])
        b1 (mapv #(nth (probs-of p1 %) 0) [0 1])]
    (is (every? #(> % 0.75) b1) (str "lambda>0 learns: " b1))
    (is (some #(not (> % 0.75)) b0) (str "lambda=0 fails: " b0))))
