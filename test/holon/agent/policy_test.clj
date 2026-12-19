(ns holon.agent.policy-test
  (:require [clojure.test :refer [deftest is testing]]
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
        tr2 (rand-arr r (* m na) 1.0)
        tr3 (double-array tr2)
        _ (p/trace-step-scaled-pure! tr2 factors s0 chosen m na 0.35)
        _ (p/trace-step-scaled! tr3 factors s0 chosen m na 0.35)
        _ (is (= (vec tr2) (vec tr3)))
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

;; --- trace/update regression tests from the S1 probe -------------------------------------

(deftest update-advances-trace-step
  (let [pol (p/make-policy [{:id :act :actions 3}] 6
                            {:eta 0.1 :lambda 0.8 :gamma 0.9 :tau 1.0})
        [pol1 out] (p/act! pol (long-array [1 3]) (rng/make-rng 1))
        pol2 (p/update! pol1 0.5)
        entry (get-in pol2 [:traces :act 1])]
    (is (= 1 (:step pol2)))
    (is (some? entry))
    (is (= (:step pol2) (:step entry)))
    (is (every? number? (vec (:v entry))))))

(deftest update-prunes-decayed-entries
  (let [pol (p/make-policy [{:id :act :actions 2}] 4
                            {:eta 0.1 :lambda 0.2 :gamma 0.5 :tau 1.0
                             :trace-prune 0.3 :trace-cap 100})
        r (rng/make-rng 2)
        [p1 o1] (p/act! pol (long-array [0]) r)
        p2 (p/update! p1 0.4)]
    (is (contains? (get-in p2 [:traces :act]) 0))
    (is (some? (:v (get-in p2 [:traces :act 0]))))
    (let [[p3 _] (p/act! p2 (long-array [1]) r)
          p4 (p/update! p3 0.4)]
      ;; feature 0 was not active at step 2 and its trace (0.5 * decay)
      ;; fell below trace-prune 0.3
      (is (not (contains? (get-in p4 [:traces :act]) 0)))
      (is (contains? (get-in p4 [:traces :act]) 1)))))

(deftest update-caps-and-bounds-trace-table
  (let [pol (p/make-policy [{:id :act :actions 2}] 16
                            {:eta 0.05 :lambda 1.0 :gamma 1.0 :tau 1.0
                             :trace-prune 0.0 :trace-cap 2})
        r (rng/make-rng 3)
        pol2 (reduce (fn [pol f]
                       (let [[pol' _] (p/act! pol (long-array [f]) r)]
                         (p/update! pol' 0.2)))
                     pol [0 1 2 3 4])]
    (is (= 2 (count (get-in pol2 [:traces :act])))))
  (let [pol (p/make-policy [{:id :act :actions 3}] 4096
                            {:eta 0.05 :lambda 0.8 :gamma 0.9 :tau 1.0
                             :trace-prune 1e-5 :trace-cap 4096})
        r (rng/make-rng 4)]
    (loop [pol pol step 0 max-count 0]
      (if (< step 300)
        (let [[pol' _] (p/act! pol (long-array [(+ (* step 4) 0)
                                                (+ (* step 4) 1)
                                                (+ (* step 4) 2)
                                                (+ (* step 4) 3)]) r)
              pol'' (p/update! pol' 0.1)
              cnt (count (get-in pol'' [:traces :act]))]
          (recur pol'' (inc step) (max max-count cnt)))
        (is (< max-count 300) (str "trace table grew to " max-count))))))

(defn- dense-softmax [logits tau]
  (let [out (double-array (alength ^doubles logits))]
    (p/softmax-pure! out logits tau)
    out))

(defn- dense-logits [weights ^longs phi n-inputs na]
  (let [out (double-array na)]
    (p/logits-pure! out weights phi n-inputs)
    out))

(defn- dense-policy-run
  "Eager dense-trace reference for one group, replaying the same action
  stream deltas and feature stream as the sparse policy."
  [na n-inputs steps phis deltas actions lambda gamma eta tau]
  (let [w (double-array (* na n-inputs))
        tr (double-array (* na n-inputs))
        decay (* lambda gamma)
        probs-hist (volatile! [])]
    (dotimes [t steps]
      (let [phi (nth phis t)
            logits (double-array na)
            _ (p/logits-pure! logits w phi n-inputs)
            probs (double-array na)]
        (p/softmax-pure! probs logits tau)
        (vswap! probs-hist conj (vec probs))
        ;; decay every trace, then add this step's gradient
        (dotimes [i (alength tr)]
          (aset tr i (* decay (aget tr i))))
        (let [a* (long (nth actions t))]
          (dotimes [f (alength ^longs phi)]
            (let [fi (aget ^longs phi f)]
              (dotimes [a na]
                (let [idx (+ (* a n-inputs) fi)]
                  (aset tr idx (+ (aget tr idx)
                                  (- (if (= a a*) 1.0 0.0)
                                     (aget probs a)))))))))
        (let [delta (double (nth deltas t))
              ed (* eta delta)]
          (dotimes [i (alength w)]
            (aset w i (+ (aget w i) (* ed (aget tr i))))))))
    {:weights w :probs @probs-hist}))

(deftest sparse-policy-matches-eager-dense-reference
  (let [n-groups 2
        groups [{:id :g0 :actions 3} {:id :g1 :actions 2}]
        n-inputs 24
        steps 2000
        r (rng/make-rng 5)
        phi-seq (vec (repeatedly steps #(long-array
                                         (sort (distinct (repeatedly 4 #(rng/next-int! r n-inputs)))))))
        delta-seq (vec (repeatedly steps #(- (* 2.0 (rng/next-double! r)) 1.0)))
        pol0 (p/make-policy groups n-inputs
                            {:eta 0.15 :lambda 0.8 :gamma 0.9 :tau 1.0
                             :trace-prune 0.0 :trace-cap 100000})
        rng (rng/make-rng 9)
        {:keys [pol actions probs-hist]}
        (reduce (fn [{:keys [pol actions probs-hist]} t]
                  (let [[pol' out] (p/act! pol (nth phi-seq t) rng)
                        pol'' (p/update! pol' (nth delta-seq t))]
                    {:pol pol''
                     :actions (conj actions (:actions out))
                     :probs-hist (conj probs-hist
                                       (mapv vec (:probs out)))}))
                {:pol pol0 :actions [] :probs-hist []}
                (range steps))]
    (dotimes [g n-groups]
      (let [na (:actions (nth groups g))
            ref (dense-policy-run na n-inputs steps phi-seq delta-seq
                                  (mapv #(nth % g) actions)
                                  (:lambda pol0) (:gamma pol0) (:eta pol0) (:tau pol0))
            ^doubles sw (:weights (nth (:groups pol) g))
            ^doubles dw (:weights ref)
            max-w (reduce max 0.0 (for [i (range (alength sw))]
                                    (Math/abs (- (aget sw i) (aget dw i)))))
            max-p (reduce max 0.0
                          (for [t (range steps)
                                :let [sp ^doubles (nth (get-in probs-hist [t]) g)
                                      dp ^doubles (nth (:probs ref) t)]
                                a (range na)]
                            (Math/abs (- (aget sp a) (aget dp a)))))]
        (is (< max-w 1e-9) (str "group " g " max weight diff " max-w))
        (is (< max-p 1e-9) (str "group " g " max prob diff " max-p))))))

(deftest typical-agent-step-latency-budget
  (let [groups [{:id :g0 :actions 3} {:id :g1 :actions 3} {:id :g2 :actions 3}]
        pol0 (p/make-policy groups 256 {:eta 0.05 :lambda 0.8 :gamma 0.9
                                        :tau 1.0 :trace-cap 4096 :trace-prune 1e-5})
        r (rng/make-rng 6)
        phi (long-array [1 7 19 33 64 91 120 201])
        run (fn [pol n]
              (loop [pol pol i 0]
                (if (< i n)
                  (let [[pol' _] (p/act! pol phi r)]
                    (recur (p/update! pol' 0.1) (inc i)))
                  pol)))
        warmed (run pol0 30)
        t0 (System/nanoTime)
        _ (run warmed 200)
        avg-us (/ (double (- (System/nanoTime) t0)) 1000.0 200.0)]
    (is (< avg-us 500.0) (str "typical agent step " avg-us " us"))))

(deftest epsilon-greedy-option-default-off-and-uniform-when-one
  (let [groups [{:id :turn :actions 3} {:id :fire :actions 2}]
        phi (long-array [1 3 5])]
    (testing "invalid epsilon rejected"
      (is (thrown? Exception (p/make-policy groups 8 {:epsilon 1.5})))
      (is (thrown? Exception (p/make-policy groups 8 {:epsilon -0.1}))))
    (testing "default and epsilon=0 consume identical rng/actions"
      (let [pa (p/make-policy groups 8 {:tau 1.0})
            pb (p/make-policy groups 8 {:tau 1.0 :epsilon 0.0})
            ra (rng/make-rng 123)
            rb (rng/make-rng 123)
            run (fn [pol r]
                  (loop [pol pol r r out [] i 0]
                    (if (< i 20)
                      (let [[pol' info] (p/act! pol phi r)]
                        (recur pol' r (conj out (:actions info)) (inc i)))
                      out)))]
        (is (= (run pa ra) (run pb rb)))))
    (testing "epsilon=1 uniformly random per group, softmax probs retained"
      (let [pol (p/make-policy groups 8 {:tau 1.0 :epsilon 1.0})
            r (rng/make-rng 9)
            acts (loop [pol pol i 0 out []]
                   (if (< i 200)
                     (let [[pol' info] (p/act! pol phi r)]
                       (recur pol' (inc i) (conj out (:actions info))))
                     out))
            turn-counts (frequencies (map first acts))
            fire-counts (frequencies (map second acts))]
        (is (= #{0 1 2} (set (keys turn-counts))))
        (is (= #{0 1} (set (keys fire-counts))))
        (is (every? #(and (>= (long %) 25) (<= (long %) 100))
                    (vals turn-counts)))
        (is (every? #(and (>= (long %) 50) (<= (long %) 150))
                    (vals fire-counts)))))))

(deftest tau-schedule-linear-annealing-default-off
  (testing "invalid schedule rejected"
    (is (thrown? Exception (p/make-policy [{:id :a :actions 2}] 4
                          {:tau-schedule {:start 1.0 :end 0.4 :decisions 0}})))
    (is (thrown? Exception (p/make-policy [{:id :a :actions 2}] 4
                          {:tau-schedule {:start 1.0 :end 2.0 :decisions 10}}))))
  (testing "effective tau matches linear schedule formula and clamps"
    (let [pol (p/make-policy [{:id :a :actions 2}] 4
                             {:tau-schedule {:start 1.0 :end 0.4 :decisions 10}})]
      (is (< (Math/abs (- 1.0 (p/effective-tau pol 1))) 1e-12))
      (is (< (Math/abs (- 0.7 (p/effective-tau pol 6))) 1e-12))
      (is (< (Math/abs (- 0.4 (p/effective-tau pol 11))) 1e-12))
      (is (< (Math/abs (- 0.4 (p/effective-tau pol 100))) 1e-12))))
  (testing "default no-schedule remains fixed tau"
    (let [pol (p/make-policy [{:id :a :actions 2}] 4 {:tau 0.8})]
      (is (= 0.8 (p/effective-tau pol 1)))
      (is (= 0.8 (p/effective-tau pol 50)))
      (is (not (contains? pol :tau-schedule)))))
  (testing "act and probabilities use scheduled tau"
    (let [pol (p/make-policy [{:id :a :actions 2}] 4
                             {:tau-schedule {:start 1.0 :end 0.4 :decisions 10}})
          r (rng/make-rng 4)
          [pol1 _] (p/act! pol (long-array [0]) r)
          [pol2 info2] (p/act! pol1 (long-array [0]) r)
          probs2 (first (:probs info2))
          probs-fn (first (p/probabilities pol1 (long-array [0])))]
      (is (= 2 (:step pol2)))
      (is (every? true? (map (fn [a b] (< (Math/abs (- (double a) (double b))) 1e-12))
                             probs2 probs-fn)))
      (is (< (Math/abs (- 1.0 (reduce + (vec probs2)))) 1e-12)))))

(deftest tau-schedule-probabilities-sampling-and-default-bit-identity
  (testing "probabilities use scheduled tau and sharpen toward end"
    (let [mk (fn [step]
               (let [pol (p/make-policy [{:id :a :actions 2}] 1
                                        {:tau-schedule {:start 1.0 :end 0.4 :decisions 10}})
                     w ^doubles (:weights (first (:groups pol)))]
                 (aset w 0 0.0)
                 (aset w 1 2.0)
                 (assoc pol :step step)))
          probs (fn [step] (first (p/probabilities (mk step) (long-array [0]))))
          p1 (probs 0)
          p10 (probs 9)
          p11 (probs 10)
          e1 (Math/exp 2.0)
          exp1 (/ e1 (+ 1.0 e1))
          e2 (Math/exp (/ 2.0 0.4))
          exp2 (/ e2 (+ 1.0 e2))]
      (is (< (Math/abs (- exp1 (aget ^doubles p1 1))) 1e-9))
      (is (< (Math/abs (- exp2 (aget ^doubles p11 1))) 1e-9))
      (is (< (Math/abs (- 0.46 (p/effective-tau (mk 0) 10))) 1e-9))
      (is (< (aget ^doubles p1 1) (aget ^doubles p10 1) (aget ^doubles p11 1)))))
  (testing "sampling response follows scheduled distribution"
    (let [pol0 (let [pol (p/make-policy [{:id :a :actions 2}] 1
                                       {:tau-schedule {:start 1.0 :end 0.4 :decisions 1}})
                     w ^doubles (:weights (first (:groups pol)))]
                 (aset w 0 0.0)
                 (aset w 1 2.0)
                 pol)
          r (rng/make-rng 123)
          greedy (fn [n]
                   (loop [pol pol0 i 0 c 0]
                     (if (< i n)
                       (let [[pol' info] (p/act! pol (long-array [0]) r)]
                         (recur pol' (inc i)
                                (if (= 1 (first (:actions info))) (inc c) c)))
                       c)))
          count1 (greedy 300)]
      (is (>= count1 260) (str "count " count1))))
  (testing "default no-schedule equals explicit fixed tau 1.0 seeded trajectory"
    (let [phi (long-array [0 2])
          pa0 (p/make-policy [{:id :a :actions 2}] 4 {:eta 0.1})
          pb0 (p/make-policy [{:id :a :actions 2}] 4 {:eta 0.1 :tau 1.0})
          ra (rng/make-rng 77)
          rb (rng/make-rng 77)]
      (is (not (contains? pa0 :tau-schedule)))
      (is (not (contains? pa0 :epsilon)))
      (loop [i 0 pa pa0 pb pb0]
        (when (< i 30)
          (let [[pa' oa] (p/act! pa phi ra)
                [pb' ob] (p/act! pb phi rb)]
            (is (= (:actions oa) (:actions ob)))
            (is (every? true?
                        (map (fn [^doubles x ^doubles y]
                               (< (Math/abs (- (aget x 0) (aget y 0))) 1e-12))
                             (:probs oa) (:probs ob))))
            (recur (inc i) (p/update! pa' 0.2) (p/update! pb' 0.2))))))))

(defn- mean-epsilon-weight-change
  "Mean weight change after one constant-advantage act!/update! step under
  mixed epsilon behavior, averaged over independent seeded RNG draws."
  [epsilon trials]
  (let [logits [1.5 0.0 0.0]
        phi (long-array [0])
        snapshot (fn [seed]
                   (let [pol (p/make-policy [{:id :a :actions 3}] 1
                                          {:eta 0.5 :lambda 0.8 :gamma 0.95
                                           :tau 1.0 :epsilon epsilon})
                         w ^doubles (get-in pol [:groups 0 :weights])]
                     (dotimes [a 3] (aset w a (double (nth logits a))))
                     (let [[p1 _] (p/act! pol phi (rng/make-rng seed))
                           p2 (p/update! p1 1.0)
                           w2 ^doubles (get-in p2 [:groups 0 :weights])]
                       (vec (for [a (range 3)]
                              (- (aget w2 a) (aget w a)))))))
        sums (reduce (fn [acc seed]
                       (let [d (snapshot (+ 1000 seed))]
                         (mapv + acc d)))
                     [0.0 0.0 0.0] (range trials))]
    (mapv #(/ (double %) (double trials)) sums)))

(deftest epsilon-exploration-zero-advantage-has-no-policy-drift
  (doseq [eps [0.5 1.0]]
    (let [mean-d (mean-epsilon-weight-change eps 3000)
          max-abs (reduce max (map #(Math/abs (double %)) mean-d))]
      (is (< max-abs 0.025)
          (str "eps " eps " mean weight drift " mean-d
               " (mixed behavior must not bias zero-advantage updates)")))))

(deftest epsilon-exploration-importance-weight-does-not-bias-learning
  (let [pol0 (p/make-policy [{:id :arm :actions 2}] 2
                             {:eta 0.08 :lambda 0.7 :gamma 0.9 :tau 1.0
                              :epsilon 0.5})
        r (rng/make-rng 13)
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
            best-a (best ctx)]
        (is (> (aget ^doubles probs best-a) 0.8)
            (str "ctx " ctx " " (vec probs)))))))

(defn- seed-for-actions [actions na]
  (loop [s 1]
    (if (> s 20000)
      nil
      (let [r (rng/make-rng s)
            ok (loop [xs actions res true]
                 (if (seq xs)
                   (do
                     (rng/next-double! r)
                     (let [a (rng/next-int! r na)]
                       (recur (rest xs) (and res (= (long (first xs)) (long a))))))
                   res))]
        (if ok s (recur (inc s)))))))

(defn- make-logit-policy [n-inputs actions logits-by-feature opts]
  (let [pol (p/make-policy [{:id :a :actions actions}] n-inputs opts)
        w ^doubles (get-in pol [:groups 0 :weights])]
    (doseq [[f action->logit] (map-indexed vector logits-by-feature)
            [a logit] action->logit]
      (aset w (+ (* (long a) (long n-inputs)) (long f)) (double logit)))
    pol))

(deftest epsilon-carried-trace-scaled-by-current-importance-ratio
  (let [pi0 (/ 1.0 (+ 1.0 (Math/exp 4.0)))
        pi1 (- 1.0 pi0)
        phi (long-array [0])
        seed (seed-for-actions [1 0] 2)
        opts {:eta 0.5 :lambda 0.8 :gamma 0.9 :tau 1.0 :epsilon 1.0}
        pol0 (make-logit-policy 1 2 [{0 0.0 1 4.0}] opts)
        r (rng/make-rng seed)
        [p1 o1] (p/act! pol0 phi r)
        p1 (p/update! p1 0.0)
        [p2 o2] (p/act! p1 phi r)
        p2 (p/update! p2 1.0)
        w2 ^doubles (get-in p2 [:groups 0 :weights])
        decay (* 0.9 0.8)
        rho1 (* 2.0 pi1)
        rho2 (* 2.0 pi0)
        row1 [(* rho1 (- pi0)) (* rho1 pi0)]
        grad0 [pi1 (- pi1)]
        row2 [(* rho2 (+ (* decay (nth row1 0)) (nth grad0 0)))
              (* rho2 (+ (* decay (nth row1 1)) (nth grad0 1)))]
        exp0 (* 0.5 (nth row2 0))
        exp1 (+ 4.0 (* 0.5 (nth row2 1)))]
    (is (some? seed))
    (is (= [1] (:actions o1)))
    (is (= [0] (:actions o2)))
    (is (< (Math/abs (- exp0 (aget w2 0))) 1e-9))
    (is (< (Math/abs (- exp1 (aget w2 1))) 1e-9))
    (is (< (Math/abs (- (* (Math/abs (aget w2 0)) 1.0)
                        (Math/abs (* 0.5 rho2 (+ (* decay (nth row1 0))
                                                (nth grad0 0))))))
           1e-9))))

(deftest epsilon-carried-traces-of-inactive-features-scale-by-current-rho
  (let [pi0 (/ 1.0 (+ 1.0 (Math/exp 4.0)))
        pi1 (- 1.0 pi0)
        phi1 (long-array [0])
        phi2 (long-array [1])
        seed (seed-for-actions [1 0] 2)
        opts {:eta 0.5 :lambda 0.8 :gamma 0.9 :tau 1.0 :epsilon 1.0}
        pol0 (make-logit-policy 2 2 [{0 0.0 1 4.0} {0 0.0 1 4.0}] opts)
        r (rng/make-rng seed)
        [p1 o1] (p/act! pol0 phi1 r)
        p1 (p/update! p1 0.0)
        [p2 o2] (p/act! p1 phi2 r)
        p2 (p/update! p2 1.0)
        w2 ^doubles (get-in p2 [:groups 0 :weights])
        decay (* 0.9 0.8)
        rho1 (* 2.0 pi1)
        rho2 (* 2.0 pi0)
        row1 [(* rho1 (- pi0)) (* rho1 pi0)]
        carried0 [(* decay rho2 (nth row1 0))
                  (* decay rho2 (nth row1 1))]
        active2 [(* rho2 pi1) (* rho2 (- pi1))]
        exp00 (* 0.5 (nth carried0 0))
        exp10 (+ 4.0 (* 0.5 (nth carried0 1)))
        exp01 (* 0.5 (nth active2 0))
        exp11 (+ 4.0 (* 0.5 (nth active2 1)))]
    (is (some? seed))
    (is (= [1] (:actions o1)))
    (is (= [0] (:actions o2)))
    (is (< (Math/abs (- exp00 (aget w2 0))) 1e-9)
        "carried trace of an inactive feature is attenuated by current rho")
    (is (< (Math/abs (- exp10 (aget w2 2))) 1e-9))
    (is (< (Math/abs (- exp01 (aget w2 1))) 1e-9))
    (is (< (Math/abs (- exp11 (aget w2 3))) 1e-9))
    (is (> (Math/abs (- (aget w2 0) (* 0.5 decay rho1 (- pi0)))) 1e-4)
        "inactive carried trace is attenuated by rho rather than fully carried")))
