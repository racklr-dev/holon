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
        entry (p/trace-entry pol2 :act 1)]
    (is (= 1 (:step pol2)))
    (is (some? entry))
    (is (= (:step pol2) (:step entry)))
    (is (every? number? (vec (:v entry))))
    (is (= 2 (p/trace-count pol2 :act)))))

(deftest update-prunes-decayed-entries
  (let [pol (p/make-policy [{:id :act :actions 2}] 4
                            {:eta 0.1 :lambda 0.2 :gamma 0.5 :tau 1.0
                             :trace-prune 0.3 :trace-cap 100})
        r (rng/make-rng 2)
        [p1 o1] (p/act! pol (long-array [0]) r)
        p2 (p/update! p1 0.4)]
    (is (p/trace-contains? p2 :act 0))
    (is (some? (p/trace-entry p2 :act 0)))
    (let [[p3 _] (p/act! p2 (long-array [1]) r)
          p4 (p/update! p3 0.4)]
      ;; feature 0 was not active at step 2 and its trace (0.5 * decay)
      ;; fell below trace-prune 0.3
      (is (not (p/trace-contains? p4 :act 0)))
      (is (p/trace-contains? p4 :act 1)))))

(deftest update-caps-and-bounds-trace-table
  (let [pol (p/make-policy [{:id :act :actions 2}] 16
                            {:eta 0.05 :lambda 1.0 :gamma 1.0 :tau 1.0
                             :trace-prune 0.0 :trace-cap 2})
        r (rng/make-rng 3)
        pol2 (reduce (fn [pol f]
                       (let [[pol' _] (p/act! pol (long-array [f]) r)]
                         (p/update! pol' 0.2)))
                     pol [0 1 2 3 4])]
    (is (= 2 (p/trace-count pol2 :act))))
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
              cnt (p/trace-count pol'' :act)]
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
              ed (* (/ eta (double (max 1 (alength ^longs phi)))) delta)]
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
    (println (format "typical agent step %.2f us" (double avg-us)))
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (< avg-us 500.0) (str "typical agent step " avg-us " us")))))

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

;; --- differential parity vs the original persistent-map policy reference ---------------

(defn- ref-rho-cum [hist step]
  (or (get hist (long step)) {:log 0.0 :zero 0}))

(defn- ref-rho-product [hist s e]
  (let [s (long s) e (long e)]
    (if (>= s e)
      1.0
      (let [a (ref-rho-cum hist s)
            b (get hist e)]
        (if (nil? b)
          1.0
          (if (not= (long (:zero a)) (long (:zero b)))
            0.0
            (Math/exp (- (double (:log b)) (double (:log a))))))))))

(defn- ref-append-rho [hist t ^double rho]
  (let [t (long t)
        prev (ref-rho-cum hist (dec t))
        zero? (<= rho 0.0)]
    (assoc hist t
           {:log (if zero? (double (:log prev))
                     (+ (double (:log prev)) (Math/log rho)))
            :zero (if zero? (inc (long (:zero prev))) (long (:zero prev)))})))

(defn- ref-compact-rho [rh t]
  (when rh
    (into {}
          (for [[gid hist] rh]
            [gid (if-let [cum (get hist (long t))]
                   {(long t) cum}
                   hist)]))))

(defn- ref-make-policy [groups n opts]
  (let [pol (p/make-policy groups n opts)]
    (cond-> (assoc pol :traces
                   (into {} (for [g (:groups pol)] [(:id g) {}])))
      (contains? pol :rho-history) (assoc :rho-history {}))))

(defn- ref-argmax ^long [^doubles probs]
  (let [n (alength probs)]
    (loop [i 1 bi 0 bv (aget probs 0)]
      (if (< i n)
        (let [v (aget probs i)]
          (recur (inc i) (if (> v bv) i bi) (if (> v bv) v bv)))
        bi))))

(defn- ref-sample-action ^long [^doubles probs ^longs r]
  (let [n (alength probs)
        u (rng/next-double! r)]
    (loop [i 0 acc 0.0]
      (let [acc2 (+ acc (aget probs i))]
        (if (or (= i (dec n)) (< u acc2))
          i
          (recur (inc i) acc2))))))

(defn- ref-act! [policy ^longs phi r]
  (let [t (inc (long (:step policy)))
        n (long (:n-inputs policy))
        tau (p/effective-tau policy t)
        eps (double (or (:epsilon policy) 0.0))
        track? (pos? eps)
        rho-hist0 (when track? (or (:rho-history policy) {}))
        decay (* (double (:lambda policy)) (double (:gamma policy)))
        m (alength phi)
        soft? (> tau 0.0)]
    (loop [gs (:groups policy)
           traces (:traces policy)
           rho-hist rho-hist0
           actions-out [] probs-out [] logits-out []]
      (if (seq gs)
        (let [{:keys [id weights] gactions :actions} (first gs)
              na (long gactions)
              ^doubles w weights
              logits (double-array na)
              _ (p/logits-pure! logits w phi n)
              probs (double-array na)
              _ (if soft?
                  (p/softmax-pure! probs logits tau)
                  (let [a* (ref-argmax logits)] (aset probs a* 1.0)))
              a* (cond
                   (nil? r) (ref-argmax probs)
                   (and (pos? eps) (< (rng/next-double! r) eps))
                   (rng/next-int! r na)
                   :else (ref-sample-action probs r))
              rho (if (and r (pos? eps))
                    (let [pa (aget probs a*)
                          b (+ (* (- 1.0 eps) pa) (/ eps (double na)))]
                      (if (pos? b) (/ pa b) 0.0))
                    1.0)
              rho-carry (min 1.0 rho)
              carry-ratio (if (pos? rho) (/ rho-carry rho) 0.0)
              hist-g (when track? (get rho-hist id {}))
              chosen (long-array [a*])
              old-map (get traces id {})
              new-map (if (pos? m)
                        (let [trbuf (double-array (* (long m) na))
                              factors (double-array m)]
                          (dotimes [i m]
                            (let [f (long (aget phi i))
                                  entry (get old-map f)]
                              (if entry
                                (let [^doubles arr (:v entry)
                                      s (long (:step entry))
                                      gap (- t s)
                                      base (if (zero? gap) 1.0
                                               (Math/pow decay (double gap)))
                                      rho-gap (if track?
                                                (ref-rho-product hist-g s (dec t))
                                                1.0)]
                                  (aset factors i (* base rho-gap carry-ratio))
                                  (System/arraycopy arr 0 trbuf (* (long i) na) na))
                                (aset factors i 1.0))))
                          (if (== rho 1.0)
                            (p/trace-step-pure! trbuf factors probs chosen m na)
                            (p/trace-step-scaled-pure! trbuf factors probs chosen
                                                       m na rho))
                          (loop [i 0 nm old-map]
                            (if (< i m)
                              (let [f (long (aget phi i))
                                    entry (get old-map f)
                                    ^doubles arr (if entry (:v entry)
                                                     (double-array na))]
                                (System/arraycopy trbuf (* (long i) na) arr 0 na)
                                (recur (inc i) (assoc nm f {:step t :v arr})))
                              nm)))
                        old-map)
              rho-hist' (if track?
                          (assoc rho-hist id (ref-append-rho hist-g t rho-carry))
                          rho-hist)]
          (recur (next gs)
                 (assoc traces id new-map)
                 rho-hist'
                 (conj actions-out a*)
                 (conj probs-out probs)
                 (conj logits-out logits)))
        [(cond-> (assoc policy :step t :traces traces)
           track? (assoc :rho-history rho-hist)
           (not (false? (:step-normalize? policy)))
           (assoc :step-norm (max 1 m)))
         {:actions actions-out :probs probs-out :logits logits-out}]))))

(defn- max-abs-pure-ref ^double [^doubles a]
  (let [n (alength a)]
    (loop [i 0 mx 0.0]
      (if (< i n)
        (let [v (Math/abs (aget a i))]
          (recur (inc i) (if (> v mx) v mx)))
        mx))))

(defn- ref-update! [policy delta]
  (let [t (long (:step policy))
        decay (* (double (:lambda policy)) (double (:gamma policy)))
        eta-base (double (:eta policy))
        step-norm (if (false? (:step-normalize? policy))
                    1.0
                    (max 1.0 (double (or (:step-norm policy) 1))))
        eta (if (== step-norm 1.0) eta-base (/ eta-base step-norm))
        n (long (:n-inputs policy))
        prune (double (:trace-prune policy))
        cap (long (:trace-cap policy))
        rho-hist-all (:rho-history policy)
        step-scale (Math/abs (* eta delta))
        [traces group-stats]
        (loop [gs (:groups policy) traces (:traces policy) stats {}]
          (if (seq gs)
            (let [{:keys [id weights] gactions :actions} (first gs)
                  na (long gactions)
                  gtraces (get traces id {})
                  hist (when rho-hist-all (get rho-hist-all id))
                  feats (vec (sort (keys gtraces)))
                  m (count feats)]
              (if (zero? m)
                (recur (next gs) traces
                       (assoc stats id {:trace-norm 0.0 :update-norm 0.0}))
                (let [active (long-array m)
                      flat (double-array (* (long m) na))
                      infos (loop [i 0 infos []]
                              (if (< i m)
                                (let [f (long (nth feats i))
                                      entry (get gtraces f)
                                      ^doubles arr (:v entry)
                                      s (long (:step entry))
                                      gap (- t s)
                                      base (Math/pow decay (double gap))
                                      rho-gap (if hist
                                                (ref-rho-product hist s t)
                                                1.0)
                                      factor (* base rho-gap)]
                                  (when (not= factor 1.0)
                                    (dotimes [a na]
                                      (aset arr a (* factor (aget arr a)))))
                                  (System/arraycopy arr 0 flat (* (long i) na) na)
                                  (aset active i f)
                                  (recur (inc i)
                                         (conj infos [f {:step t :v arr}
                                                      (max-abs-pure-ref arr)])))
                                infos))
                      trace-sq (loop [i 0 s 0.0]
                                 (if (< i (alength flat))
                                   (let [v (aget flat i)]
                                     (recur (inc i) (+ s (* v v))))
                                   s))
                      trace-norm (Math/sqrt trace-sq)
                      update-norm (* (double step-scale) trace-norm)]
                  (when (not= delta 0.0)
                    (p/weight-update-pure! weights active flat n na eta delta))
                  (let [kept (filterv (fn [[_ _ mx]] (>= (double mx) prune)) infos)
                        kept (if (> (count kept) cap)
                               (vec (take cap (sort-by (fn [[f _ mx]]
                                                         [(- (double mx)) (long f)])
                                                       kept)))
                               kept)
                        nm (into {} (map (fn [[f e _]] [f e])) kept)]
                    (recur (next gs) (assoc traces id nm)
                           (assoc stats id {:trace-norm trace-norm
                                            :update-norm update-norm}))))))
            [traces stats]))
        policy' (assoc policy :traces traces)
        policy' (if (contains? policy :rho-history)
                  (assoc policy' :rho-history
                         (ref-compact-rho (:rho-history policy) t))
                  policy')]
    [policy' group-stats]))

(defn- trace-snapshot-table [pol]
  (into {}
        (for [g (:groups pol)
              :let [gid (:id g)
                    t (get (:traces pol) gid)]]
          [gid (into {}
                     (for [f (p/trace-features pol gid)]
                       (let [e (p/trace-entry pol gid f)]
                         [(long f) {:step (long (:step e))
                                    :v (vec (:v e))}])))])))

(defn- trace-snapshot-ref [pol]
  (into {}
        (for [g (:groups pol)
              :let [gid (:id g)
                    tr (get (:traces pol) gid)]]
          [gid (into {}
                     (for [[f e] tr]
                       [(long f) {:step (long (:step e))
                                  :v (vec (:v e))}]))])))

(deftest sparse-traces-match-map-reference-parity
  (let [groups [{:id :g0 :actions 3} {:id :g1 :actions 2}]
        n 12
        opts {:eta 0.15 :lambda 0.8 :gamma 0.9 :tau 0.8
              :trace-cap 5 :trace-prune 1e-4 :epsilon 0.35
              :tau-schedule {:start 1.0 :end 0.5 :decisions 60}}
        real (p/make-policy groups n opts)
        ref (ref-make-policy groups n opts)
        r1 (rng/make-rng 123)
        r2 (rng/make-rng 123)
        fr (rng/make-rng 55)]
    (loop [i 0 real real ref ref]
      (when (< i 120)
        (let [k (+ 1 (rng/next-int! fr 4))
              raw (vec (repeatedly k #(rng/next-int! fr n)))
              phi (long-array (sort (distinct raw)))
              [real1 out1] (p/act! real phi r1)
              [ref1 out-ref] (ref-act! ref phi r2)
              _ (is (= (:actions out1) (:actions out-ref)) (str "actions step " i))
              _ (is (every? true?
                            (map (fn [^doubles a ^doubles b]
                                   (= (vec a) (vec b)))
                                 (:probs out1) (:probs out-ref)))
                    (str "probs step " i))
              _ (is (every? true?
                            (map (fn [^doubles a ^doubles b]
                                   (= (vec a) (vec b)))
                                 (:logits out1) (:logits out-ref)))
                    (str "logits step " i))
              delta (- (* 2.0 (rng/next-double! fr)) 1.0)
              [real2 st] (p/update-with-stats! real1 delta)
              [ref2 st-ref] (ref-update! ref1 delta)
              _ (is (= (mapv #(vec (:weights %)) (:groups real2))
                       (mapv #(vec (:weights %)) (:groups ref2)))
                    (str "weights step " i))
              _ (is (= (trace-snapshot-table real2) (trace-snapshot-ref ref2))
                    (str "traces step " i))
              _ (is (< (Math/abs (- (double (get-in st [:groups :g0 :trace-norm]))
                                    (double (get-in st-ref [:g0 :trace-norm]))))
                       1e-12)
                    (str "trace norm step " i))
              _ (is (< (Math/abs (- (double (get-in st [:groups :g1 :update-norm]))
                                    (double (get-in st-ref [:g1 :update-norm]))))
                       1e-12)
                    (str "update norm step " i))]
          (recur (inc i) real2 ref2))))))

(deftest capping-keeps-highest-trace-deterministically
  (let [run (fn [pol ops]
              (reduce (fn [pol [f delta]]
                        (let [[pol1 _] (p/act! pol (long-array [f]) nil)]
                          (p/update! pol1 delta)))
                      pol ops))
        mk (fn [lambda gamma cap]
            (p/make-policy [{:id :a :actions 2}] 8
                           {:eta 0.1 :lambda lambda :gamma gamma :tau 1.0
                            :trace-prune 0.0 :trace-cap cap}))]
    (testing "equal max-|trace| ties drop higher feature ids deterministically"
      (doseq [order [[0 1 2 3 4] [4 3 2 1 0]]]
        (let [pol (run (mk 1.0 1.0 3) (mapv (fn [f] [f 1.0]) order))]
          (is (= 3 (p/trace-count pol :a)))
          (is (= #{0 1 2} (set (p/trace-features pol :a)))))))
    (testing "decayed traces below cap are evicted before larger active traces"
      (let [pol (run (mk 0.5 0.5 2) [[0 0.0] [1 0.0] [2 0.0]])]
        (is (= 2 (p/trace-count pol :a)))
        (is (= #{1 2} (set (p/trace-features pol :a))))))))

;; --- read purity / ownership contract tests --------------------------------------------

(defn- snapshot-policy-state [pol]
  {:weights (mapv #(vec (:weights %)) (:groups pol))
   :traces (into {}
                 (for [g (:groups pol)
                       :let [gid (:id g)
                             t (get (:traces pol) gid)]]
                   [gid (if (contains? t :n)
                          {:ids (vec (:ids t))
                           :slot (vec (:slot t))
                           :vals (vec (:vals t))
                           :ts (vec (:ts t))
                           :n (long (:n t))}
                          {})]))
   :step (long (:step pol))
   :rho-history (:rho-history pol)})

(deftest policy-read-functions-are-pure
  (let [pol (p/make-policy [{:id :a :actions 3}] 8
                           {:eta 0.1 :lambda 0.8 :gamma 0.9 :tau 0.7
                            :epsilon 0.2})
        r (rng/make-rng 3)
        [p1 _] (p/act! pol (long-array [1 3]) r)
        p1 (p/update! p1 0.4)
        before (snapshot-policy-state p1)
        phi (long-array [0 2 5])
        phi-before (vec phi)]
    (is (some? (p/probabilities p1 phi)))
    (is (pos? (p/trace-count p1 :a)) "trace count readable")
    (is (p/trace-contains? p1 :a 1))
    (is (some? (p/trace-entry p1 :a 1)))
    (is (seq (p/trace-features p1 :a)))
    (is (= (p/effective-tau p1 3) (p/effective-tau p1 3)))
    (is (= before (snapshot-policy-state p1))
        "probabilities/trace inspection must not mutate weights/traces/step")
    (is (= phi-before (vec phi)) "read functions must not mutate phi")
    (testing "clear-traces returns fresh empty tables without mutating old tables"
      (let [cleared (p/clear-traces p1)]
        (is (zero? (p/trace-count cleared :a)))
        (is (= before (snapshot-policy-state p1)))
        (is (= (p/trace-count p1 :a) (p/trace-count p1 :a)))))
    (testing "documented single-owner aliasing: weights mutate in place"
      (let [pol (p/make-policy [{:id :a :actions 2}] 2
                               {:eta 0.5 :lambda 0.8 :gamma 0.9 :tau 1.0})
            w ^doubles (get-in pol [:groups 0 :weights])
            [pol1 _] (p/act! pol (long-array [0]) nil)
            pol2 (p/update! pol1 1.0)]
        (is (identical? w (get-in pol2 [:groups 0 :weights])))
        (is (some #(not (zero? (aget w (long %)))) (range (alength w))))))))

(defn- policy-table->legacy-traces [policy]
  (let [traces (:traces policy)]
    (into {}
          (for [g (:groups policy)]
            (let [id (:id g)
                  na (long (:actions g))
                  t (get traces id)]
              [id (if (and t (contains? t :n))
                    (let [^longs ids (:ids t)
                          ^longs ts (:ts t)
                          ^doubles vals (:vals t)
                          m (long (:n t))]
                      (into {}
                            (for [i (range m)
                                  :let [f (aget ids i)
                                        off (* i na)]]
                              [f {:step (aget ts i)
                                  :v (double-array
                                      (for [a (range na)] (aget vals (+ off a))))}])))
                    t)])))))

(deftest legacy-trace-maps-migrate-exactly
  (let [groups [{:id :g :actions 2} {:id :h :actions 3}]
        mk #(p/make-policy groups 8 {:eta 0.1 :lambda 0.8 :gamma 0.9 :tau 1.0})
        phi (long-array [1 3 5])
        step (fn [pol]
               (let [[pol _] (p/act! pol phi nil)]
                 (p/update! pol 0.7)))
        p1 (step (step (mk)))
        p2 (step (step (mk)))
        legacy (policy-table->legacy-traces p2)
        p2m (p/migrate-legacy-state (assoc p2 :traces legacy))]
    (is (every? #(not (contains? (:traces legacy) %)) [:ids :vals :ts :n]))
    (doseq [g (:groups p1) f [1 3 5]]
      (is (= (p/trace-entry p1 (:id g) f)
             (p/trace-entry p2m (:id g) f))))
    (is (= (p/trace-count p1 :g) (p/trace-count p2m :g)))
    (let [p1b (step p1)
          p2b (step p2m)]
      (doseq [[g1 g2] (map vector (:groups p1b) (:groups p2b))]
        (is (= (vec (:weights g1)) (vec (:weights g2)))))
      (doseq [g (:groups p1b) f [1 3 5]]
        (is (= (p/trace-entry p1b (:id g) f)
               (p/trace-entry p2b (:id g) f)))))))

(deftest dense-sdr-policy-normalizes-step-and-legacy-opt-out
  (let [phi (long-array (range 40))
        mk (fn [opts]
             (p/make-policy [{:id :a :actions 2}] 40
                            (merge {:eta 0.5 :lambda 0.0 :gamma 0.0
                                    :tau 1.0 :trace-prune 0.0} opts)))
        run (fn [pol]
              (let [[p1 _] (p/act! pol phi (rng/make-rng 3))
                    [_ st] (p/update-with-stats! p1 1.0)]
                (get-in st [:groups :a])))]
    (let [st (run (mk {}))]
      (is (< (Math/abs (- (double (:update-norm st))
                          (* (/ 0.5 40.0) (double (:trace-norm st)))))
             1e-9)
          "policy update norm uses eta/|phi| for dense SDR traces"))
    (let [st (run (mk {:step-normalize? false}))]
      (is (< (Math/abs (- (double (:update-norm st))
                          (* 0.5 (double (:trace-norm st)))))
             1e-9)
          "legacy opt-in preserves unscaled policy update norm"))))

(defn- policy-trace-norm [pol gid]
  (Math/sqrt
   (reduce + 0.0
           (for [f (p/trace-features pol gid)
                 :let [v (:v (p/trace-entry pol gid f))]
                 x v]
             (* (double x) (double x))))))

(deftest policy-clips-importance-ratios-and-bounds-long-episode-traces
  (let [groups [{:id :a :actions 3}]
        opts {:eta 0.1 :lambda 0.99 :gamma 0.99 :tau 1.0
              :epsilon 0.05 :trace-prune 0.0 :trace-cap 100000
              :step-normalize? true}
        pol0 (let [pol (p/make-policy groups 2 opts)
                   w ^doubles (get-in pol [:groups 0 :weights])]
               (aset w 4 5.0)
               (aset w 5 5.0)
               pol)
        r (rng/make-rng 17)
        step (fn [pol]
               (let [[pol' _] (p/act! pol (long-array [0 1]) r)]
                 (p/update! pol' 0.0)))
        norms (loop [pol pol0 i 0 out {}]
                (if (< i 1000)
                  (let [pol' (step pol)]
                    (recur pol' (inc i)
                           (if (contains? #{499 999} i)
                             (assoc out i (policy-trace-norm pol' :a))
                             out)))
                  out))]
    (is (pos? (double (get norms 499))))
    (is (< (double (get norms 999)) 10.0)
        "clipped importance ratios keep traces bounded over a long episode")
    (is (< (double (get norms 999)) (* 5.0 (double (get norms 499))))
        "trace norm does not grow exponentially once rho is clipped")))

(deftest policy-rho-current-increment-unclipped-carried-clipped
  (let [pi0 (/ 1.0 (+ 1.0 (Math/exp 4.0)))
        pi1 (- 1.0 pi0)
        phi (long-array [0])
        seed (seed-for-actions [1 0] 2)
        opts {:eta 0.0 :lambda 0.8 :gamma 0.9 :tau 1.0 :epsilon 1.0}
        pol0 (make-logit-policy 1 2 [{0 0.0 1 4.0}] opts)
        r (rng/make-rng seed)
        [p1 o1] (p/act! pol0 phi r)
        e1 (:v (p/trace-entry p1 :a 0))
        rho-raw (* 2.0 pi1)]
    ;; chosen action1 has raw rho = 2*pi1 > 1; the new increment uses it
    ;; unclipped while the rho-history carries the clipped ratio.
    (is (= [1] (:actions o1)))
    (is (< (Math/abs (- (- (* rho-raw pi0)) (double (first e1)))) 1e-9))
    (is (< (Math/abs (- (* rho-raw pi0) (double (second e1)))) 1e-9)
        "current-step increment uses unclipped pi/b")
    (is (= 0.0 (double (get-in p1 [:rho-history :a 1 :log])))
        "carried rho history stays clipped at one for future traces")))
