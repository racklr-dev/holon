(ns holon.agent.robustness-round2-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.credit :as c]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.agent.policy :as p]
            [holon.agent.state :as state]
            [holon.agent.toys :as toys]
            [holon.agent.value :as v]
            [holon.rng :as rng]))

(defn- approx? [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- weights [c]
  (vec (:weights c)))

(defn- const-env []
  (let [n (atom 0)]
    (reify env/Env
      (reset-env [_]
        (reset! n 0)
        {:features (long-array [0]) :need-values {}})
      (step-env [_ _]
        (let [k (swap! n inc)]
          {:observation {:features (long-array [0]) :need-values {}}
           :reward (if (= k 1) 1.0 0.5)
           :done? false})))))

(defn- run-chain
  "Run episodes of a linear chain: states are feature vectors, terminal
  transition carries reward 10 and no bootstrap; traces clear after each
  episode."
  [states n-inputs lambda episodes]
  (loop [c (v/make-critic n-inputs {:alpha 0.002 :gamma 0.95 :lambda lambda})
         ep 0]
    (if (< ep episodes)
      (let [c-end
            (loop [c c i 0]
              (if (< i (count states))
                (let [last? (= i (dec (count states)))
                      phi (long-array (nth states i))
                      next-phi (long-array (if last? [] (nth states (inc i))))
                      reward (if last? 10.0 0.0)
                      [c' _] (v/learn-with-state! c phi reward next-phi last?)]
                  (recur c' (inc i)))
                c))]
        (recur (v/clear-traces c-end) (inc ep)))
      c)))

(deftest c1-critic-td-lambda
  (testing "lambda=0 / no option is bit-identical TD(0) with no trace state"
    (let [run (fn [opts]
                (let [c0 (v/make-critic 4 (merge {:alpha 0.2 :gamma 0.5} opts))
                      [c1 d1] (v/learn-with-state! c0 (long-array [0 2]) 1.0
                                                   (long-array [1]) false)
                      [c2 d2] (v/learn-with-state! c1 (long-array [1]) 0.5
                                                   (long-array [0 1]) true)]
                  [c2 [d1 d2]]))
          [c-none ds-none] (run {})
          [c-zero ds-zero] (run {:lambda 0.0})]
      (is (= ds-none ds-zero))
      (is (= (weights c-none) (weights c-zero)))
      (is (= (state/encode c-none) (state/encode c-zero)))
      (is (not (contains? c-none :traces)))
      (is (not (contains? c-none :step)))))
  (testing "manual TD(0) weights equal lambda=0 result"
    (let [c0 (v/make-critic 4 {:alpha 0.2 :gamma 0.5 :lambda 0.0})
          [c1 _] (v/learn-with-state! c0 (long-array [0 2]) 1.0
                                      (long-array [1]) false)
          [c2 _] (v/learn-with-state! c1 (long-array [1]) 0.5
                                      (long-array [0 1]) true)
          w (weights c2)]
      ;; phi [0 2] has two active features: normalized alpha 0.2/2 = 0.1.
      (is (approx? (nth w 0) 0.1))
      (is (approx? (nth w 1) 0.1))
      (is (approx? (nth w 2) 0.1))))
  (testing "two-step delayed reward: TD(lambda) backs value up faster"
    (let [run (fn [lambda]
                (let [c (v/make-critic 4 {:alpha 0.5 :gamma 1.0 :lambda lambda})
                      [c1 _] (v/learn-with-state! c (long-array [0]) 0.0
                                                  (long-array [1]) false)
                      [c2 _] (v/learn-with-state! c1 (long-array [1]) 1.0
                                                  (long-array []) true)]
                  [(v/estimate c2 (long-array [0]))
                   (v/estimate c2 (long-array [1]))]))
          td0 (run 0.0)
          tdl (run 1.0)]
      (is (approx? (nth td0 0) 0.0))
      (is (approx? (nth tdl 0) 0.5))
      (is (approx? (nth tdl 1) 0.5))
      (is (> (nth tdl 0) (nth td0 0)))))
  (testing "trace table prunes below 1e-5 and caps at 4096"
    (let [c0 (v/make-critic 8 {:alpha 0.1 :gamma 0.5 :lambda 1.0})
          [c1 _] (v/learn-with-state! c0 (long-array [0]) 1.0
                                      (long-array [0]) false)
          c2 (reduce (fn [c _]
                       (first (v/learn-with-state! c (long-array [7]) 0.0
                                                   (long-array [7]) false)))
                     c1 (range 20))]
      (is (not (v/trace-contains? c2 0))
          (str "old trace 0 should be pruned: " (v/trace-features c2))))
    (let [c0 (v/make-critic 5000 {:alpha 0.01 :gamma 1.0 :lambda 1.0})
          [c1 _] (v/learn-with-state! c0 (long-array (range 4097)) 0.0
                                      (long-array []) false)]
      (is (= 4096 (v/trace-count c1)))))
  (testing "clear-traces empties trace table; terminal step clears critic traces"
    (let [e (let [n (atom 0)]
              (reify env/Env
                (reset-env [_] {:features (long-array [0]) :need-values {}})
                (step-env [_ _]
                  (let [k (swap! n inc)]
                    {:observation {:features (long-array [0]) :need-values {}}
                     :reward (if (= k 2) 1.0 0.0)
                     :done? (= k 2)}))))
          a0 (loop/make-agent e
                              {:groups [{:id :act :actions 2}]
                               :n-inputs 1 :seed 1
                               :critic {:alpha 0.1 :gamma 0.9 :lambda 0.8}
                               :policy {:eta 0.01 :tau 1.0}})
          [a1 _] (loop/step! a0)]
      (is (seq (:traces (:critic a1)))
          "first nonterminal step leaves critic traces")
      (let [[a2 _] (loop/step! a1)]
        (is (empty? (:traces (:critic a2)))
            "terminal step clears critic traces alongside policy traces")))))

(deftest c1-chain-reproduction-and-relative-propagation
  (testing "documented two-state minimal reproduction (alpha-bound, not >=5)"
    (let [early (fn [c] (v/estimate c (long-array [0 2])))
          kill (fn [c] (v/estimate c (long-array [1 2])))
          td0 (run-chain [[0 2] [1 2]] 3 0.0 50)
          lam (run-chain [[0 2] [1 2]] 3 0.8 50)]
      (is (< (Math/abs (- (early td0) 0.49709)) 1e-3) (str (early td0)))
      (is (< (Math/abs (- (kill td0) 0.96268)) 1e-3) (str (kill td0)))
      (is (< (Math/abs (- (early lam) 0.84145)) 1e-3) (str (early lam)))
      (is (< (Math/abs (- (kill lam) 0.95411)) 1e-3) (str (kill lam)))))
  (testing "pre-registered 3-state chain: lambda=0.8 early V >= 1.25x TD(0)"
    (let [states [[0 3] [1 3] [2 3]]
          td0 (run-chain states 4 0.0 200)
          lam (run-chain states 4 0.8 200)
          td0-early (v/estimate td0 (long-array [0 3]))
          lam-early (v/estimate lam (long-array [0 3]))
          ratio (/ lam-early td0-early)]
      (is (< (Math/abs (- td0-early 1.7881)) 1e-2) (str td0-early))
      (is (< (Math/abs (- lam-early 2.6701)) 1e-2) (str lam-early))
      (is (>= ratio 1.25) (str "early ratio " ratio))
      (is (> ratio 1.0) (str "early ratio " ratio))))
  (testing "lambda=0 chain is bit-identical to TD(0)"
    (let [states [[0 3] [1 3] [2 3]]
          none (run-chain states 4 nil 200)
          zero (run-chain states 4 0.0 200)]
      (is (= (state/encode none) (state/encode zero))))))

(deftest critic-terminal-no-bootstrap-and-manual-clear
  (testing "done? true ignores next-phi for TD(0), TD(lambda) and C2"
    (doseq [[label opts] [["td0" {:alpha 0.1 :gamma 0.9}]
                          ["tdlambda" {:alpha 0.1 :gamma 0.9 :lambda 0.8}]
                          ["visit" {:alpha 0.1 :gamma 0.9 :visit-kappa 50}]]]
      (let [c0 (v/make-critic 4 opts)
            [c1 d1] (v/learn-with-state! c0 (long-array [0 1]) 2.0
                                         (long-array [2 3]) true)
            c0b (v/make-critic 4 opts)
            [c2 d2] (v/learn-with-state! c0b (long-array [0 1]) 2.0
                                         (long-array []) true)]
        (is (= d1 d2) label)
        (is (= (weights c1) (weights c2)) label)
        (is (approx? d1 2.0) label))))
  (testing "manual clear-traces empties traces but preserves weights/step"
    (let [c0 (v/make-critic 4 {:alpha 0.1 :gamma 0.9 :lambda 0.8})
          [c1 _] (v/learn-with-state! c0 (long-array [0 2]) 1.0
                                      (long-array [1]) false)
          c2 (v/clear-traces c1)]
      (is (seq (:traces c1)))
      (is (empty? (:traces c2)))
      (is (= (weights c1) (weights c2)))
      (is (= (:step c1) (:step c2))))))

(deftest c2-critic-visit-scaled-step
  (testing "first visit alpha0*(1+kappa), decays with visits"
    (let [c0 (v/make-critic 2 {:alpha 0.1 :gamma 0.0 :visit-kappa 50})
          [c1 d1] (v/learn-with-state! c0 (long-array [0]) 1.0
                                       (long-array [0]) false)
          ;; Weights are mutated in place: capture w1 before the second update.
          w1 (nth (weights c1) 0)
          [c2 d2] (v/learn-with-state! c1 (long-array [0]) 1.0
                                       (long-array [0]) false)
          w2 (nth (weights c2) 0)]
      (is (approx? d1 1.0))
      (is (approx? w1 5.1))
      (is (= 2 (aget ^longs (:visits c2) 0)))
      (is (approx? d2 -4.1))
      (is (approx? w2 (+ 5.1 (* 2.6 -4.1))))))
  (testing "option off/nil bit-identical TD(0) with no visits state"
    (let [run (fn [opts]
                (let [c (v/make-critic 3 (merge {:alpha 0.1 :gamma 0.5} opts))
                      [c1 _] (v/learn-with-state! c (long-array [0 2]) 1.0
                                                  (long-array [1]) false)
                      [c2 _] (v/learn-with-state! c1 (long-array [1]) 0.5
                                                  (long-array [0]) true)]
                  c2))
          off (run {})
          nilopt (run {:visit-kappa nil})]
      (is (= (state/encode off) (state/encode nilopt)))
      (is (not (contains? off :visits))))))

(deftest r3-advantage-scale-clip
  (let [scale-opts {:rate 0.05 :inner-clip 3.0 :floor 1.0 :clip 5.0}
        base-opts {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0
                   :advantage-baseline {:window 101}}]
    (testing "requires advantage-baseline"
      (is (thrown? Exception
                   (p/make-policy [{:id :act :actions 2}] 2
                                  {:advantage-scale scale-opts}))))
    (testing "scaled advantage bounded by clip and state tracks samples"
      (let [p0 (p/make-policy [{:id :act :actions 2}] 2
                              (assoc base-opts :advantage-scale scale-opts))
            r (rng/make-rng 4)
            deltas [4.0 -1.0 100.0 -2.0 3.0]
            states
            (loop [pol p0 xs deltas out []]
              (if (seq xs)
                (let [[pol' _] (p/act! pol (long-array [0]) r)
                      [pol'' stats] (p/update-with-stats! pol' (double (first xs)))]
                  (recur pol'' (rest xs)
                         (conj out {:stats stats :pol pol''})))
                out))
            sigs (map #(:update-signal (:stats %)) states)
            scaled (map #(get-in % [:stats :advantage-scale-state :last-scaled]) states)]
        (is (= 5 (count states)))
        (is (every? #(<= (Math/abs (double %)) 5.0) sigs))
        (is (every? #(<= (Math/abs (double %)) 5.0) scaled))
        (is (some #(> (Math/abs (double %)) 0.1) sigs))
        (is (every? #(number? (get-in % [:stats :advantage-scale-state :loc]))
                    states))
        (is (= 5 (get-in (peek states) [:stats :advantage-scale-state :samples])))))
    (testing "spike-robust scale keeps s modest after a 100 spike"
      (let [p0 (p/make-policy [{:id :act :actions 2}] 2
                              (assoc base-opts :advantage-scale scale-opts))
            r (rng/make-rng 4)
            [stats _]
            (reduce (fn [[_ st] d]
                      (let [[pol' _] (p/act! (:pol st) (long-array [0]) r)
                            [pol'' stats] (p/update-with-stats! pol' (double d))]
                        [stats {:pol pol'' :stats stats}]))
                    [nil {:pol p0}]
                    [4.0 3.0 2.0 1.0 100.0 1.0 1.0])]
        (is (< (double (get-in stats [:advantage-scale-state :s])) 20.0))))
    (testing "off nil/false bit-identical to R1 baseline"
      (let [run (fn [extra]
                  (let [pol0 (p/make-policy
                              [{:id :act :actions 2}] 3
                              (merge base-opts extra))
                        r (rng/make-rng 9)
                        deltas [4.0 -2.0 100.0 -1.0 2.0]]
                    (loop [pol pol0 xs deltas i 0]
                      (if (< i (count deltas))
                        (let [[pol' _] (p/act! pol (long-array [(mod i 3)]) r)]
                          (recur (p/update! pol' (double (nth xs i)))
                                 xs (inc i)))
                        pol))))
            p-base (run {})
            p-nil (run {:advantage-scale nil})
            p-false (run {:advantage-scale false})]
        (is (not (contains? p-base :advantage-scale)))
        (is (= (state/encode p-base) (state/encode p-nil)))
        (is (= (state/encode p-base) (state/encode p-false)))))))

(deftest a5-channel-normalization
  (testing "option off/nil/false bit-identical and no channel state"
    (let [run (fn [extra]
                (let [cr0 (c/make-credit
                           (merge {:w-drive 1.0 :w-env 1.0 :w-feedback 1.0
                                   :scale-rate 0.05 :scale-floor 1.0}
                                  extra))
                      [cr out] (reduce (fn [[cr out] sig]
                                         (let [[cr' r] (c/compose cr sig)]
                                           [cr' (conj out r)]))
                                       [cr0 []]
                                       [{:env-reward 1.0}
                                        {:env-reward -4.0 :drive-reduction 2.0}
                                        {:env-reward 100.0 :feedback 1.0}])]
                  [cr out]))
          [base out-base] (run {})
          [nilopt out-nil] (run {:channel-normalize nil})
          [falseopt out-false] (run {:channel-normalize false})]
      (is (not (contains? base :channel-ema)))
      (is (= base nilopt))
      (is (= base falseopt))
      (is (= out-base out-nil out-false))))
  (testing "per-channel abs-EMA scaling before weighting, then outer scaling"
    (let [cr0 (c/make-credit {:w-drive 1.0 :w-env 2.0 :w-feedback 3.0
                              :scale-rate 0.5 :scale-floor 1.0
                              :channel-normalize true})
          [cr1 r1] (c/compose cr0 {:drive-reduction 2.0 :env-reward -4.0
                                   :feedback 0.0})]
      ;; channel emas: drive 1.0, env 2.0, feedback 0.0; scales 1,2,1
      ;; normalized: 2, -2, 0; raw_norm = 2 + 2*(-2) + 0 = -2
      ;; outer ema = 1.0, scale 1.0, reward -2.0
      (is (= {:drive 1.0 :env 2.0 :feedback 0.0} (:channel-ema cr1)))
      (is (approx? (:last-raw cr1) -2.0))
      (is (approx? r1 -2.0))
      (is (approx? (:scale cr1) 1.0))
      (let [[cr2 r2] (c/compose cr1 {:drive-reduction 2.0 :env-reward -4.0
                                     :feedback 0.0})]
        ;; emas 1.5, 3.0, 0.0; normalized 4/3, -4/3, 0
        ;; raw_norm = 4/3 - 8/3 = -4/3; outer ema = .5*1 + .5*(4/3)=7/6
        (is (approx? (get-in cr2 [:channel-ema :drive]) 1.5))
        (is (approx? (get-in cr2 [:channel-ema :env]) 3.0))
        (is (approx? (:last-raw cr2) (/ -4.0 3.0)))
        (is (approx? (:ema cr2) (/ 7.0 6.0)))
        (is (approx? r2 (/ (/ -4.0 3.0) (/ 7.0 6.0)))))))
  (testing "preserves signs and does not center constant task reward"
    (let [cr0 (c/make-credit {:scale-rate 0.05 :scale-floor 1.0
                              :channel-normalize true})
          [cr1 r1] (c/compose cr0 {:env-reward -4.0})
          [cr2 r2] (c/compose cr1 {:env-reward -4.0})]
      (is (< r1 0.0))
      (is (< r2 0.0))
      (is (< (:last-raw cr2) 0.0))))
  (testing "channel-normalize is carried as credit state"
    (let [cr (c/make-credit {:channel-normalize true})]
      (is (contains? cr :channel-ema))
      (is (= 0.0 (get-in cr [:channel-ema :drive]))))))

(defn- round2-state-env [st]
  (reify env/Env
    (reset-env [_]
      (reset! st 0)
      {:features (long-array [0 2]) :need-values {}})
    (step-env [_ _]
      (let [k (swap! st inc)
            f (mod k 4)
            r (if (zero? (mod k 3)) 1.0 -0.25)]
        {:observation {:features (long-array [f (mod (+ f 1) 4)]) :need-values {}}
         :reward r :done? false}))))

(defn- run-state-steps [agent n]
  (loop [a agent i 0 log []]
    (if (< i n)
      (let [[a' info] (loop/step! a)]
        (recur a' (inc i)
               (conj log {:actions (:actions info) :reward (:reward info)})))
      [a log])))

(deftest critic-state-round-trip-mid-episode
  (let [st1 (atom 0)
        opts {:groups [{:id :act :actions 2}]
              :n-inputs 4 :seed 7 :needs []
              :policy {:eta 0.1 :lambda 0.8 :gamma 0.95 :tau 1.0
                       :advantage-baseline {:window 101}
                       :advantage-scale {:rate 0.05 :inner-clip 3.0
                                         :floor 1.0 :clip 5.0}}
              :critic {:alpha 0.05 :gamma 0.9 :lambda 0.8 :visit-kappa 50}
              :credit {:scale-rate 0.05 :scale-floor 1.0
                       :channel-normalize true}}
        a0 (loop/make-agent (round2-state-env st1) opts)
        [a1 _] (run-state-steps a0 2)
        saved (state/agent-state a1)
        saved-edn (state/state->edn saved)
        env-state @st1
        [orig-after orig-log] (run-state-steps a1 3)
        st2 (atom env-state)
        a2 (state/load-agent (state/edn->state saved-edn)
                             (round2-state-env st2))
        [restored-after restored-log] (run-state-steps a2 3)]
    (is (seq (:traces (:critic a1))))
    (is (some #(pos? (long %)) (:visits (:critic a1))))
    (is (= 2 (long (get-in a1 [:policy :advantage-scale :samples]))))
    (is (number? (get-in a1 [:policy :advantage-scale :loc])))
    (is (contains? (:credit a1) :channel-ema))
    (is (seq (:traces (:critic a2))))
    (is (= (vec (:visits (:critic a1))) (vec (:visits (:critic a2)))))
    (is (= (state/encode (:traces (:critic a1)))
           (state/encode (:traces (:critic a2))))
        "critic trace tables match after state round-trip")
    (is (= (get-in a1 [:policy :advantage-scale])
           (get-in a2 [:policy :advantage-scale])))
    (is (= (get-in a1 [:credit :channel-ema])
           (get-in a2 [:credit :channel-ema])))
    (is (= orig-log restored-log))
    (is (= @st1 @st2))
    (is (= (state/encode (state/agent-state orig-after))
           (state/encode (state/agent-state restored-after))))
    (is (= saved (state/edn->state saved-edn)))))

(deftest loop-round2-diagnostics
  (testing "critic trace norm and per-feature alpha stats exposed"
    (let [opts {:groups [{:id :act :actions 2}]
                :n-inputs 1 :seed 1 :needs []
                :critic {:alpha 0.01 :gamma 0.5 :lambda 0.8 :visit-kappa 50}
                :policy {:eta 0.01 :lambda 0.8 :gamma 0.95 :tau 1.0}
                :credit {:scale-rate 0.05 :scale-floor 1.0}}
          a0 (loop/make-agent (const-env) opts)
          [a1 i1] (loop/step! a0)]
      (is (contains? i1 :critic-trace-norm))
      (is (pos? (double (:critic-trace-norm i1))))
      (is (contains? i1 :critic-alpha-stats))
      (is (= 1 (long (get-in i1 [:critic-alpha-stats :n]))))
      (is (approx? (get-in i1 [:critic-alpha-stats :min]) 0.51))
      (is (approx? (get-in i1 [:critic-alpha-stats :max]) 0.51))
      (testing "diagnostics=false omits keys with bit-identical state"
        (let [a1f (first (loop/step! (loop/make-agent (const-env) opts) false))]
          (is (= (state/encode (dissoc a1 :env))
                 (state/encode (dissoc a1f :env))))))))
  (testing "advantage-scale state and update signal exposed"
    (let [opts {:groups [{:id :act :actions 2}]
                :n-inputs 1 :seed 1 :needs []
                :critic {:alpha 0.01 :gamma 0.0}
                :credit {:scale-rate 0.05 :scale-floor 1.0}
                :policy {:eta 0.01 :lambda 0.8 :gamma 0.95 :tau 1.0
                         :advantage-baseline {:window 101}
                         :advantage-scale {:rate 0.05 :inner-clip 3.0
                                           :floor 1.0 :clip 5.0}}}
          a0 (loop/make-agent (const-env) opts)
          [a1 i1] (loop/step! a0)
          [a2 i2] (loop/step! a1)]
      (is (contains? i2 :advantage-scale-state))
      (is (= 2 (long (get-in i2 [:advantage-scale-state :samples]))))
      (is (number? (get-in i2 [:update-signal])))
      (is (number? (get-in a2 [:policy :advantage-scale :loc])))
      (is (<= (Math/abs (double (:update-signal i2))) 5.0)))))

(def round2-arm-robustness
  [["A1 R3" {:advantage-baseline {:window 101}
             :advantage-scale {:rate 0.05 :inner-clip 3.0
                               :floor 1.0 :clip 5.0}}]
   ["A2 C1" {:critic-lambda-from-policy? true}]
   ;; A3 C2 is omitted here: its pre-registered toy gate failure (T3 ammo)
   ;; is documented explicitly in c2-t3-ammo-gate-documented-failure below.
   ["A4 C1+R3" {:advantage-baseline {:window 101}
                :advantage-scale {:rate 0.05 :inner-clip 3.0
                                  :floor 1.0 :clip 5.0}
                :critic-lambda-from-policy? true}]
   ["A4 C2+R3" {:advantage-baseline {:window 101}
                :advantage-scale {:rate 0.05 :inner-clip 3.0
                                  :floor 1.0 :clip 5.0}
                :critic {:visit-kappa 50}}]
   ["A5 channel-norm" {:channel-normalize true}]
   ["A6 C1+R3+channel" {:advantage-baseline {:window 101}
                        :advantage-scale {:rate 0.05 :inner-clip 3.0
                                          :floor 1.0 :clip 5.0}
                        :critic-lambda-from-policy? true
                        :channel-normalize true}]
   ["A6 C2+R3+channel" {:advantage-baseline {:window 101}
                        :advantage-scale {:rate 0.05 :inner-clip 3.0
                                          :floor 1.0 :clip 5.0}
                        :critic {:visit-kappa 50}
                        :channel-normalize true}]])

(deftest toys-t1-t8-thresholds-with-round2-mechanisms
  (doseq [[label rob] round2-arm-robustness]
    (testing (str "T1 " label)
      (let [pol (toys/t1-train {:robustness rob})
            pr (toys/t1-probs pol)]
        (doseq [c (range 3)]
          (let [probs (get pr c)]
            (is (> (nth probs (mod c 3)) 0.9) (str label " " c " " probs))
            (is (< (nth probs (mod (inc c) 3)) 0.1)
                (str label " " c " " probs))))))
    (testing (str "T2 " label)
      (let [traced (toys/t2-train {:lambda 0.9 :robustness rob})
            no-trace (toys/t2-train {:lambda 0.0 :robustness rob})
            tp (toys/t2-start-probs traced)
            np (toys/t2-start-probs no-trace)]
        (is (> (nth tp 0) 0.85) (str label " " tp))
        (is (< (nth np 0) 0.7) (str label " " np))))
    (testing (str "T3 " label)
      (let [ha (toys/t3-train 10.0 0.1 1200 rob)
            aa (toys/t3-train 0.1 10.0 1200 rob)
            hp (toys/t3-probs ha)
            ap (toys/t3-probs aa)]
        (when (:advantage-baseline rob)
          (is (contains? (:policy ha) :advantage-baseline)))
        (when (:advantage-scale rob)
          (is (contains? (:policy ha) :advantage-scale)))
        (when (:critic-lambda-from-policy? rob)
          (is (= 0.7 (double (:lambda (:critic ha)))))
          (is (contains? (:critic ha) :traces)))
        (when (:critic rob)
          (is (= 50.0 (double (:visit-kappa (:critic ha)))))
          (is (contains? (:critic ha) :visits)))
        (when (:channel-normalize rob)
          (is (contains? (:credit ha) :channel-ema)))
        (is (> (nth hp 0) 0.9) (str label " " hp))
        (is (> (nth ap 1) 0.9) (str label " " ap))))
    (testing (str "T4 " label)
      (let [{:keys [before after]} (toys/t4-flip {:robustness rob})]
        (is (> (nth before 0) 0.9) (str label " " before))
        (is (> (nth after 1) 0.9) (str label " " after))))
    (testing (str "T5 " label)
      (let [{:keys [final-uncertainty probs last-reward]} (toys/t5-run 700 rob)]
        (is (< (double final-uncertainty) 1e-9) label)
        (is (> (nth probs 0) 0.9) (str label " " probs))
        (is (< (nth probs 1) 0.1) (str label " " probs))
        (is (< (Math/abs (double last-reward)) 0.05) (str label " " last-reward))))
    (testing (str "T6 " label)
      (let [off (toys/t6-train false 1200 3 rob)
            on (toys/t6-train true 1200 3 rob)
            off-score (toys/t6-score off)
            on-score (toys/t6-score on)]
        (is (>= on-score 0.9) (str label " on " on-score " off " off-score))
        (is (>= on-score off-score)
            (str label " no-regression on " on-score " off " off-score))))
    (testing (str "T7 " label)
      (let [probs (toys/t7-probs (toys/t7-train {:robustness rob}))]
        (is (> (nth probs 0) 0.9) (str label " " probs))
        (is (< (nth probs 1) 0.1) (str label " " probs))))
    (testing (str "T8 " label)
      (let [model (toys/t8-train {:robustness rob})
            acc (toys/t8-eval model 30)]
        (is (> acc 0.85) (str label " accuracy " acc))))
    (testing (str "T6b " label)
      (let [off (toys/t6b-score (toys/t6b-train false 1200 3 rob))
            on (toys/t6b-score (toys/t6b-train true 1200 3 rob))]
        (is (>= on 0.9) (str label " T6b attention-on " on " off " off))
        (is (>= on off)
            (str label " T6b no-regression on " on " off " off))))))

(deftest c2-t3-ammo-gate-documented-failure
  ;; Pre-registered gate 3 (toys T1-T8 with mechanism on): fixed kappa=50
  ;; with the T3 bandit critic alpha 0.2 gives first-visit alpha 10.2 on
  ;; the single active feature; the health spec still learns but the ammo
  ;; spec collapses to action 0. C2 therefore stays opt-in and is rejected
  ;; for adoption (no tuning). This test records that gate failure.
  (let [rob {:critic {:visit-kappa 50}}
        ha (toys/t3-train 10.0 0.1 1200 rob)
        aa (toys/t3-train 0.1 10.0 1200 rob)
        hp (toys/t3-probs ha)
        ap (toys/t3-probs aa)]
    (is (> (nth hp 0) 0.9) (str "C2 T3 health " hp))
    (is (< (nth ap 1) 0.9)
        (str "C2 T3 ammo gate 3 fails (P(ammo)=" (nth ap 1) "): " ap))
    (is (= 50.0 (double (:visit-kappa (:critic aa)))))))
