(ns holon.agent.value-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.value :as v]
            [holon.rng :as rng]))

(deftest td0-converges-on-random-walk
  (let [critic (v/make-critic 5 {:alpha 0.05 :gamma 1.0})
        r (rng/make-rng 7)]
    (dotimes [_ 50000]
      (let [s (+ 1 (rng/next-int! r 3))
            right? (< (rng/next-double! r) 0.5)
            s' (if right? (inc s) (dec s))
            reward (if (= s' 4) 1.0 0.0)
            done? (or (= s' 0) (= s' 4))]
        (v/learn! critic (long-array [s]) reward (long-array [s']) done?)))
    (is (< (Math/abs (- (v/estimate critic (long-array [1])) 0.25)) 0.12))
    (is (< (Math/abs (- (v/estimate critic (long-array [2])) 0.5)) 0.12))
    (is (< (Math/abs (- (v/estimate critic (long-array [3])) 0.75)) 0.12))))

(deftest done-stops-bootstrap
  (let [c (v/make-critic 4 {:alpha 1.0 :gamma 0.5})]
    (v/learn! c (long-array [0]) 1.0 (long-array [1]) true)
    (is (= 1.0 (v/estimate c (long-array [0]))))
    (is (= 0.0 (v/estimate c (long-array [1]))))
    (let [c2 (v/make-critic 4 {:alpha 1.0 :gamma 0.5})]
      (v/learn! c2 (long-array [0]) 1.0 (long-array [1]) false)
      (is (= 1.0 (v/estimate c2 (long-array [0]))))
      (is (= 0.0 (v/estimate c2 (long-array [1])))))))

(deftest td-lambda-visits-count-active-features-only
  (let [opts {:alpha 0.1 :gamma 0.9 :visit-kappa 1.0}
        phi1 (long-array [0])
        phi2 (long-array [1])
        c0 (v/make-critic 4 (assoc opts :lambda 0.8))
        [c1 _ _] (v/learn-with-stats! c0 phi1 1.0 phi2 false)
        visits1 (vec (:visits c1))
        [c2 _ _] (v/learn-with-stats! c1 phi2 0.0 phi2 false)
        visits2 (vec (:visits c2))
        d0 (v/make-critic 4 opts)
        [d1 _ _] (v/learn-with-stats! d0 phi1 1.0 phi2 false)
        td0-visits1 (vec (:visits d1))
        [d2 _ _] (v/learn-with-stats! d1 phi2 0.0 phi2 false)
        td0-visits2 (vec (:visits d2))]
    (is (= [1 0 0 0] td0-visits1))
    (is (= [1 1 0 0] td0-visits2))
    (is (= [1 0 0 0] visits1)
        "one activation increments only the active feature's visit count")
    (is (= [1 1 0 0] visits2)
        "decayed trace feature is not counted as a visit again")
    (is (= td0-visits2 visits2)
        "TD(lambda) visit counts match TD(0) for the same activations")))

;; --- differential parity vs the original persistent-map critic reference ----------------

(def ^:private ref-trace-cap 4096)
(def ^:private ref-trace-prune 1e-5)

(defn- update-alpha-acc-ref [acc a]
  (let [n (inc (long (:n acc)))
        mn (min (double (:min acc)) (double a))
        mx (max (double (:max acc)) (double a))
        sum (+ (double (:sum acc)) (double a))]
    {:n n :min mn :max mx :sum sum}))

(defn- alpha-stats-ref [acc]
  (let [n (long (:n acc))]
    {:n n
     :min (if (pos? n) (double (:min acc)) 0.0)
     :max (if (pos? n) (double (:max acc)) 0.0)
     :mean (if (pos? n) (/ (double (:sum acc)) (double n)) 0.0)}))

(defn- feature-alpha-ref [visits alpha0 kappa f]
  (if visits
    (* alpha0 (+ 1.0 (/ (double kappa)
                        (+ 1.0 (double (aget ^longs visits f))))))
    alpha0))

(defn- ref-learn-with-stats! [critic ^longs phi reward next-phi done?]
  (let [delta (v/td-error critic phi reward next-phi done?)
        lambda (double (or (:lambda critic) 0.0))
        visits (:visits critic)
        kappa (double (or (:visit-kappa critic) 0.0))
        alpha0 (double (:alpha critic))
        ^doubles w (:weights critic)
        gamma (double (:gamma critic))
        norm (if (false? (:step-normalize? critic))
               1.0
               (max 1.0 (double (alength phi))))
        eff (fn [a] (if (== norm 1.0) (double a) (/ (double a) norm)))]
    (if (and (<= lambda 0.0) (nil? visits))
      (let [nphi (alength phi)
            a0 (eff alpha0)]
        (dotimes [i nphi]
          (let [idx (aget phi i)]
            (aset w idx (+ (aget w idx) (* a0 delta)))))
        [critic delta
         {:trace-norm 0.0
          :alpha-stats {:n nphi :min a0 :mean a0 :max a0}}])
      (let [nphi (alength phi)
            active (vec (for [i (range nphi)] (long (aget phi i))))
            active-set (set active)]
        (if (pos? lambda)
          (let [t (inc (long (or (:step critic) 0)))
                base (* gamma lambda)
                old (or (:traces critic) {})
                decayed (into {}
                              (for [[f e] old
                                    :let [f (long f)
                                          gap (- t (long (:step e 0)))
                                          factor (if (zero? gap) 1.0
                                                     (Math/pow base (double gap)))
                                          vv (* factor (double (:v e 0.0)))]]
                                [f {:step t :v vv}]))
                with-active (reduce (fn [m f]
                                      (assoc m (long f) {:step t :v 1.0}))
                                    decayed active)
                ks (vec (sort (keys with-active)))
                {:keys [acc-assoc trace-sq]}
                (loop [xs ks acc {:n 0 :min Double/POSITIVE_INFINITY
                                  :max Double/NEGATIVE_INFINITY :sum 0.0}
                       tsq 0.0]
                  (if (seq xs)
                    (let [f (long (first xs))
                          e (double (:v (get with-active f)))
                          a (eff (feature-alpha-ref visits alpha0 kappa f))
                          _ (when (and visits (contains? active-set f))
                              (aset ^longs visits f (inc (aget ^longs visits f))))
                          _ (aset w f (+ (aget w f) (* a delta e)))
                          acc' (update-alpha-acc-ref acc a)]
                      (recur (rest xs) acc' (+ tsq (* e e))))
                    {:acc-assoc acc :trace-sq tsq}))
                trace-norm (Math/sqrt (double trace-sq))
                kept0 (into {}
                            (for [[f e] with-active
                                  :when (>= (Math/abs (double (:v e))) ref-trace-prune)]
                              [(long f) e]))
                kept (if (> (count kept0) ref-trace-cap)
                       (into {} (take ref-trace-cap
                                      (sort-by (fn [[f e]]
                                                 [(- (Math/abs (double (:v e))))
                                                  (long f)])
                                               kept0)))
                       kept0)]
            [(assoc critic :step t :traces kept) delta
             {:trace-norm trace-norm
              :alpha-stats (alpha-stats-ref acc-assoc)}])
          (let [fs (vec (distinct active))
                {:keys [acc]}
                (loop [xs fs acc {:n 0 :min Double/POSITIVE_INFINITY
                                  :max Double/NEGATIVE_INFINITY :sum 0.0}]
                  (if (seq xs)
                    (let [f (long (first xs))
                          a (eff (feature-alpha-ref visits alpha0 kappa f))
                          _ (aset ^longs visits f (inc (aget ^longs visits f)))
                          _ (aset w f (+ (aget w f) (* a delta)))
                          acc' (update-alpha-acc-ref acc a)]
                      (recur (rest xs) acc'))
                    {:acc acc}))]
            [critic delta
             {:trace-norm 0.0
              :alpha-stats (alpha-stats-ref acc)}]))))))

(defn- trace-snapshot-critic [critic]
  (into {}
        (for [f (v/trace-features critic)]
          (let [e (v/trace-entry critic f)]
            [(long f) {:step (long (:step e)) :v (double (:v e))}]))))

(deftest sparse-traces-match-map-reference-parity
  (doseq [[label opts] [["tdlambda+visits"
                         {:alpha 0.1 :gamma 0.95 :lambda 0.8 :visit-kappa 5.0}]
                        ["tdlambda" {:alpha 0.1 :gamma 0.9 :lambda 0.6}]]]
    (testing label
      (let [real0 (v/make-critic 16 opts)
            ref0 (v/make-critic 16 opts)
            r (rng/make-rng 77)
            phi-rng (rng/make-rng 88)]
        (loop [i 0 real real0 ref ref0]
          (when (< i 120)
            (let [mk-phi (fn [] (let [k (+ 1 (rng/next-int! phi-rng 5))]
                                  (long-array
                                   (sort (repeatedly k #(rng/next-int! phi-rng 16))))))
                  phi (mk-phi)
                  next-phi (mk-phi)
                  reward (- (* 2.0 (rng/next-double! r)) 1.0)
                  done? (zero? (mod (inc i) 23))
                  [real1 d1 st1] (v/learn-with-stats! real phi reward next-phi done?)
                  [ref1 d2 st2] (ref-learn-with-stats! ref phi reward next-phi done?)]
              (is (= d1 d2) (str label " delta step " i))
              (is (= (vec (:weights real1)) (vec (:weights ref1)))
                  (str label " weights step " i))
              (when (:visits real1)
                (is (= (vec (:visits real1)) (vec (:visits ref1)))
                    (str label " visits step " i)))
              (is (= (trace-snapshot-critic real1) (:traces ref1))
                  (str label " traces step " i))
              (is (< (Math/abs (- (double (:trace-norm st1))
                                  (double (:trace-norm st2))))
                     1e-12)
                  (str label " trace norm step " i))
              (is (= (long (get-in st1 [:alpha-stats :n]))
                     (long (get-in st2 [:alpha-stats :n]))))
              (doseq [k [:min :max :mean]]
                (is (< (Math/abs (- (double (get-in st1 [:alpha-stats k]))
                                    (double (get-in st2 [:alpha-stats k]))))
                       1e-12)
                    (str label " alpha " k " step " i)))
              (recur (inc i) real1 ref1))))))))

;; --- read purity / ownership contract tests --------------------------------------------

(defn- snapshot-critic-state [critic]
  {:weights (vec (:weights critic))
   :visits (when (:visits critic) (vec (:visits critic)))
   :step (:step critic)
   :traces (let [t (:traces critic)]
             (if (contains? t :n)
               {:ids (vec (:ids t))
                :slot (vec (:slot t))
                :vals (vec (:vals t))
                :ts (vec (:ts t))
                :n (long (:n t))}
               {}))})

(deftest critic-read-functions-are-pure
  (let [c0 (v/make-critic 8 {:alpha 0.1 :gamma 0.9 :lambda 0.8
                             :visit-kappa 3.0})
        phi (long-array [1 4])
        next-phi (long-array [2])
        [c1 _] (v/learn-with-state! c0 phi 0.5 next-phi false)
        before (snapshot-critic-state c1)
        phi-before (vec phi)
        next-before (vec next-phi)]
    (is (number? (v/estimate c1 (long-array [1 2]))))
    (is (number? (v/td-error c1 phi 0.5 next-phi false)))
    (is (pos? (v/trace-norm c1)))
    (is (pos? (v/trace-count c1)))
    (is (v/trace-contains? c1 1))
    (is (some? (v/trace-entry c1 1)))
    (is (seq (v/trace-features c1)))
    (is (= before (snapshot-critic-state c1))
        "read functions must not mutate weights/visits/traces/step")
    (is (= phi-before (vec phi)))
    (is (= next-before (vec next-phi)))
    (testing "clear-traces returns empty table without mutating prior table"
      (let [c2 (v/clear-traces c1)]
        (is (zero? (v/trace-count c2)))
        (is (= before (snapshot-critic-state c1)))
        (is (= (vec (:weights c1)) (vec (:weights c2))))
        (is (= (:step c1) (:step c2)))))
    (testing "documented single-owner aliasing: weights/visits/trace arrays shared"
      (let [c (v/make-critic 4 {:alpha 0.5 :gamma 0.0 :lambda 0.8
                                :visit-kappa 1.0})
            w ^doubles (:weights c)
            vis ^longs (:visits c)
            [c1 _] (v/learn-with-state! c (long-array [0]) 1.0
                                        (long-array []) true)
            vals1 (:vals (:traces c1))
            [c2 _] (v/learn-with-state! c1 (long-array [1]) 0.5
                                        (long-array []) true)]
        (is (identical? w (:weights c2)))
        (is (identical? vis (:visits c2)))
        (is (identical? vals1 (:vals (:traces c2))))
        (is (not (zero? (aget w 0))))
        (is (pos? (aget vis 0)))))))

(deftest trace-cap-eviction-deterministic
  (let [c0 (v/make-critic 5000 {:alpha 0.1 :gamma 1.0 :lambda 1.0})
        [c1 _ _] (v/learn-with-state! c0 (long-array (range 4200)) 0.0
                                     (long-array []) false)
        feats (set (v/trace-features c1))]
    (is (= 4096 (v/trace-count c1)))
    (is (= (set (range 4096)) feats)
        "equal-magnitude traces drop highest feature ids deterministically")
    (is (every? #(= 1.0 (:v (v/trace-entry c1 %))) (range 0 4096 113)))))

(defn- critic-table->legacy-traces [critic]
  (let [t (:traces critic)]
    (if (and t (contains? t :n))
      (let [^longs ids (:ids t)
            ^longs ts (:ts t)
            ^doubles vals (:vals t)
            m (long (:n t))]
        (into {}
              (for [i (range m)]
                [(aget ids i) {:step (aget ts i) :v (aget vals i)}])))
      t)))

(deftest legacy-trace-maps-migrate-exactly
  (let [mk #(v/make-critic 8 {:alpha 0.1 :gamma 0.9 :lambda 0.8})
        phi (long-array [1 3 5])
        next-phi (long-array [2 4])
        learn (fn [c]
                (let [[c _ _] (v/learn-with-stats! c phi 1.0 next-phi false)]
                  c))
        c1 (learn (learn (mk)))
        c2 (learn (learn (mk)))
        legacy (critic-table->legacy-traces c2)
        c2m (v/migrate-legacy-state (assoc c2 :traces legacy))]
    (is (every? #(not (contains? legacy %)) [:ids :vals :ts :n]))
    (doseq [f [1 2 3 4 5]]
      (is (= (v/trace-entry c1 f) (v/trace-entry c2m f))))
    (is (= (v/trace-count c1) (v/trace-count c2m)))
    (let [c1b (learn c1)
          c2b (learn c2m)]
      (is (= (vec (:weights c1b)) (vec (:weights c2b))))
      (is (= (v/trace-count c1b) (v/trace-count c2b)))
      (doseq [f [1 2 3 4 5]]
        (is (= (v/trace-entry c1b f) (v/trace-entry c2b f)))))))

(deftest dense-sdr-normalizes-step-size-and-legacy-opt-out
  (let [phi (long-array (range 40))
        c (v/make-critic 40 {:alpha 0.1 :gamma 0.0})
        [c1 _ _] (v/learn-with-stats! c phi 1.0 (long-array []) true)
        w ^doubles (:weights c1)]
    (is (< (Math/abs (- 0.1 (v/estimate c1 phi))) 1e-9)
        "one dense TD(0) step changes V by alpha*delta")
    (dotimes [i 40]
      (is (< (Math/abs (- (/ 0.1 40.0) (aget w i))) 1e-12))))
  (let [phi (long-array (range 40))
        c (v/make-critic 40 {:alpha 0.1 :gamma 0.0})]
    (dotimes [_ 200]
      (v/learn! c phi 1.0 phi false))
    (is (< (Math/abs (- 1.0 (v/estimate c phi))) 1e-6)
        "repeated dense updates converge instead of diverging"))
  (let [phi (long-array (range 40))
        c (v/make-critic 40 {:alpha 0.1 :gamma 0.9 :lambda 0.8})
        [c1 _ _] (v/learn-with-stats! c phi 1.0 (long-array []) true)]
    (is (< (Math/abs (- 0.1 (v/estimate c1 phi))) 1e-9)
        "TD(lambda) traces are scaled by the same dense-SDR step norm"))
  (let [phi (long-array (range 40))
        c (v/make-critic 40 {:alpha 0.1 :gamma 0.9 :lambda 0.8 :visit-kappa 2.0})
        [c1 _ st] (v/learn-with-stats! c phi 1.0 (long-array []) true)]
    (is (< (Math/abs (- 0.3 (v/estimate c1 phi))) 1e-9)
        "visit-scaled alpha is also normalized by active feature count")
    (is (< (Math/abs (- (/ 0.3 40.0) (double (get-in st [:alpha-stats :mean]))))
           1e-12)))
  (let [phi (long-array (range 40))
        c (v/make-critic 40 {:alpha 0.1 :gamma 0.0 :step-normalize? false})
        [c1 _ _] (v/learn-with-stats! c phi 1.0 (long-array []) true)
        w ^doubles (:weights c1)]
    (is (< (Math/abs (- 0.1 (aget w 0))) 1e-12))
    (is (< (Math/abs (- 4.0 (v/estimate c1 phi))) 1e-9)
        "legacy opt-in preserves unscaled per-bit updates")))
