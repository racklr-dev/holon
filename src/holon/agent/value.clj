(ns holon.agent.value
  "TD(0)/TD(lambda) critic over sparse features: V(s) = sum_i w_i x_i.
  Weights are updated in place; the critic map carries optional TD(lambda)
  sparse eligibility traces and visit counts for visit-scaled steps."
  )

(set! *unchecked-math* true)

(def ^:private trace-cap 4096)
(def ^:private trace-prune 1e-5)

(defn make-critic
  "Create a critic. Options: :alpha (default 0.05), :gamma (default 1.0),
  :lambda (default 0.0 = TD(0), bit-identical and no trace state),
  :visit-kappa (default nil = off; C2 visit-scaled step)."
  ([n] (make-critic n {}))
  ([n {:keys [alpha gamma lambda visit-kappa]
       :or {alpha 0.05 gamma 1.0}}]
   (let [n (long n)
         lam (double (or lambda 0.0))
         _ (when-not (and (>= lam 0.0) (<= lam 1.0))
             (throw (ex-info "critic :lambda must be in [0,1]" {:lambda lambda})))
         _ (when (and visit-kappa (neg? (double visit-kappa)))
             (throw (ex-info "critic :visit-kappa must be non-negative"
                             {:visit-kappa visit-kappa})))
         c (cond-> {:n n
                    :weights (double-array n)
                    :alpha (double alpha)
                    :gamma (double gamma)}
             (pos? lam)
             (assoc :lambda lam :step 0 :traces {})
             (some? visit-kappa)
             (assoc :visit-kappa (double visit-kappa)
                    :visits (long-array n)))]
     c)))

(defn estimate
  "V(s) for sparse feature bits `phi`."
  ^double [{:keys [weights]} ^longs phi]
  (let [^doubles w weights]
    (loop [i 0 acc 0.0]
      (if (< i (alength phi))
        (recur (inc i) (+ acc (aget w (aget phi i))))
        acc))))

(defn td-error
  "r + gamma * (1 - done) * V(next) - V(s)."
  ^double [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [v (estimate critic phi)
        vn (if done? 0.0 (estimate critic next-phi))
        gamma (double (:gamma critic))]
    (+ reward (- (* gamma vn) v))))

(defn clear-traces
  "Empty a critic's TD(lambda) trace table at episode boundaries. Returns the
  critic unchanged (including no new keys) when TD(lambda) is off."
  [critic]
  (if (contains? critic :traces)
    (assoc critic :traces {})
    critic))

(defn trace-norm
  "L2 norm of the stored TD(lambda) trace table (0.0 when off)."
  ^double [critic]
  (if-let [tr (:traces critic)]
    (Math/sqrt
     (reduce + 0.0
             (for [[_ e] tr]
               (let [v (double (:v e))] (* v v)))))
    0.0))

(defn- feature-alpha ^double [visits ^double alpha0 ^double kappa ^long f]
  (if visits
    (* alpha0 (+ 1.0 (/ kappa (+ 1.0 (double (aget ^longs visits f))))))
    alpha0))

(defn- update-alpha-acc [acc ^double a]
  (let [n (inc (long (:n acc)))
        mn (min (double (:min acc)) a)
        mx (max (double (:max acc)) a)
        sum (+ (double (:sum acc)) a)]
    {:n n :min mn :max mx :sum sum}))

(defn- alpha-stats [acc]
  (let [n (long (:n acc))]
    {:n n
     :min (if (pos? n) (double (:min acc)) 0.0)
     :max (if (pos? n) (double (:max acc)) 0.0)
     :mean (if (pos? n) (/ (double (:sum acc)) (double n)) 0.0)}))

(defn learn-with-stats!
  "One critic update. Returns [critic' delta stats] where stats has
  :trace-norm (L2 norm of trace entries used for the update; 0 when TD(0))
  and :alpha-stats {:n :min :mean :max} over updated features. With lambda=0
  and visit-kappa off this is the exact TD(0) path and critic' is bit-identical
  to the input critic map."
  [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [delta (td-error critic phi reward next-phi done?)
        lambda (double (or (:lambda critic) 0.0))
        visits (:visits critic)
        kappa (double (or (:visit-kappa critic) 0.0))
        alpha0 (double (:alpha critic))
        ^doubles w (:weights critic)
        gamma (double (:gamma critic))]
    (if (and (<= lambda 0.0) (nil? visits))
      ;; Exact original TD(0) path (bit-identical, no trace/step state).
      (let [nphi (alength phi)]
        (dotimes [i nphi]
          (let [idx (aget phi i)]
            (aset w idx (+ (aget w idx) (* alpha0 delta)))))
        [critic delta
         {:trace-norm 0.0
          :alpha-stats {:n nphi :min alpha0 :mean alpha0 :max alpha0}}])
      (let [nphi (alength phi)
            active (vec (for [i (range nphi)] (long (aget phi i))))
            active-set (set active)]
        (if (pos? lambda)
          ;; TD(lambda): lazy-decay sparse traces, set active to 1, update
          ;; weights for every trace entry, then prune/cap stored traces.
          ;; Visits count only features active in the current phi (matching
          ;; TD(0)), not every decayed trace entry updated this step.
          (let [t (inc (long (or (:step critic) 0)))
                base (* gamma lambda)
                old (or (:traces critic) {})
                decayed (into {}
                              (for [[f e] old
                                    :let [f (long f)
                                          gap (- t (long (:step e 0)))
                                          factor (if (zero? gap) 1.0
                                                     (Math/pow base (double gap)))
                                          v (* factor (double (:v e 0.0)))]]
                                [f {:step t :v v}]))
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
                          a (feature-alpha visits alpha0 kappa f)
                          _ (when (and visits (contains? active-set f))
                              (aset ^longs visits f (inc (aget ^longs visits f))))
                          _ (aset w f (+ (aget w f) (* a delta e)))
                          acc' (update-alpha-acc acc a)]
                      (recur (rest xs) acc' (+ tsq (* e e))))
                    {:acc-assoc acc :trace-sq tsq}))
                trace-norm (Math/sqrt (double trace-sq))
                kept0 (into {}
                            (for [[f e] with-active
                                  :when (>= (Math/abs (double (:v e))) trace-prune)]
                              [(long f) e]))
                kept (if (> (count kept0) trace-cap)
                       (into {} (take trace-cap
                                      (sort-by (fn [[f e]]
                                                 [(- (Math/abs (double (:v e)))) (long f)])
                                               kept0)))
                       kept0)]
            [(assoc critic :step t :traces kept) delta
             {:trace-norm trace-norm
              :alpha-stats (alpha-stats acc-assoc)}])
          ;; C2 only (TD(0) with per-feature visit-scaled step)
          (let [fs (vec (distinct active))
                {:keys [acc]}
                (loop [xs fs acc {:n 0 :min Double/POSITIVE_INFINITY
                                  :max Double/NEGATIVE_INFINITY :sum 0.0}]
                  (if (seq xs)
                    (let [f (long (first xs))
                          a (feature-alpha visits alpha0 kappa f)
                          _ (aset ^longs visits f (inc (aget ^longs visits f)))
                          _ (aset w f (+ (aget w f) (* a delta)))
                          acc' (update-alpha-acc acc a)]
                      (recur (rest xs) acc'))
                    {:acc acc}))]
            [critic delta
             {:trace-norm 0.0
              :alpha-stats (alpha-stats acc)}]))))))

(defn learn-with-state!
  "One update returning [critic' delta]; see learn-with-stats! for details."
  [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [[c d _] (learn-with-stats! critic phi reward next-phi done?)]
    [c d]))

(defn learn!
  "One TD(0)/TD(lambda) update; updates weights (and visits) in place and
  returns the TD error. For TD(lambda) prefer learn-with-state! so the
  returned critic map carrying updated traces is retained."
  ^double [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [[_ d _] (learn-with-stats! critic phi reward next-phi done?)]
    d))
