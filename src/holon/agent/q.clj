(ns holon.agent.q
  "Generic per-group linear Q(lambda) actor option for holon.agent:
  Watkins' Q(lambda) with sparse eligibility traces, epsilon-greedy argmax
  with decaying epsilon, tie lowest action index. Traces live in bounded
  per-group sparse tables keyed [action feature] with lazy decay by
  gamma*lambda; strictly suboptimal (exploratory) actions cut the group's
  traces while tied actions do not. Traces are bounded per group by
  :trace-cap (dropping smallest max-|trace| entries) and :trace-prune.
  Targets use the composed learning reward passed by the loop/credit layer
  (needs/event shaping/credit apply). Opt-in; no defaults changed when unused."
  (:refer-clojure :exclude [update])
  (:require [holon.rng :as rng]))

(set! *unchecked-math* true)

(def defaults
  {:eta 0.01 :lambda 0.8 :gamma 0.95 :epsilon 0.1
   :epsilon-min 0.02 :epsilon-decay 0.9995 :rng-seed 17
   :trace-cap 4096 :trace-prune 1e-12})

(def ^:private trace-prune 1e-12)

(defn make-q-actor
  [groups n-inputs opts]
  (let [seed (long (or (:rng-seed opts) (:seed opts) 17))
        opts (merge defaults opts)
        n (long n-inputs)
        eps (double (:epsilon opts))
        eps-min (double (:epsilon-min opts))
        eps-dec (double (:epsilon-decay opts))
        lam (double (:lambda opts))
        gam (double (:gamma opts))
        eta (double (:eta opts))
        cap (long (or (:trace-cap opts) 4096))
        prune (double (or (:trace-prune opts) trace-prune))]
    (when-not (pos? n)
      (throw (ex-info "q-actor n-inputs must be positive" {:n-inputs n})))
    (when-not (and (>= eps 0.0) (<= eps 1.0)
                   (>= eps-min 0.0) (<= eps-min eps)
                   (pos? eps-dec) (<= eps-dec 1.0))
      (throw (ex-info "q-actor epsilon options out of range" {:options opts})))
    (when-not (and (>= lam 0.0) (<= lam 1.0) (>= gam 0.0) (<= gam 1.0)
                   (pos? eta))
      (throw (ex-info "q-actor lambda/gamma/eta out of range" {:options opts})))
    (when-not (pos? cap)
      (throw (ex-info "q-actor :trace-cap must be positive" {:trace-cap cap})))
    (when-not (>= prune 0.0)
      (throw (ex-info "q-actor :trace-prune must be non-negative"
                      {:trace-prune prune})))
    (let [gs (vec (map-indexed
                   (fn [i g]
                     (let [m (if (map? g) g {:actions g})
                           id (or (:id m) (keyword (str "group" (long i))))
                           na (long (:actions m))]
                       (when-not (pos? na)
                         (throw (ex-info "q-actor group needs positive :actions" {:group g})))
                       {:id id :actions na
                        :w (double-array (* na n))
                        :tr {}}))
                   groups))]
      (when-not (= (count gs) (count (distinct (map :id gs))))
        (throw (ex-info "duplicate q-actor group ids" {:ids (mapv :id gs)})))
      {:n-inputs n :groups gs
       :rng (rng/make-rng seed)
       :steps 0 :step 0 :epsilon eps :epsilon-min eps-min :epsilon-decay eps-dec
       :eta eta :lambda lam :gamma gam :rng-seed seed
       :trace-cap cap :trace-prune prune})))

(defn- q-values ^doubles [g ^longs phi n]
  (let [na (long (:actions g))
        ^doubles w (:w g)
        out (double-array na)]
    (dotimes [a na]
      (let [off (* a n)]
        (aset out a (loop [i 0 acc 0.0]
                      (if (< i (alength phi))
                        (recur (inc i) (+ acc (aget w (+ off (aget phi i)))))
                        acc)))))
    out))

(defn- argmax-doubles ^long [^doubles qs]
  (let [na (alength qs)]
    (loop [a 1 bi 0 bv (aget qs 0)]
      (if (< a na)
        (let [v (aget qs a)]
          (recur (inc a) (if (> v bv) a bi) (if (> v bv) v bv)))
        bi))))

(defn- max-q ^double [g ^longs phi n]
  (let [qs (q-values g phi n)]
    (loop [a 1 m (aget qs 0)]
      (if (< a (alength qs))
        (recur (inc a) (Math/max m (aget qs a)))
        m))))

(defn action-probabilities
  "Behavior probabilities per group for epsilon-greedy argmax (ties lowest
  index): epsilon/na uniform plus (1-epsilon) on the greedy action."
  [q ^longs phi]
  (let [n (long (:n-inputs q))
        eps (double (:epsilon q))]
    (mapv (fn [g]
            (let [na (long (:actions g))
                  qs (q-values g phi n)
                  best (argmax-doubles qs)
                  base (/ eps (double na))
                  probs (double-array na)]
              (dotimes [a na]
                (aset probs a (+ base (if (= a best) (- 1.0 eps) 0.0))))
              probs))
          (:groups q))))

(defn act
  "Epsilon-greedy argmax action selection; returns [q' action-indices]."
  [q ^longs phi]
  (let [eps (double (:epsilon q))
        r (:rng q)
        n (long (:n-inputs q))
        q' (assoc q
                  :steps (inc (long (:steps q)))
                  :epsilon (max (double (:epsilon-min q))
                                (* eps (double (:epsilon-decay q)))))]
    [q'
     (mapv (fn [g]
             (let [na (long (:actions g))]
               (if (< (rng/next-double! r) eps)
                 (rng/next-int! r na)
                 (argmax-doubles (q-values g phi n)))))
           (:groups q))]))

(defn- trace-sort-key [[k e]]
  (let [aa (long (first k))
        ff (long (second k))]
    [(- (Math/abs (double (:v e 0.0)))) aa ff]))

(defn- cap-traces [tr cap]
  (let [n (count tr)
        cap (long cap)]
    (if (<= n cap)
      tr
      (let [excess (- n cap)]
        (if (<= excess 4)
          (loop [m tr k (long excess)]
            (if (zero? k)
              m
              (let [worst (reduce (fn [best entry]
                                    (if (pos? (compare (trace-sort-key entry)
                                                       (trace-sort-key best)))
                                      entry
                                      best))
                                  (first m) m)]
                (recur (dissoc m (first worst)) (dec k)))))
          (into {} (take cap (sort-by trace-sort-key tr))))))))

(defn update
  "Watkins' Q(lambda) update: lazily decay sparse traces by gamma*lambda,
  cut all traces for a group only when the chosen action is strictly
  suboptimal there (qsa < max Q, so tied actions do not cut), add current
  active features on the chosen action, then W += eta*delta*trace over
  nonzero trace entries across all actions/features. Sparse trace tables are
  pruned below :trace-prune and capped at :trace-cap entries per group
  (dropping smallest max-|trace| entries deterministically). Optional `opts`
  map may carry {:eta effective-eta} to override the actor's :eta for this
  update. Returns q'."
  ([q ^longs phi action-indices reward next-phi done?]
   (update q phi action-indices reward next-phi done? nil))
  ([q ^longs phi action-indices reward next-phi done? opts]
   (let [gamma (double (:gamma q))
         lam (double (:lambda q))
         eta (double (if (and opts (number? (:eta opts)))
                       (:eta opts)
                       (:eta q)))
         dec (* gamma lam)
         n (long (:n-inputs q))
         m (alength phi)
         t (inc (long (or (:step q) 0)))
         prune (double (or (:trace-prune q) trace-prune))
         cap (long (or (:trace-cap q) 4096))
         active (vec (distinct (for [i (range m)] (long (aget phi i)))))
         groups' (loop [gs (:groups q) acts action-indices out []]
                   (if (seq gs)
                     (let [g (first gs)
                           a (long (first acts))
                           ^doubles w (:w g)
                           old-tr (or (:tr g) {})
                           qs (q-values g phi n)
                           qsa (aget qs a)
                           maxq (loop [ai 1 mx (aget qs 0)]
                                  (if (< ai (alength qs))
                                    (recur (inc ai) (Math/max mx (aget qs ai)))
                                    mx))
                           next-max (if done? 0.0 (max-q g next-phi n))
                           delta (+ (double reward) (* gamma next-max) (- qsa))
                           cut? (< qsa maxq)
                           decayed (cond
                                     cut? {}
                                     (== dec 1.0) old-tr
                                     :else
                                     (into {}
                                           (for [[k e] old-tr
                                                 :let [gap (- t (long (:step e 0)))
                                                       factor (if (zero? gap) 1.0
                                                                  (Math/pow dec (double gap)))
                                                       v (* factor (double (:v e 0.0)))]
                                                 :when (> (Math/abs v) prune)]
                                             [k {:step t :v v}])))
                           updated (reduce (fn [tr f]
                                             (let [k [a f]
                                                   v (+ 1.0 (double (or (:v (get tr k)) 0.0)))]
                                               (assoc tr k {:step t :v v})))
                                           decayed active)]
                       (when (not= delta 0.0)
                         (let [step (* eta delta)]
                           (doseq [[k e] (sort-by (fn [[k _]]
                                                    [(long (nth k 0))
                                                     (long (nth k 1))])
                                                  updated)]
                             (let [aa (long (nth k 0))
                                   ff (long (nth k 1))
                                   idx (+ (* aa n) ff)]
                               (aset w idx (+ (aget w idx)
                                              (* step (double (:v e)))))))))
                       (let [stored (cap-traces updated cap)]
                         (recur (next gs) (rest acts)
                                (conj out (assoc g :tr stored)))))
                     out))]
     (assoc q :step t :groups groups'))))

(defn clear-traces
  "Empty sparse eligibility traces at episode boundaries; weights/epsilon/
  update step unchanged."
  [q]
  (assoc q :groups (mapv #(assoc % :tr {}) (:groups q))))
