(ns holon.agent.q
  "Generic per-group linear Q(lambda) actor option for holon.agent:
  dense eligibility traces, full Q(lambda) update, epsilon-greedy argmax with
  decaying epsilon, tie lowest action index. Targets use the composed learning
  reward passed by the loop/credit layer (needs/event shaping/credit apply).
  Opt-in; no defaults changed when unused."
  (:refer-clojure :exclude [update])
  (:require [holon.rng :as rng]))

(set! *unchecked-math* true)

(def defaults
  {:eta 0.01 :lambda 0.8 :gamma 0.95 :epsilon 0.1
   :epsilon-min 0.02 :epsilon-decay 0.9995 :rng-seed 17})

(defn make-q-actor
  [groups n-inputs opts]
  (let [opts (merge defaults opts)
        n (long n-inputs)
        eps (double (:epsilon opts))
        eps-min (double (:epsilon-min opts))
        eps-dec (double (:epsilon-decay opts))
        lam (double (:lambda opts))
        gam (double (:gamma opts))
        eta (double (:eta opts))]
    (when-not (pos? n)
      (throw (ex-info "q-actor n-inputs must be positive" {:n-inputs n})))
    (when-not (and (>= eps 0.0) (<= eps 1.0)
                   (>= eps-min 0.0) (<= eps-min eps)
                   (pos? eps-dec) (<= eps-dec 1.0))
      (throw (ex-info "q-actor epsilon options out of range" {:options opts})))
    (when-not (and (>= lam 0.0) (<= lam 1.0) (>= gam 0.0) (<= gam 1.0)
                   (pos? eta))
      (throw (ex-info "q-actor lambda/gamma/eta out of range" {:options opts})))
    (let [gs (vec (map-indexed
                   (fn [i g]
                     (let [m (if (map? g) g {:actions g})
                           id (or (:id m) (keyword (str "group" (long i))))
                           na (long (:actions m))]
                       (when-not (pos? na)
                         (throw (ex-info "q-actor group needs positive :actions" {:group g})))
                       {:id id :actions na
                        :w (double-array (* na n))
                        :tr (double-array (* na n))}))
                   groups))]
      (when-not (= (count gs) (count (distinct (map :id gs))))
        (throw (ex-info "duplicate q-actor group ids" {:ids (mapv :id gs)})))
      {:n-inputs n :groups gs
       :rng (rng/make-rng (long (or (:rng-seed opts) 17)))
       :steps 0 :epsilon eps :epsilon-min eps-min :epsilon-decay eps-dec
       :eta eta :lambda lam :gamma gam :rng-seed (long (or (:rng-seed opts) 17))})))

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
                  best (loop [a 1 bi 0 bv (aget qs 0)]
                         (if (< a na)
                           (let [v (aget qs a)]
                             (recur (inc a) (if (> v bv) a bi) (if (> v bv) v bv)))
                           bi))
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
                 (let [qs (q-values g phi n)]
                   (loop [a 1 bi 0 bv (aget qs 0)]
                     (if (< a na)
                       (let [v (aget qs a)]
                         (recur (inc a) (if (> v bv) a bi) (if (> v bv) v bv)))
                       bi))))))
           (:groups q))]))

(defn update
  "Full Q(lambda) update: decay all traces by gamma*lambda, add current
  features on chosen action, then W += eta*delta*trace over all nonzero trace
  entries across all actions/features. Returns q'."
  [q ^longs phi action-indices reward next-phi done?]
  (let [gamma (double (:gamma q))
        lam (double (:lambda q))
        eta (double (:eta q))
        dec (* gamma lam)
        n (long (:n-inputs q))
        m (alength phi)]
    (doseq [[g a] (map vector (:groups q) action-indices)]
      (let [na (long (:actions g))
            ^doubles w (:w g)
            ^doubles tr (:tr g)
            next-max (if done? 0.0 (max-q g next-phi n))
            qsa (loop [i 0 s 0.0]
                  (if (< i m)
                    (recur (inc i) (+ s (aget w (+ (* (long a) n) (aget phi i)))))
                    s))
            delta (+ (double reward) (* gamma next-max) (- qsa))]
        (dotimes [x (alength tr)] (aset tr x (* dec (aget tr x))))
        (let [off (* (long a) n)]
          (dotimes [i m]
            (let [idx (+ off (aget phi i))]
              (aset tr idx (+ (aget tr idx) 1.0)))))
        (when (not= delta 0.0)
          (let [step (* eta delta)
                total (alength tr)]
            (dotimes [x total]
              (let [tv (aget tr x)]
                (when (not= tv 0.0)
                  (aset w x (+ (aget w x) (* step tv))))))))))
    q))

(defn clear-traces
  "Zero eligibility traces at episode boundaries; weights/epsilon unchanged."
  [q]
  (doseq [g (:groups q)]
    (java.util.Arrays/fill ^doubles (:tr g) 0.0))
  q)
