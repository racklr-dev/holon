(ns doom.baselines
  "Baselines sharing the Doom adapter observations/actions: random policy,
  a hand-weighted scripted utility bot using the same goals and attention
  code, and a linear Q(lambda) learner on the same encoded features."
  (:require [doom.actions :as actions]
            [doom.agent :as agent]
            [doom.classify :as classify]
            [holon.agent.attention :as attention]
            [holon.agent.goals :as goals]
            [holon.rng :as rng]))

(defn random-policy
  "Returns a fn [obs] -> action index vector, sampling uniformly per group."
  [groups seed]
  (let [r (rng/make-rng seed)]
    (fn [_obs]
      (mapv (fn [g] (rng/next-int! r (long (:actions g)))) groups))))

(defn- set-action-index [groups group-id value]
  (or (actions/action-index groups group-id value) 1))

(defn- focus-target [obs drives]
  (let [items (:items obs {})
        ids (vec (keys items))]
    (if (seq ids)
      (let [attn (assoc (attention/make-attention ids {:budget 4 :fund 0.0 :sti 0.0})
                        :items
                        (into {}
                              (for [id ids
                                    :let [it (get items id)]]
                                [id {:sti (double (:salience it 0.0))
                                     :lti 0.0
                                     :salience (double (:salience it 0.0))
                                     :novelty 1.0}])))
            focused (attention/focus attn drives)]
        (some (fn [id]
                (let [s (name id)
                      idx (clojure.string/index-of s "-")]
                  (when idx
                    {:category (keyword (subs s 0 idx))
                     :rest (subs s (inc idx))})))
              focused))
      nil)))

(defn scripted-policy
  "Hand-weighted utility policy using needs->drives and ECAN focus. It turns
  toward the highest-priority need item (health/ammo when drives are high,
  else the nearest enemy), moves forward toward pickups, and fires when an
  enemy is visible."
  [scenario groups]
  (let [needs (vec (:needs scenario))]
    (fn [obs]
      (let [vals (:need-values obs {})
            drives (if (seq needs) (goals/drives needs vals) {})
            health-drive (double (get drives :health 0.0))
            ammo-drive (double (get drives :ammo 0.0))
            target (focus-target obs drives)
            cat (:category target)
            rest (:rest target)
            [sector _dist] (clojure.string/split (or rest "center-far") #"-")
            sector (keyword (or sector "center"))
            t (:targets obs {})
            enemy-visible? (pos? (long (:enemy-count t 0)))
            want-health? (and (pos? health-drive) (= cat :health))
            want-ammo? (and (pos? ammo-drive) (= cat :ammo))
            chosen-cat (cond want-health? :health
                             want-ammo? :ammo
                             enemy-visible? :enemy
                             (= cat :health) :health
                             (= cat :ammo) :ammo
                             :else nil)
            sector (if (= chosen-cat :enemy)
                     (or (:enemy-sector t) sector)
                     (if (and (nil? cat) enemy-visible?) (or (:enemy-sector t) sector)
                         sector))
            turn (case sector
                   :left :left
                   :right :right
                   :behind :right
                   :center :still
                   :still :still)
            move (if (contains? (set (map :id groups)) :move)
                   (if (and (or (= chosen-cat :health) (= chosen-cat :ammo))
                            (not= sector :behind))
                     :forward
                     (if (or enemy-visible? (nil? chosen-cat)) :still :forward))
                   nil)
            fire (if (contains? (set (map :id groups)) :fire)
                   (if enemy-visible? :on :off)
                   nil)
            turn-group (if (contains? (set (map :id groups)) :turn) :turn :turn)]
        (mapv (fn [{:keys [id values]}]
                (let [v (case id
                          :turn turn
                          :move move
                          :fire fire
                          :strafe (case sector :left :left :right :right :still)
                          :use :off
                          (first values))
                      i (.indexOf ^java.util.List (vec values) v)]
                  (if (neg? i) 1 i)))
              groups)))))

;; --- linear Q(lambda) ---------------------------------------------------------------------

(defn make-linear-q
  "Linear Q(lambda) with per-group independent action weights, dense
  eligibility traces and epsilon-greedy exploration over the same encoded
  observation features as the Holon policy."
  [groups space n-inputs opts]
  (let [opts (merge {:eta 0.05 :lambda 0.8 :gamma 0.95 :epsilon 0.1
                     :epsilon-min 0.02 :epsilon-decay 0.9995} opts)
        n (long n-inputs)
        gs (vec (map (fn [g]
                       (let [na (long (or (:actions g) (count (:values g))))]
                         {:id (:id g) :actions na
                          :w (double-array (* na n))
                          :tr (double-array (* na n))}))
                     groups))]
    (assoc opts
           :groups gs :space space :n-inputs n :rng (rng/make-rng 17)
           :steps 0 :epsilon (double (:epsilon opts))
           :name :linear-q)))

(defn- q-values ^doubles [g ^longs phi n]
  (let [na (long (:actions g))
        ^doubles w (:w g)
        out (double-array na)]
    (dotimes [a na]
      (let [off (* a n)]
        (aset out a (loop [i 0 s 0.0]
                      (if (< i (alength phi))
                        (recur (inc i) (+ s (aget w (+ off (aget phi i)))))
                        s)))))
    out))

(defn linear-q-act
  "Returns [lq' action-indices]."
  [lq ^longs phi]
  (let [eps (double (:epsilon lq))
        r (:rng lq)
        gs (:groups lq)
        n (long (:n-inputs lq))
        lq' (-> lq
                (update :steps inc)
                (assoc :epsilon (max (double (:epsilon-min lq))
                                     (* eps (double (:epsilon-decay lq))))))]
    [lq'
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
           gs)]))

(defn- max-q ^double [g ^longs phi n]
  (let [qs (q-values g phi n)]
    (loop [a 1 m (aget qs 0)]
      (if (< a (alength qs))
        (recur (inc a) (Math/max m (aget qs a)))
        m))))

(defn linear-q-update [lq ^longs phi action-indices reward next-phi done?]
  (let [gamma (double (:gamma lq))
        lam (double (:lambda lq))
        eta (double (:eta lq))
        dec (* gamma lam)
        n (long (:n-inputs lq))
        m (alength phi)]
    (doseq [[g a] (map vector (:groups lq) action-indices)]
      (let [na (long (:actions g))
            ^doubles w (:w g)
            ^doubles tr (:tr g)
            next-max (if done? 0.0 (max-q g next-phi n))
            qsa (loop [i 0 s 0.0]
                  (if (< i m)
                    (recur (inc i) (+ s (aget w (+ (* (long a) n) (aget phi i)))))
                    s))
            delta (+ (double reward) (* gamma next-max) (- qsa))]
        ;; decay traces then add current active feature on chosen action
        (dotimes [x (alength tr)] (aset tr x (* dec (aget tr x))))
        (let [off (* (long a) n)]
          (dotimes [i m] (aset tr (+ off (aget phi i)) (+ (aget tr (+ off (aget phi i))) 1.0))))
        (when (not= delta 0.0)
          (let [step (* eta delta)
                total (alength tr)]
            ;; full Q(lambda): every nonzero trace entry, across all actions
            ;; and features, contributes to the weight update.
            (dotimes [x total]
              (let [tv (aget tr x)]
                (when (not= tv 0.0)
                  (aset w x (+ (aget w x) (* step tv)))))))))))
  lq)

(defn linear-q-reset-traces! [lq]
  (doseq [g (:groups lq)]
    (java.util.Arrays/fill ^doubles (:tr g) 0.0))
  lq)

(defn feature-vector-for [lq obs]
  (agent/feature-vector (:space lq) obs))
