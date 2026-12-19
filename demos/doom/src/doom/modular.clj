(ns doom.modular
  "Doom effectiveness v5 adapter-side modular helpers: per-module linear
  Q(lambda) heads on the linear-Q feature vector, own reward channels
  (:env, scenario needs, :explore novelty), shared epsilon schedule/RNG,
  psi context features for holon.agent.arbiter, and episode trace/seen
  resets. Adapter/demo only; engine defaults untouched."
  (:require [doom.actions :as actions]
            [doom.agent :as agent]
            [doom.baselines :as baselines]
            [holon.agent.arbiter :as arb]
            [holon.agent.goals :as goals]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def arbiter-feature-width 40)
(def explore-reward-scale 0.2)
(def shared-rng-seed 17)
(def arbiter-seed-offset 1000)
(def arbiter-opts
  {:feature-width arbiter-feature-width
   :prior-var 0.01
   :sigma2 0.02
   :forget 0.999
   :tau 1.0})

(defn module-ids
  "Frozen module order: :env, needs in scenario file order, optional :explore
  last."
  [scenario include-explore?]
  (vec (concat [:env]
               (map :id (:needs scenario))
               (when include-explore? [:explore]))))

(defn make-learner
  "Create a modular Q learner. opts: :arbiter? bool (default false),
  :explore-mode :thompson or :greedy (default :thompson), :seed (default 1;
  arbiter seed = seed+1000). Q params come from scenario :baseline merged
  over frozen defaults."
  ([scenario modules] (make-learner scenario modules {}))
  ([scenario modules {:keys [arbiter? explore-mode seed]
                      :or {arbiter? false explore-mode :thompson seed 1}}]
   (let [q-opts (merge {:eta 0.01 :lambda 0.8 :gamma 0.95
                        :epsilon 0.1 :epsilon-min 0.02
                        :epsilon-decay 0.9995}
                       (:baseline scenario))
         groups (actions/make-groups (:action-groups scenario))
         space (agent/make-space)
         width (:n space)
         modules (vec modules)
         arbiter
         (when arbiter?
           (let [a (arb/make-arbiter
                    (assoc arbiter-opts
                           :explore (or explore-mode :thompson)
                           :seed (+ (long seed) arbiter-seed-offset)))]
             (reduce arb/add-candidate a modules)))]
     {:scenario scenario
      :space space
      :width width
      :feature-width width
      :n-inputs width
      :groups groups
      :q-opts q-opts
      :module-ids modules
      :modules (into {}
                     (for [mid modules]
                       [mid {:id mid
                             :lq (baselines/make-linear-q
                                  groups space width q-opts)}]))
      :exploration {:rng (rng/make-rng shared-rng-seed)
                    :steps 0
                    :epsilon (double (:epsilon q-opts))
                    :epsilon-min (double (:epsilon-min q-opts))
                    :epsilon-decay (double (:epsilon-decay q-opts))}
      :seen #{}
      :arbiter arbiter})))

(defn module-lq [learner id]
  (or (get-in learner [:modules id :lq])
      (throw (ex-info "unknown module id" {:id id :modules (:module-ids learner)}))))

(defn reset-seen [obs]
  (set (keys (:items obs {}))))

(defn psi
  "Adversarial-free 40-bit binary psi context vector from current observation.
  Returns sorted distinct indices in [0,40)."
  [obs]
  (let [sc (:scalars obs {})
        health (double (:health sc 100.0))
        ammo (double (:ammo-frac sc 1.0))
        threat (double (:threat sc 0.0))
        prox (double (:enemy-prox sc 0.0))
        aim (double (:aim-error sc 0.0))
        items (:items obs {})
        has-cat? (fn [cat]
                   (boolean (some #(= cat (:category %)) (vals items))))
        phase (:phase obs)
        events (:events obs #{})
        f1 (< health 30.0)
        f2 (< health 70.0)
        f3 (< ammo 0.2)
        f4 (< ammo 0.5)
        f5 (> threat 0.0)
        f6 (>= prox 0.5)
        f7 (> aim 0.12)
        f8 (has-cat? :health)
        f9 (has-cat? :ammo)
        f10 (has-cat? :enemy)
        f11 (= phase :combat)
        f12 (= phase :explore)
        f13 (= phase :retreat)
        f14 (contains? events :damage-taken)
        f15 (contains? events :health-pickup)
        f16 (contains? events :ammo-pickup)
        f17 (contains? events :shot)
        f18 (contains? events :enemy-sighted)
        f19 (contains? events :enemy-lost)
        f20 (contains? events :hit)
        f21 (contains? events :kill)
        f22 (contains? events :death)
        f23 (>= health 90.0)
        f24 (>= ammo 0.8)
        flags [true f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12 f13 f14 f15 f16
               f17 f18 f19 f20 f21 f22 f23 f24
               (and f1 f8) (and f2 f8) (and f2 f5) (and f1 f5)
               (and f5 f3) (and f5 f7) (and f6 f5) (and f6 f7)
               (and f14 f2) (and f12 f2) (and f3 f9) (and f10 f7)
               (and f17 f5) (and f2 f3) (and f23 f5)]]
    (vec (keep-indexed (fn [i b] (when b i)) flags))))

(defn module-rewards
  "Compute own reward channels for active modules and updated explore seen
  set. obs/obs2 are current/post-step observations before episode reset;
  res is the env step result (:reward is the learning env reward)."
  [scenario modules obs obs2 res seen]
  (let [need-by-id (into {} (map (fn [n] [(:id n) n]) (:needs scenario)))
        env-r (double (:reward res 0.0))
        seen (or seen #{})
        items2 (set (keys (:items obs2 {})))
        new-count (count (remove seen items2))
        explore? (some #{:explore} modules)
        seen' (if explore? (into seen items2) seen)
        rewards
        (into {}
              (for [mid modules]
                [mid
                 (cond
                   (= mid :env) env-r
                   (= mid :explore)
                   (* (double explore-reward-scale) (double new-count))
                   :else
                   (let [need (get need-by-id mid)
                         v1 (double (get-in obs [:need-values mid] 0.0))
                         v2 (double (get-in obs2 [:need-values mid] 0.0))]
                     (when-not need
                       (throw (ex-info "unknown need module" {:id mid})))
                     (- (goals/drive need v1)
                        (goals/drive need v2))))]))]
    [rewards seen']))

(defn- q-values-for-group ^doubles [g ^longs phi n]
  (let [na (long (:actions g))
        ^doubles w (:w g)
        out (double-array na)]
    (dotimes [a na]
      (let [off (* a n)]
        (aset out a
              (loop [i 0 s 0.0]
                (if (< i (alength phi))
                  (recur (inc i) (+ s (aget w (+ off (aget phi i)))))
                  s)))))
    out))

(defn- argmax-doubles ^long [^doubles vals]
  (let [na (alength vals)]
    (loop [a 1 bi 0 bv (aget vals 0)]
      (if (< a na)
        (let [v (aget vals a)]
          (recur (inc a) (if (> v bv) a bi) (if (> v bv) v bv)))
        bi))))

(defn- greedy-module-actions [learner mid ^longs phi]
  (let [n (long (:width learner))
        groups (:groups (module-lq learner mid))]
    (mapv (fn [g] (argmax-doubles (q-values-for-group g phi n))) groups)))

(defn- greedy-sum-actions [learner ^longs phi]
  (let [n (long (:width learner))
        modules (:module-ids learner)
        groups (:groups learner)]
    (mapv (fn [gi]
            (let [na (long (:actions (nth groups gi)))
                  sums (double-array na)]
              (dotimes [a na]
                (aset sums a
                      (reduce + 0.0
                              (for [mid modules
                                    :let [g (nth (:groups (module-lq learner mid)) gi)
                                          ^doubles w (:w g)]
                                    :let [off (* (long a) n)]]
                                (loop [i 0 s 0.0]
                                  (if (< i (alength phi))
                                    (recur (inc i)
                                           (+ s (aget w (+ off (aget phi i)))))
                                    s))))))
              (argmax-doubles sums)))
          (range (count groups)))))

(defn prepare-step
  "Compute features, arbiter/selected proposal, shared epsilon selection, and
  advance shared exploration schedule/RNG. Returns [learner' info] with
  :phi :psi :chosen-module :arbiter-info :proposal-actions :actions
  :random-flags :epsilon (pre-update). No env interaction."
  [learner obs]
  (let [space (:space learner)
        phi (agent/feature-vector space obs)
        psi-vec (psi obs)
        modules (:module-ids learner)
        [learner1 chosen arb-info]
        (if-let [a (:arbiter learner)]
          (let [features (into {} (for [mid modules] [mid psi-vec]))
                [a' info] (arb/select a features)]
            [(assoc learner :arbiter a') (:chosen info) info])
          [learner nil nil])
        proposal (if chosen
                   (greedy-module-actions learner1 chosen phi)
                   (greedy-sum-actions learner1 phi))
        exp (:exploration learner1)
        eps (double (:epsilon exp))
        r (:rng exp)
        groups (:groups learner1)
        decisions
        (mapv (fn [gi g]
                (let [na (long (:actions g))
                      u (double (rng/next-double! r))]
                  (if (< u eps)
                    [(long (rng/next-int! r na)) true]
                    [(long (nth proposal gi)) false])))
              (range) groups)
        actions (mapv first decisions)
        flags (mapv second decisions)
        exp' (assoc exp
                    :steps (inc (long (:steps exp)))
                    :epsilon (max (double (:epsilon-min exp))
                                  (* eps (double (:epsilon-decay exp)))))]
    [(assoc learner1 :exploration exp')
     {:phi phi
      :psi psi-vec
      :chosen-module chosen
      :arbiter-info arb-info
      :proposal-actions (vec proposal)
      :actions actions
      :random-flags flags
      :epsilon eps}]))

(defn finish-step
  "Compute reward channels for all active modules, update all module Q heads
  on the executed action vector, update explore seen set, and observe the
  arbiter-chosen candidate with psi and y=env learning reward."
  [learner obs obs2 res actions info]
  (let [scenario (:scenario learner)
        modules (:module-ids learner)
        [rewards seen'] (module-rewards scenario modules obs obs2 res (:seen learner))
        done? (boolean (:done? res))
        next-phi (if done?
                   (long-array 0)
                   (agent/feature-vector (:space learner) obs2))
        phi ^longs (:phi info)
        modules'
        (into {}
              (for [mid modules]
                [mid {:id mid
                      :lq (baselines/linear-q-update
                           (module-lq learner mid) phi actions
                           (double (get rewards mid 0.0))
                           next-phi done?)}]))
        learner1 (assoc learner :seen seen' :modules modules')]
    (if-let [a (:arbiter learner1)]
      (if-let [chosen (:chosen-module info)]
        (assoc learner1 :arbiter
               (arb/observe a chosen (:psi info)
                            (double (get rewards :env 0.0))))
        learner1)
      learner1)))

(defn reset-episode
  "Clear all module eligibility traces and reset explore seen set to the
  reset observation's item ids. Weights, exploration epsilon/steps, and
  arbiter state persist."
  [learner obs]
  (let [modules'
        (into {}
              (for [mid (:module-ids learner)
                    :let [lq (baselines/linear-q-reset-traces!
                              (module-lq learner mid))]]
                [mid {:id mid :lq lq}]))]
    (assoc learner :modules modules' :seen (reset-seen obs))))
