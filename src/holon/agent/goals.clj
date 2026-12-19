(ns holon.agent.goals
  "Homeostatic needs, drives, motives and goal preferences. A need is data:
  setpoint, healthy range, weight, exponent, floor, decay, gain and loss.
  Drives follow Keramati & Gutkin (2014): zero inside :range, weighted
  distance-to-range^exponent outside (continuous at the range boundaries),
  and aggregate drive is (sum_i drive_i)^(1/m). Goals are the same object as
  log-preferences C_i = -drive_i for preference scoring."
)

(set! *unchecked-math* true)

(def default-total-exponent
  "Default m in D(H) = (sum_i drive_i)^(1/m)."
  2.0)

(def lethal-floor-penalty
  "Additive drive term for a value at or below a need's :floor, so lethal
  states dominate ordinary deviations."
  1.0e6)

(defn- need-range [need]
  (let [sp (double (:setpoint need 0.0))]
    (let [[lo hi] (or (:range need) [sp sp])]
      [(min (double lo) (double hi)) (max (double lo) (double hi))])))

(defn drive
  "Drive of need `need` at homeostatic value `h`. Zero inside :range (and
  at/above setpoint for a satiating supply need); otherwise
  weight * dist(h, :range)^exponent, where dist is 0 inside [lo hi],
  lo - h below the range, and h - hi above it, with a dominating floor
  penalty when h <= :floor."
  ^double [need ^double h]
  (let [{:keys [setpoint weight exponent floor satisfaction? satiation?]} need
        sp (double (or setpoint 0.0))
        w (double (or weight 1.0))
        n (double (or exponent 2.0))
        [lo hi] (need-range need)
        inside? (and (>= h lo) (<= h hi))
        satiated? (and (or satisfaction? satiation?)
                       (>= h sp))
        dev (cond
              (< h lo) (- lo h)
              (> h hi) (- h hi)
              :else 0.0)
        base (if (or inside? satiated?)
               0.0
               (* w (Math/pow dev n)))
        penalty (if (and (some? floor) (<= h (double floor)))
                  (* w lethal-floor-penalty)
                  0.0)]
    (+ base penalty)))

(defn drives
  "Map need id -> drive at variable values map `values`."
  [needs values]
  (into {} (for [need needs]
             [(:id need) (drive need (double (get values (:id need) 0.0)))])))

(defn total-drive
  "Aggregate drive D(H) = (sum_i drive_i)^(1/m); `m` defaults to 2."
  ([drives] (total-drive drives default-total-exponent))
  ([drives ^double m]
   (let [s (reduce + 0.0 (map double (vals drives)))]
     (if (pos? s)
       (Math/pow s (/ 1.0 m))
       0.0))))

(defn total-drive-at
  "Aggregate drive from need specs and a variable values map."
  ([needs values] (total-drive-at needs values default-total-exponent))
  ([needs values ^double m] (total-drive (drives needs values) m)))

(defn goal-reward
  "Drive reduction D(before) - D(after); positive when drives fall."
  ([needs before after] (goal-reward needs before after default-total-exponent))
  ([needs before after ^double m]
   (- (total-drive-at needs before m) (total-drive-at needs after m))))

(defn log-preference
  "Preference view of the current needs: C_i = -drive_i keyed by need id."
  [needs values]
  (into {} (for [[id d] (drives needs values)] [id (- (double d))])))

(defn urge
  "Urge of a need: its drive (weighted deviation), used in motive selection."
  ^double [need ^double h]
  (drive need h))

(defn motive
  "Motive = urge x expected satisfaction for one need."
  [need ^double h ^double expected-satisfaction]
  {:id (:id need)
   :urge (urge need h)
   :expected-satisfaction expected-satisfaction
   :motive (* (urge need h) expected-satisfaction)})

(defn motives
  "All motives, keyed by need id."
  [needs values expected-satisfaction]
  (into {}
        (for [need needs]
          (let [es (double (get expected-satisfaction (:id need) 1.0))]
            [(:id need) (motive need (double (get values (:id need) 0.0)) es)]))))

(defn motive-order
  "Motives sorted strongest first (ties by :id for determinism)."
  [needs values expected-satisfaction]
  (->> (vals (motives needs values expected-satisfaction))
       (sort-by (fn [m] [(- (double (:motive m))) (str (:id m))]))
       vec))

(defn select-motive
  "Winning motive (intention) or nil when there are no needs."
  [needs values expected-satisfaction]
  (first (motive-order needs values expected-satisfaction)))

(defn tick
  "Apply one step of a need's self-depletion (:decay) to value `h`,
  clamped at 0."
  ^double [need ^double h]
  (max 0.0 (- h (double (:decay need 0.0)))))

(defn apply-change
  "Apply a gain/loss event to a need's variable: positive deltas use :gain,
  negative deltas use :loss; clamps at 0."
  ^double [need ^double h ^double delta]
  (let [k (if (>= delta 0.0)
            (double (:gain need 1.0))
            (double (:loss need 1.0)))]
    (max 0.0 (+ h (* k delta)))))
