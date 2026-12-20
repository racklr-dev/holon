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

(def floor-penalty-cap
  "Maximum weighted additive drive penalty below a need's :floor (default
  1.0 per unit weight). Replaces the old 1e6 cliff: the penalty ramps
  smoothly over a margin above :floor and saturates at weight * cap so credit
  abs-EMA scale, modulators and attention budget stay well-behaved. A need
  may override with :floor-penalty (weighted cap) and :floor-margin (ramp
  width above :floor, default min(max(1, 0.1*range-span), 0.5*(lo-floor)),
  so the default floor ramp ends below the healthy lower bound and adds zero
  drive inside the healthy range for normalized needs)."
  1.0)

(defn- need-range [need]
  (let [sp (double (:setpoint need 0.0))
        [lo hi] (or (:range need) [sp sp])]
    [(min (double lo) (double hi)) (max (double lo) (double hi))]))

(defn- floor-penalty ^double [need ^double h ^double lo ^double hi]
  (if-let [floor (:floor need)]
    (let [f (double floor)
          w (double (or (:weight need) 1.0))
          cap (double (or (:floor-penalty need) floor-penalty-cap))
          default-margin (let [gap (max 0.0 (- lo f))
                               ideal (max 1.0 (* 0.1 (max 0.0 (- hi lo))))]
                           (max 1e-12 (min ideal (* 0.5 gap))))
          margin (max 1e-12
                      (double (or (:floor-margin need) default-margin)))
          ;; t=1 at/below floor, t=0 at floor+margin; smoothstep has zero
          ;; slope at both ends (continuous, bounded, monotone).
          t (max 0.0 (min 1.0 (/ (- (+ f margin) h) margin)))
          s (* t t (- 3.0 (* 2.0 t)))]
      (* w (max 0.0 cap) s))
    0.0))

(defn drive
  "Drive of need `need` at homeostatic value `h`. Zero inside :range (and
  at/above setpoint for a satiating supply need); otherwise
  weight * dist(h, :range)^exponent, where dist is 0 inside [lo hi],
  lo - h below the range, and h - hi above it, plus a bounded smooth floor
  penalty of at most weight * :floor-penalty (default floor-penalty-cap)
  when h approaches :floor from above and saturates at/below it."
  ^double [need ^double h]
  (let [{:keys [setpoint weight exponent satisfaction? satiation?]} need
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
               (* w (Math/pow dev n)))]
    (+ base (floor-penalty need h lo hi))))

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


(defn drive-features
  "Explicit normalized homeostatic drive feature readout per need: bounded
  value fraction in range, deficit distance, drive magnitude, urgency
  (rate-of-change magnitude from optional prev-values), and floor proximity
  (bounded smooth, zero inside the healthy range). Also returns total drive
  and log-preference map; one need/drive source of truth."
  ([needs values] (drive-features needs values nil))
  ([needs values prev-values]
   (let [per-need
         (into {}
               (for [need needs
                     :let [id (:id need)
                           h (double (get values id 0.0))
                           [lo hi] (need-range need)
                           d (drive need h)
                           span (max 1e-12 (- hi lo))
                           norm (max 0.0 (min 1.0 (/ (- h lo) span)))
                           deficit (cond (< h lo) (/ (- lo h) span)
                                         (> h hi) (/ (- h hi) span)
                                         :else 0.0)
                           urgency (if (and prev-values (contains? prev-values id))
                                     (Math/abs (- h (double (get prev-values id h))))
                                     0.0)
                           floor-p (if-let [f (:floor need)]
                                     (let [f (double f)
                                           cap (double (or (:floor-penalty need) floor-penalty-cap))
                                           margin (max 1e-12
                                                       (double (or (:floor-margin need)
                                                                   (max 1e-12 (min (max 1.0 (* 0.1 span))
                                                                                   (* 0.5 (max 0.0 (- lo f))))))))
                                           t (max 0.0 (min 1.0 (/ (- (+ f margin) h) margin)))
                                           s (* t t (- 3.0 (* 2.0 t)))]
                                       (* cap s))
                                     0.0)]]
                 [id {:value h :normalized norm :deficit deficit :drive d
                      :urgency urgency :floor-proximity floor-p}]))]
     {:needs per-need
      :drives (into {} (for [[id v] per-need] [id (:drive v)]))
      :total-drive (total-drive (into {} (for [[id v] per-need] [id (:drive v)])))
      :log-preference (into {} (for [[id v] per-need] [id (- (double (:drive v)))]))})))

(def drive-block-width 4)

(defn drive-lane-bits
  "Graded threshold-bit code for a drive lane value in [0,1] with block
  `width` bits: bit j is active when value >= (j+1)/width. Distinct magnitudes
  (e.g. 1% vs 99% health) produce distinct SDRs."
  [v width]
  (let [v (max 0.0 (min 1.0 (double v)))
        w (max 1 (long width))]
    (vec (for [j (range w)
               :let [thr (/ (double (inc j)) (double w))]
               :when (>= v thr)]
           j))))

(defn drive-block-descriptors
  "Shared graded feature-block descriptors for encoded drive features
  (normalized value/deficit/drive/urgency/floor-proximity per need). Each
  lane is a threshold-bit block of width `:width` (default 4); encode lane
  values with `drive-lane-bits`."
  ([needs] (drive-block-descriptors needs {}))
  ([needs {:keys [width] :or {width drive-block-width}}]
   (let [width (max 2 (long width))]
     (vec (for [need needs
                :let [id (:id need)
                      p (str "drive-" (name id))]
                lane ["normalized" "deficit" "drive" "urgency" "floor-proximity"]]
            {:id (keyword (str p "-" lane))
             :kind :bits :width width :modality :drive})))))
