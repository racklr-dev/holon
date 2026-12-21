(ns holon.agent.goals
  "Homeostatic needs, drives, motives and goal preferences. A need is data:
  setpoint, healthy range, weight, exponent, floor, decay, gain and loss.
  Drives follow Keramati & Gutkin (2014): zero inside :range, weighted
  distance-to-range^exponent outside (continuous at the range boundaries),
  and aggregate drive is (sum_i drive_i)^(1/m). Goals are the same object as
  log-preferences C_i = -drive_i for preference scoring."
  (:require [holon.region.calibration :as calibration]))

(set! *unchecked-math* true)

(def ^:private region-calibration-key (keyword "region" "calibration"))

(defn calibration-shock?
  "True when a calibration map carries an active shock regime, alarm or
  CUSUM threshold crossing."
  [m]
  (and (map? m)
       (or (= :shock (:regime m))
           (some? (:last-alarm m))
           (and (number? (:cusum-pos m))
                (>= (double (:cusum-pos m)) (double calibration/cusum-h)))
           (and (number? (:cusum-neg m))
                (>= (double (:cusum-neg m)) (double calibration/cusum-h))))))

(defn- channel-calibrations [regs]
  (let [root (or (:regions regs) regs)]
    (mapcat (fn [r]
              (keep #(when (map? (:calibration %)) (:calibration %))
                    (vals (:channels r {}))))
            (vals (if (map? root) root {})))))

(defn region-shock?
  "True when region channel calibration state or ctx calibration maps carry
  an active shock signal."
  [ctx]
  (let [regs (:regions ctx)
        roots (remove nil? [regs (when (map? regs) (:regions regs))])
        top (mapcat (fn [r] (vals (or (:channel-calibration r) {})))
                    (filter map? roots))
        chans (mapcat #(channel-calibrations %) (filter map? roots))
        extra (vals (or (get ctx region-calibration-key) {}))
        extra2 (vals (or (:calibrations ctx) {}))]
    (boolean (some calibration-shock? (concat top chans extra extra2)))))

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

(defn need-range
  "Normalized [lo hi] healthy range bounds for a need, defaulting to its
  setpoint when :range is absent."
  [need]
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

(defn- drive-distance ^double [^double h ^double lo ^double hi]
  (cond (< h lo) (- lo h) (> h hi) (- h hi) :else 0.0))

(defn- drive-base ^double [need ^double h range]
  (let [lo (double (nth range 0))
        hi (double (nth range 1))
        {:keys [setpoint weight exponent satisfaction? satiation?]} need
        sp (double (or setpoint 0.0))
        w (double (or weight 1.0))
        n (double (or exponent 2.0))
        inside? (and (>= h lo) (<= h hi))
        satiated? (and (or satisfaction? satiation?) (>= h sp))]
    (if (or inside? satiated?)
      0.0
      (* w (Math/pow (drive-distance h lo hi) n)))))

(defn drive
  "Drive of need `need` at homeostatic value `h`: zero inside :range (and
  at/above setpoint for a satiating need), else weight * distance^exponent
  plus bounded smooth floor penalty near :floor."
  ^double [need ^double h]
  (let [range (need-range need)
        lo (double (nth range 0))
        hi (double (nth range 1))]
    (+ (drive-base need h range) (floor-penalty need h lo hi))))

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


(defn- signed-velocity [id h span prev-values]
  (if (and prev-values (contains? prev-values id))
    (max -1.0 (min 1.0 (/ (- (double h)
                              (double (get prev-values id h)))
                           (double span))))
    0.0))

(defn- recovery-velocity [need {:keys [d span prev-values velocity]}]
  (let [id (:id need)
        prev-h (when (and prev-values (contains? prev-values id))
                 (double (get prev-values id)))]
    (if prev-h
      (let [prev-d (double (drive need prev-h))
            mag (Math/abs (double velocity))]
        (cond (> prev-d d) mag
              (< prev-d d) (- mag)
              :else 0.0))
      0.0)))

(defn- floor-proximity [need h span lo]
  (if-let [f (:floor need)]
    (let [f (double f)
          cap (double (or (:floor-penalty need) floor-penalty-cap))
          margin (max 1e-12
                      (double (or (:floor-margin need)
                                  (max 1e-12 (min (max 1.0 (* 0.1 span))
                                                  (* 0.5 (max 0.0 (- lo f))))))))
          t (max 0.0 (min 1.0 (/ (- (+ f margin) h) margin)))
          s (* t t (- 3.0 (* 2.0 t)))]
      (* cap s))
    0.0))

(defn drive-features
  "Explicit normalized homeostatic drive feature readout per need: bounded
  value fraction in range, deficit distance, drive magnitude, urgency
  (unsigned rate-of-change magnitude from optional prev-values), raw signed
  span-normalized velocity (+ when the need value rises, - when it falls,
  clamped to [-1,1]), drive-oriented recovery-velocity (+ when drive falls,
  - when drive rises; correct even for needs where higher values are worse)
  and floor proximity (bounded smooth, zero inside the healthy range). Also
  returns total drive and log-preference map; one need/drive source of truth."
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
                           velocity (signed-velocity id h span prev-values)
                           rec-vel (recovery-velocity
                                    need {:d d :span span :prev-values prev-values
                                          :velocity velocity})
                           floor-p (floor-proximity need h span lo)]]
                 [id {:value h :normalized norm :deficit deficit :drive d
                      :urgency urgency :velocity velocity
                      :recovery-velocity rec-vel
                      :floor-proximity floor-p}]))]
     {:needs per-need
      :drives (into {} (for [[id v] per-need] [id (:drive v)]))
      :total-drive (total-drive (into {} (for [[id v] per-need] [id (:drive v)])))
      :log-preference (into {} (for [[id v] per-need] [id (- (double (:drive v)))]))})))

(def drive-block-width 4)

(defn drive-lane-bits
  "Graded threshold-bit code for a drive lane value in [0,1] with block
  `width` bits: bit j is active when value >= (j+1)/width. Distinct scalar
  magnitudes (e.g. small vs large normalized values) produce distinct SDRs."
  [v width]
  (let [v (max 0.0 (min 1.0 (double v)))
        w (max 1 (long width))]
    (vec (for [j (range w)
               :let [thr (/ (double (inc j)) (double w))]
               :when (>= v thr)]
           j))))

(defn drive-lane-value
  "Encode a drive feature lane scalar for threshold-bit encoding: signed
  velocity is centered from [-1,1] into [0,1]; other lanes pass through."
  [lane v]
  (if (= :signed-velocity (keyword (name lane)))
    (* 0.5 (+ 1.0 (max -1.0 (min 1.0 (double v)))))
    (double v)))

(defn drive-block-descriptors
  "Shared graded feature-block descriptors for encoded drive features
  (normalized value/deficit/drive/urgency/floor-proximity per need). Each
  lane is a threshold-bit block of width `:width` (default 4); encode lane
  values with `drive-lane-bits`. Opt-in :signed-velocity? true appends a
  centered signed-velocity lane per need without moving existing blocks."
  ([needs] (drive-block-descriptors needs {}))
  ([needs {:keys [width signed-velocity?] :or {width drive-block-width}}]
   (let [width (max 2 (long width))
         lanes (cond-> ["normalized" "deficit" "drive" "urgency"
                        "floor-proximity"]
                 signed-velocity? (conj "signed-velocity"))]
     (vec (for [need needs
                :let [id (:id need)
                      p (str "drive-" (name id))]
                lane lanes]
            {:id (keyword (str p "-" lane))
             :kind :bits :width width :modality :drive})))))


(defn top-down-number
  "Validate finite non-negative number `v` for `label`, returning double."
  [label v]
  (let [x (when (number? v) (double v))]
    (when-not (and x (== x x) (< (Math/abs x) Double/POSITIVE_INFINITY) (>= x 0.0))
      (throw (ex-info (str label " must be finite non-negative")
                      {:error :invalid-top-down :field label :value v})))
    x))

(defn- top-down-metric [opts df metric]
  (let [raw (cond
              (contains? opts metric) (get opts metric)
              (contains? df metric) (get df metric)
              :else nil)]
    (cond
      (number? raw) raw
      (map? raw) (reduce max 0.0 (map double (vals raw)))
      (and (nil? raw) df) (reduce max 0.0
                                 (map #(double (get % metric 0.0))
                                      (vals (get df :needs {}))))
      :else raw)))

(defn- smoothstep01 [x]
  (let [t (max 0.0 (min 1.0 (double x)))]
    (* t t (- 3.0 (* 2.0 t)))))

(defn- inverse-smooth-gate [x]
  (- 1.0 (smoothstep01 x)))

(defn- velocity-entry [need]
  (when (map? need)
    (if (contains? need :recovery-velocity)
      (:recovery-velocity need)
      (:velocity need))))

(defn- top-down-velocity [opts df]
  (let [vs (keep velocity-entry (vals (get df :needs {})))
        raw (if (contains? opts :velocity)
              (:velocity opts)
              (if (seq vs)
                (/ (reduce + 0.0 (map double vs)) (double (count vs)))
                0.0))
        x (when (number? raw) (double raw))]
    (when-not (and x (== x x) (< (Math/abs x) Double/POSITIVE_INFINITY))
      (throw (ex-info "top-down velocity must be finite"
                      {:error :invalid-top-down :field :velocity :value raw})))
    x))

(defn- top-down-scales [opts]
  (let [escape (top-down-number :escape-drive-floor
                                (get opts :escape-drive-floor 0.0))]
    (when (> escape 1.0)
      (throw (ex-info "escape-drive-floor must be in [0,1]"
                      {:error :invalid-top-down
                       :field :escape-drive-floor :value escape})))
    {:critical (top-down-number :critical-drive (get opts :critical-drive 0.75))
     :floor-cap (top-down-number :floor-cap (get opts :floor-cap 1.0))
     :urgency-scale (top-down-number :urgency-scale (get opts :urgency-scale 1.0))
     :surprise-scale (top-down-number :surprise-scale (get opts :surprise-scale 1.0))
     :escape-floor escape}))

(defn- top-down-inputs [opts df]
  {:raw (top-down-number :precision-raw (get opts :precision-raw 0.0))
   :total (top-down-number :total-drive
                           (or (:total-drive opts)
                               (when df (:total-drive df)) 0.0))
   :floor (top-down-number :floor-proximity
                           (top-down-metric opts df :floor-proximity))
   :urgency (top-down-number :urgency (top-down-metric opts df :urgency))
   :velocity (top-down-velocity opts df)
   :surprise (top-down-number :surprise (get opts :surprise 0.0))})

(defn- top-down-gates [inputs scales]
  (let [{:keys [total floor urgency surprise]} inputs
        {:keys [critical floor-cap urgency-scale surprise-scale]} scales
        _ (when-not (and (pos? critical) (pos? floor-cap)
                         (pos? urgency-scale) (pos? surprise-scale))
            (throw (ex-info "top-down scales must be positive"
                            {:error :invalid-top-down})))
        drive-gate (inverse-smooth-gate (/ total critical))
        floor-gate (inverse-smooth-gate (/ floor floor-cap))
        urgency-gate (inverse-smooth-gate (/ urgency urgency-scale))
        surprise-gate (Math/exp (- (/ surprise surprise-scale)))]
    {:components {:total-drive total :floor-proximity floor
                  :urgency urgency :surprise surprise
                  :drive-gate drive-gate :floor-gate floor-gate
                  :urgency-gate urgency-gate :surprise-gate surprise-gate}
     :gate (* drive-gate floor-gate urgency-gate surprise-gate)}))

(defn- escape-gate [opts {:keys [inputs gate components scales]}]
  (let [e (double (:escape-floor scales 0.0))
        active? (and (= :reach (:option-kind opts)) (pos? e))]
    (if active?
      (let [recovery (smoothstep01 (max 0.0 (min 1.0
                                           (double (:velocity inputs 0.0)))))
            floor (* e (- 1.0 recovery))
            dg (max (double (:drive-gate components 0.0)) floor)
            gate' (* dg
                     (double (:floor-gate components 1.0))
                     (double (:urgency-gate components 1.0))
                     (double (:surprise-gate components 1.0)))]
        {:gate gate' :floor floor :drive-gate dg
         :velocity (:velocity inputs)})
      {:gate gate})))

(defn attenuate-top-down-precision
  "Smoothly attenuate raw top-down state-prior precision by local drive,
  floor-proximity, urgency and surprise: returns {:precision :gate :raw
  :components}. Components are in [0,1] with 1 = fully trusted and 0 =
  threat/surprise veto; explicit inputs override drive-features values.
  Opt-in :option-kind :reach with :escape-drive-floor e in [0,1] relaxes
  only the drive-gate to max(drive-gate, e*(1-recovery)) under unresolved
  high drive; floor, urgency and surprise vetoes stay hard. Recovery uses
  positive oriented velocity (drive falling; see drive-features
  :recovery-velocity, falling back to explicit/raw :velocity)."
  [opts]
  (let [opts (or opts {})
        scales (top-down-scales opts)
        inputs (top-down-inputs opts (:drive-features opts))
        {:keys [components gate]} (top-down-gates inputs scales)
        esc (escape-gate opts {:inputs inputs :gate gate
                                :components components :scales scales})
        gate' (double (:gate esc))
        components' (cond-> components
                      (contains? esc :floor)
                      (assoc :escape-floor (double (:floor esc))
                             :drive-gate (double (:drive-gate esc))
                             :velocity (double (:velocity esc))))]
    {:raw (:raw inputs) :gate gate'
     :precision (* (double (:raw inputs)) gate')
     :components components'}))
