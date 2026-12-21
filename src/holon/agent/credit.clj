(ns holon.agent.credit
  "Reward composition and adaptive scaling. Drive reduction, environment
  reward and teacher feedback are combined with weights, then scaled by a
  running EMA of the magnitude so the scalar sent to the learner stays
  bounded even when one source is large or intermittent."
)

(set! *unchecked-math* true)

(defn make-credit
  "Create credit state. Optional :reward-centering {:clip 3.0} enables R2
  clipped warm-start EMA reward centering (default off). Optional
  :channel-normalize true enables A5 independent per-channel abs-EMA
  normalization before weighting (default off, bit-identical, no channel
  state added).

  R2 caveat: centering drives a constant task reward to zero after warm start
  (e.g. a constant per-step reward offset such as a fixed survival bonus or
  a fixed negative per-step cost). Because subtracting a constant c shifts the objective to
  G' = G + c * sum_t gamma^t, R2 changes the task whenever actions affect
  episode length. It is diagnostic-only and not a general fix."
  ([] (make-credit {}))
  ([{:keys [w-drive w-env w-feedback w-curiosity scale-rate scale-floor reward-centering
            channel-normalize]
     :or {w-drive 1.0 w-env 1.0 w-feedback 1.0
          scale-rate 0.05 scale-floor 1.0}
     :as opts}]
   (when (and reward-centering (not (map? reward-centering)))
     (throw (ex-info "reward-centering must be a map or nil/false"
                     {:reward-centering reward-centering})))
   (when (and channel-normalize reward-centering)
     (throw (ex-info "channel-normalize and reward-centering are mutually exclusive"
                     {:channel-normalize channel-normalize})))
   (let [rc (when reward-centering
              (let [clip (double (or (:clip reward-centering) 3.0))]
                (when-not (pos? clip)
                  (throw (ex-info "reward-centering clip must be positive"
                                  {:clip clip})))
                {:clip clip :loc nil :samples 0
                 :last-clipped nil :last-dev nil :last-scaled nil}))]
     (cond-> {:w-drive (double w-drive)
              :w-env (double w-env)
              :w-feedback (double w-feedback)
              :scale-rate (double scale-rate)
              :scale-floor (double scale-floor)
              :ema 0.0
              :scale (double scale-floor)
              :last-raw 0.0}
       (contains? opts :w-curiosity) (assoc :w-curiosity (double w-curiosity))
       rc (assoc :reward-centering rc)
       channel-normalize (assoc :channel-ema
                                (cond-> {:drive 0.0 :env 0.0 :feedback 0.0}
                                  (contains? opts :w-curiosity) (assoc :curiosity 0.0)))))))

(defn raw-reward
  "Weighted sum of {:drive-reduction :env-reward :feedback :curiosity}
  signals (curiosity weight defaults 0 / opt-in)."
  ^double [{:keys [w-drive w-env w-feedback w-curiosity]} signals]
  (+ (* (double w-drive) (double (:drive-reduction signals 0.0)))
     (* (double w-env) (double (:env-reward signals 0.0)))
     (* (double w-feedback) (double (:feedback signals 0.0)))
     (* (double (or w-curiosity 0.0)) (double (:curiosity signals 0.0)))))

(defn- channel-step [rate floor old x]
  (let [ema (+ (* (- 1.0 (double rate)) (double old))
               (* (double rate) (Math/abs (double x))))
        scale (max (double floor) ema)]
    [ema (if (pos? scale) (/ (double x) scale) 0.0)]))

(defn- compose-channel-normalized [credit signals cn rate]
  (let [floor (double (:scale-floor credit))
        channels [[:drive :drive-reduction :w-drive]
                  [:env :env-reward :w-env]
                  [:feedback :feedback :w-feedback]
                  [:curiosity :curiosity :w-curiosity]]
        stepped (into {}
                      (for [[key signal-k weight-k] channels
                            :let [[ema norm] (channel-step rate floor
                                                           (get cn key 0.0)
                                                           (get signals signal-k 0.0))]]
                        [key {:ema ema :norm norm
                              :weight (double (get credit weight-k 0.0))}]))
        raw-norm (reduce + 0.0
                         (map (fn [[_ v]] (* (double (:weight v)) (double (:norm v))))
                              stepped))
        ema (+ (* (- 1.0 (double rate)) (double (:ema credit)))
               (* (double rate) (Math/abs raw-norm)))
        scale (max (double floor) ema)
        scaled (if (pos? scale) (/ raw-norm scale) 0.0)
        cn' (cond-> {:drive (get-in stepped [:drive :ema])
                     :env (get-in stepped [:env :ema])
                     :feedback (get-in stepped [:feedback :ema])}
              (contains? cn :curiosity)
              (assoc :curiosity (get-in stepped [:curiosity :ema])))]
    [(assoc credit :ema ema :scale scale :last-raw raw-norm :channel-ema cn')
     scaled]))

(defn compose
  "Combine signals and update the running scale. Returns [credit' reward]
  where reward is raw divided by max(scale-floor, ema(|raw|)); the first
  large spike is bounded by about 1/scale-rate and sustained magnitudes
  converge to unit scale.

  With R2 :reward-centering {:clip 3.0}, raw is first centered by a clipped
  warm-start EMA location (loc starts at the first raw sample; later raw is
  clamped to loc +/- clip*max(scale-floor, ema), loc moves toward the clipped
  raw at :scale-rate; dev = raw - loc', then the existing abs-EMA scaling on
  |dev| is applied). Constant raw reward becomes ~0 after warm start. This
  shifts the objective by -c*sum_t gamma^t on constant task reward c, so R2
  changes the task when actions affect episode length; it is diagnostic-only,
  not a general fix. Option off leaves state/output identical.

  With A5 :channel-normalize true, each unweighted signal channel is
  independently abs-EMA scaled (floor :scale-floor, rate :scale-rate), signs
  preserved and no centering: n_c = s_c / max(floor, ema_c'). The weighted
  normalized sum raw_norm = sum_c w_c*n_c then goes through the existing
  outer abs-EMA scaling and is recorded as :last-raw; channel EMAs are kept
  under :channel-ema.

  Optional `opts` {:eta-scale s} temporarily scales the adaptive EMA learning
  rate :scale-rate by s for this compose call (stored :scale-rate is
  unchanged); default 1.0 preserves bit-identical behavior."
  ([credit signals] (compose credit signals nil))
  ([credit signals opts]
   (let [eta-scale (double (or (:eta-scale opts) 1.0))
         rate (* (double (:scale-rate credit)) eta-scale)
         floor (double (:scale-floor credit))
         cn (:channel-ema credit)
         rc (:reward-centering credit)]
    (if cn
      (compose-channel-normalized credit signals cn rate)
      (let [raw (raw-reward credit signals)]
        (if-not rc
          (let [ema (+ (* (- 1.0 rate) (double (:ema credit)))
                       (* rate (Math/abs raw)))
                scale (max floor ema)
                scaled (if (pos? scale) (/ raw scale) 0.0)]
            [(assoc credit :ema ema :scale scale :last-raw raw) scaled])
          (let [clip (double (:clip rc))
                old-loc (:loc rc)
                first? (nil? old-loc)
                old-ema (double (:ema credit))
                robust (max floor old-ema)
                clipped (if first?
                          raw
                          (Math/max (- (double old-loc) (* clip robust))
                                    (Math/min (+ (double old-loc) (* clip robust))
                                              raw)))
                loc (if first?
                      raw
                      (+ (double old-loc) (* rate (- (double clipped)
                                                     (double old-loc)))))
                dev (- raw loc)
                ema (+ (* (- 1.0 rate) old-ema) (* rate (Math/abs dev)))
                scale (max floor ema)
                scaled (if (pos? scale) (/ dev scale) 0.0)
                rc' (assoc rc
                           :loc loc
                           :samples (inc (long (:samples rc)))
                           :last-clipped clipped
                           :last-dev dev
                           :last-scaled scaled)]
            [(assoc credit :ema ema :scale scale :last-raw raw
                    :reward-centering rc')
             scaled])))))))
