(ns holon.lattice.model
  "A lattice of interacting dynamic-GLM nodes, learned online by EM with
  forgetting under Gamma priors, a generic design for arbitrary channels and
  scopes.

  Every node has C channels and predicts its next-bin counts from

      own(c) = mu(c) + sum over sources j, scales s, source channels c'
                         alpha(c, j, s, c') * h_j(s, c')

  where h_j are the source's fast and slow exponential histories. Sources
  are declared as :self, :parent (top-down context) or :neighbor (lateral
  interaction); each kind has its own prior share, so a link is bought with
  evidence. Default prior shares use a sparse hierarchical prior (:mu 0.8, :self-same 0.6, :parent-same 0.05, :neighbor-same 0.03
  with the matching cross shares) and :prior-weight 0.5; all are config
  overridable. Learning is online EM: observed counts are split among the
  baseline and sources in proportion to their contributions (E step), and
  enough statistics are discounted by :forget before mu and alpha are
  recomputed as posterior means under centred scale-free Gamma priors
  (M step). Defaults are generic posterior-predictive defaults: no L1 excitation penalty
  (:alpha-l1 0.0; set > 0 for opt-in Laplace sparsity), priors normalized
  over every source row (:prior-normalize :total; :kind opts into per-kind
  normalization), and the constant-rate dispersion rule (:disp-update
  :constant-rate, :disp-rate 0.02 on raw units with floor u; :adaptive-rate
  selects an EWMA dispersion with :disp-min/:disp-max clamps). A baseline
  level-discount keeps the baseline a local level. `predict-rates` caps
  excitation at :max-branching times the typical rate (excess moved to the
  baseline).

  `forecast` defaults to :forecast-mode :posterior-nb, a posterior-predictive
  sampler: stable-parameter projection, optional posterior parameter
  draws (:param-uncertainty), raw-unit negative-binomial count draws,
  persistent volume-faded :shock and :level-noise on separate streams,
  coherent bottom-up totals for kinds in :bottom-up, and fixed chunk RNG
  streams. :forecast-mode :per-channel selects a per-bin sampler
  (posterior-mean parameters, zero-inflated Gamma fractional channels and
  the outcome-driven calibration/coverage intervals below; :calib? and
  :coverage? apply only to that mode). :samples? true returns period-total
  draws; :paths? true returns per-bin path draws. Sparse observation
  (:active) updates the requested and observed nodes plus their descendants
  (absent children get zero observations) so child sums stay fresh and
  match dense blending. observe! accepts {:unit u} (default 1.0), the raw
  count unit used by the constant-rate dispersion rule and kappa prior weight;
  restructure and store preserve it.

  Forecasts learn online from realized outcomes, never from forecast samples
  or intervals. The :per-channel forecast's calibration residuals use the
  projected pre-update one-step rate from `predict-rates` (the same issued
  point rate forecast and scoring use; `:calib-pred` on each node records
  it), not the unprojected learning `:lam`. Each node/channel tracks
  quasi-Poisson dispersion (adaptive EWMA of squared pre-update residuals
  over that issued point rate, rate up to :disp-rate 0.2 falling to
  :disp-rate-min 0.005; :disp-min/:disp-max clamp it in adaptive mode), an
  exceedance calibration table of P(y>0) over :calib-edges (shrunk by
  :calib-shrink, discounted by :calib-forget), and a histogram of outcome
  log1p-residuals around the issued point rate (:cov-bins 256 over
  :cov-lo -12 to :cov-hi 4, discount :cov-forget 0.995). Integer-valued
  channels forecast discrete counts: negative binomial when dispersion > 1,
  dispersion-scaled Poisson with stochastic rounding when dispersion <= 1.
  Channels that have observed fractional values forecast zero-inflated Gamma
  with the calibrated exceedance probability and dispersion; the exceedance
  table is updated and applied only for fractional channels.
  For integer channels dispersion <= 1 uses a dispersion-scaled Poisson draw
  with stochastic rounding as an underdispersion approximation, and :p-any
  is the empirical sample exceedance fraction. With :coverage?
  true (default), :lo/:hi are the 10/90 residual quantiles (:cov-qlo 0.1,
  :cov-qhi 0.9, applied once at least :cov-min 10 effective bins are seen);
  :coverage? false restores sample quantiles, and :calib? false disables the
  exceedance table. Calibration uses only observed outcomes and the
  pre-update projected point rate, so calling forecast does not change learning
  and does not feed forecast values back into calibration. The raw P(y>0)
  used to bin fractional exceedance updates is Poisson for dispersion <= 1
  (the zero-inflated Gamma branch is then calibrated by its outcome table).

  Change detection is on by default with a smoothed baseline
  (:level-discount 0.96): each node/channel runs a two-sided CUSUM on
  Anscombe residuals of the projected pre-update prediction, standardized by
  learned dispersion ^ :cusum-disp-power (default 1.0, so noisy overdispersed
  channels keep a controlled false-alarm scale; dispersion <= 1 uses scale
  1). :cusum-k (0.5) slack, :cusum-h (4.5) alarm threshold, :cusum-warmup (10)
  observations before a channel is monitored. An alarm writes the current bin
  to that channel's timestamped regime flag (:regime-flag) and sets
  :regime-strength to 1. For the alarmed channel, :regime-strength temporarily
  moves :forget toward :cusum-forget (0.98, the default :forget, so excitation
  learning is untouched) and :level-discount toward :cusum-level-discount
  (0.3); it decays by :cusum-decay (0.85) per active bin, drops to zero below
  1e-3, and skipped sparse bins decay lazily. regime-flag, regime-strength and
  regime-active? expose the signal. :cusum-enabled false turns detection off,
  leaving no regime arrays and unchanged learning."
  (:require [augur.math :as m]
            [augur.calibrate :as ac]
            [holon.lattice.calibrate :as hcal]
            [holon.lattice.kernels :as k]
            [holon.lattice.parallel :as parallel]))

(set! *unchecked-math* true)

(def ^:private double-array-class (Class/forName "[D"))
(def ^:private long-array-class (Class/forName "[J"))

(def defaults
  {:channels 6
   :decays [0.5 0.93]
   :forget 0.98
   :level-discount 0.96
   :prior-weight 0.5
   :pooling true
   :share {:mu 0.8
           :self-same 0.6 :self-cross 0.01
           :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.03 :neighbor-cross 0.001}
   :scale-split [0.85 0.15]
   :max-growth 20.0
   :max-branching 0.95
   :blend-forget 0.95
   :alpha-l1 0.0
   :cusum-enabled true
   :cusum-warmup 10
   :cusum-k 0.5
   :cusum-h 4.5
   :cusum-forget 0.98
   :cusum-level-discount 0.3
   :cusum-decay 0.85
   :cusum-disp-power 1.0
   :disp-rate 0.02
   :disp-rate-min 0.005
   :disp-update :constant-rate
   :disp-min 0.05
   :disp-max 100.0
   :calib? true
   :calib-edges [0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.65 0.8 0.92 1.0]
   :calib-shrink 1.0
   :calib-forget 0.999
   :coverage? true
   :cov-bins 256
   :cov-lo -12.0
   :cov-hi 4.0
   :cov-forget 0.995
   :cov-qlo 0.1
   :cov-qhi 0.9
   :cov-min 10.0
   :prior-normalize :total
   :forecast-mode :posterior-nb
   :param-uncertainty false
   :bottom-up #{}
   :shock {:sd 0.0 :volume 20.0}
   :level-noise 0.0})

(defn- finite? [x]
  (and (number? x) (= x x) (< (Math/abs (double x)) Double/POSITIVE_INFINITY)))

(defn- integral? [x]
  (and (finite? x) (== (double x) (Math/floor (double x)))))

(defn- validate-config [cfg]
  (let [C (:channels cfg)
        decays (:decays cfg)
        shares (:share cfg)
        split (:scale-split cfg)]
    (when-not (and (integral? C) (pos? (long C)))
      (throw (ex-info "lattice :channels must be a positive integer" {:channels C})))
    (when-not (and (sequential? decays) (seq decays))
      (throw (ex-info "lattice :decays must be a non-empty sequence" {:decays decays})))
    (doseq [d decays]
      (when-not (and (finite? d) (<= 0.0 (double d)) (< (double d) 1.0))
        (throw (ex-info "lattice decay must be in [0,1)" {:decay d}))))
    (when-not (and (sequential? split) (= (count split) (count decays)))
      (throw (ex-info "lattice :scale-split must have one entry per decay"
                      {:scale-split split :decays decays})))
    (doseq [w split]
      (when-not (and (finite? w) (>= (double w) 0.0))
        (throw (ex-info "lattice :scale-split entries must be non-negative" {:scale-split split}))))
    (when-not (pos? (reduce + (map double split)))
      (throw (ex-info "lattice :scale-split must have positive total" {:scale-split split})))
    (when-not (and (finite? (:forget cfg)) (< 0.0 (double (:forget cfg)) 1.0))
      (throw (ex-info "lattice :forget must be in (0,1)" {:forget (:forget cfg)})))
    (when-not (and (finite? (:level-discount cfg))
                   (< 0.0 (double (:level-discount cfg)) 1.0000000001))
      (throw (ex-info "lattice :level-discount must be in (0,1]" {:level-discount (:level-discount cfg)})))
    (when-not (and (finite? (:prior-weight cfg)) (pos? (double (:prior-weight cfg))))
      (throw (ex-info "lattice :prior-weight must be positive" {:prior-weight (:prior-weight cfg)})))
    (when-not (boolean? (:pooling cfg))
      (throw (ex-info "lattice :pooling must be a boolean" {:pooling (:pooling cfg)})))
    (when (and (some? (:kind-fn cfg)) (not (ifn? (:kind-fn cfg))))
      (throw (ex-info "lattice :kind-fn must be a function of node id" {:kind-fn (:kind-fn cfg)})))
    (when (and (some? (:channel-names cfg))
               (not (sequential? (:channel-names cfg))))
      (throw (ex-info "lattice :channel-names must be a sequence"
                      {:channel-names (:channel-names cfg)})))
    (when-not (and (finite? (:max-growth cfg)) (pos? (double (:max-growth cfg))))
      (throw (ex-info "lattice :max-growth must be positive" {:max-growth (:max-growth cfg)})))
    (when-not (and (finite? (:max-branching cfg)) (pos? (double (:max-branching cfg))))
      (throw (ex-info "lattice :max-branching must be positive" {:max-branching (:max-branching cfg)})))
    (when-not (and (finite? (:blend-forget cfg)) (< 0.0 (double (:blend-forget cfg)) 1.0))
      (throw (ex-info "lattice :blend-forget must be in (0,1)" {:blend-forget (:blend-forget cfg)})))
    (when-not (and (finite? (:alpha-l1 cfg)) (>= (double (:alpha-l1 cfg)) 0.0))
      (throw (ex-info "lattice :alpha-l1 must be a non-negative number" {:alpha-l1 (:alpha-l1 cfg)})))
    (when-not (and (integral? (:cusum-warmup cfg)) (>= (long (:cusum-warmup cfg)) 0))
      (throw (ex-info "lattice :cusum-warmup must be a non-negative integer"
                      {:cusum-warmup (:cusum-warmup cfg)})))
    (when-not (and (finite? (:cusum-k cfg)) (>= (double (:cusum-k cfg)) 0.0))
      (throw (ex-info "lattice :cusum-k must be a non-negative number" {:cusum-k (:cusum-k cfg)})))
    (when-not (and (finite? (:cusum-h cfg)) (pos? (double (:cusum-h cfg))))
      (throw (ex-info "lattice :cusum-h must be positive" {:cusum-h (:cusum-h cfg)})))
    (when-not (and (finite? (:cusum-forget cfg)) (< 0.0 (double (:cusum-forget cfg)) 1.0))
      (throw (ex-info "lattice :cusum-forget must be in (0,1)" {:cusum-forget (:cusum-forget cfg)})))
    (when-not (and (finite? (:cusum-level-discount cfg))
                   (< 0.0 (double (:cusum-level-discount cfg)) 1.0000000001))
      (throw (ex-info "lattice :cusum-level-discount must be in (0,1]"
                      {:cusum-level-discount (:cusum-level-discount cfg)})))
    (when-not (and (finite? (:cusum-decay cfg)) (<= 0.0 (double (:cusum-decay cfg)) 1.0))
      (throw (ex-info "lattice :cusum-decay must be in [0,1]" {:cusum-decay (:cusum-decay cfg)})))
    (when-not (and (finite? (:cusum-disp-power cfg))
                   (>= (double (:cusum-disp-power cfg)) 0.0))
      (throw (ex-info "lattice :cusum-disp-power must be non-negative"
                      {:cusum-disp-power (:cusum-disp-power cfg)})))
    (when-not (and (finite? (:disp-rate cfg)) (<= 0.0 (double (:disp-rate cfg)) 1.0))
      (throw (ex-info "lattice :disp-rate must be in [0,1]" {:disp-rate (:disp-rate cfg)})))
    (when-not (#{:adaptive-rate :constant-rate} (:disp-update cfg))
      (throw (ex-info "lattice :disp-update must be :adaptive-rate or :constant-rate"
                      {:disp-update (:disp-update cfg)})))
    (when-not (and (finite? (:disp-rate-min cfg))
                   (< 0.0 (double (:disp-rate-min cfg))
                      (inc (double (:disp-rate cfg))))
                   (<= (double (:disp-rate-min cfg)) (double (:disp-rate cfg))))
      (throw (ex-info "lattice :disp-rate-min must be in (0, disp-rate]" {:disp-rate-min (:disp-rate-min cfg)})))
    (when-not (and (finite? (:disp-min cfg)) (pos? (double (:disp-min cfg))))
      (throw (ex-info "lattice :disp-min must be positive" {:disp-min (:disp-min cfg)})))
    (when-not (and (finite? (:disp-max cfg)) (>= (double (:disp-max cfg)) (double (:disp-min cfg))))
      (throw (ex-info "lattice :disp-max must be at least :disp-min"
                      {:disp-min (:disp-min cfg) :disp-max (:disp-max cfg)})))
    (let [edges (:calib-edges cfg)]
      (when-not (and (sequential? edges) (seq edges))
        (throw (ex-info "lattice :calib-edges must be a non-empty sequence" {:calib-edges edges})))
      (let [es (mapv double edges)]
        (when-not (every? #(and (finite? %) (<= 0.0 % 1.0)) es)
          (throw (ex-info "lattice :calib-edges entries must be in [0,1]" {:calib-edges edges})))
        (when-not (apply < es)
          (throw (ex-info "lattice :calib-edges must be strictly increasing" {:calib-edges edges})))
        (when-not (== 1.0 (double (peek es)))
          (throw (ex-info "lattice :calib-edges must end at 1.0" {:calib-edges edges})))))
    (when-not (and (finite? (:calib-shrink cfg)) (>= (double (:calib-shrink cfg)) 0.0))
      (throw (ex-info "lattice :calib-shrink must be non-negative" {:calib-shrink (:calib-shrink cfg)})))
    (when-not (and (finite? (:calib-forget cfg)) (< 0.0 (double (:calib-forget cfg)) 1.0000000001))
      (throw (ex-info "lattice :calib-forget must be in (0,1]" {:calib-forget (:calib-forget cfg)})))
    (when-not (and (integral? (:cov-bins cfg)) (>= (long (:cov-bins cfg)) 2))
      (throw (ex-info "lattice :cov-bins must be an integer >= 2" {:cov-bins (:cov-bins cfg)})))
    (when-not (and (finite? (:cov-lo cfg)) (finite? (:cov-hi cfg))
                   (< (double (:cov-lo cfg)) (double (:cov-hi cfg))))
      (throw (ex-info "lattice :cov-lo must be less than :cov-hi"
                      {:cov-lo (:cov-lo cfg) :cov-hi (:cov-hi cfg)})))
    (when-not (and (finite? (:cov-forget cfg)) (< 0.0 (double (:cov-forget cfg)) 1.0000000001))
      (throw (ex-info "lattice :cov-forget must be in (0,1]" {:cov-forget (:cov-forget cfg)})))
    (when-not (and (finite? (:cov-qlo cfg)) (finite? (:cov-qhi cfg))
                   (< 0.0 (double (:cov-qlo cfg)) (double (:cov-qhi cfg)) 1.0))
      (throw (ex-info "lattice :cov-qlo and :cov-qhi must be in (0,1) with qlo < qhi"
                      {:cov-qlo (:cov-qlo cfg) :cov-qhi (:cov-qhi cfg)})))
    (when-not (and (finite? (:cov-min cfg)) (>= (double (:cov-min cfg)) 0.0))
      (throw (ex-info "lattice :cov-min must be non-negative" {:cov-min (:cov-min cfg)})))
    (let [shock (:shock cfg)]
      (when-not (map? shock)
        (throw (ex-info "lattice :shock must be a map" {:shock shock})))
      (when-not (and (finite? (:sd shock)) (>= (double (:sd shock)) 0.0))
        (throw (ex-info "lattice :shock :sd must be non-negative" {:shock shock})))
      (when-not (and (finite? (:volume shock)) (pos? (double (:volume shock))))
        (throw (ex-info "lattice :shock :volume must be positive" {:shock shock}))))
    (when-not (and (finite? (:level-noise cfg)) (>= (double (:level-noise cfg)) 0.0))
      (throw (ex-info "lattice :level-noise must be non-negative" {:level-noise (:level-noise cfg)})))
    (when-not (map? shares)
      (throw (ex-info "lattice :share must be a map" {:share shares})))
    (when-not (#{:kind :total} (:prior-normalize cfg))
      (throw (ex-info "lattice :prior-normalize must be :kind or :total"
                      {:prior-normalize (:prior-normalize cfg)})))
    (when-not (#{:per-channel :posterior-nb} (:forecast-mode cfg))
      (throw (ex-info "lattice :forecast-mode must be :per-channel or :posterior-nb"
                      {:forecast-mode (:forecast-mode cfg)})))
    (when-not (boolean? (:param-uncertainty cfg))
      (throw (ex-info "lattice :param-uncertainty must be a boolean"
                      {:param-uncertainty (:param-uncertainty cfg)})))
    (when-not (or (nil? (:bottom-up cfg)) (set? (:bottom-up cfg)))
      (throw (ex-info "lattice :bottom-up must be a set of node kinds"
                      {:bottom-up (:bottom-up cfg)})))
    (doseq [k [:mu :self-same :self-cross :parent-same :parent-cross :neighbor-same :neighbor-cross]]
      (let [v (get shares k)]
        (when-not (and (finite? v) (<= 0.0 (double v) 1.0))
          (throw (ex-info "lattice share must be in [0,1]" {:key k :value v})))))
    cfg))

(defn- merge-config [config]
  (let [merged (merge-with (fn [a b] (if (and (map? a) (some? b)) (merge a b) b))
                           defaults (or config {}))
        merged (if (and (contains? config :decays)
                        (not (contains? config :scale-split))
                        (not= (count (:scale-split merged)) (count (:decays merged))))
                 (let [n (count (:decays merged))
                       raw (mapv (fn [i] (Math/pow 0.5 (double i))) (range n))
                       tot (reduce + raw)]
                   (assoc merged :scale-split (mapv (fn [w] (/ (double w) tot)) raw)))
                 merged)]
    (validate-config merged)))

(defn- kind-shares [cfg kind]
  (let [s (:share cfg)]
    (case kind
      :self [(:self-same s) (:self-cross s)]
      :parent [(:parent-same s) (:parent-cross s)]
      :neighbor [(:neighbor-same s) (:neighbor-cross s)])))

(defn node-kind
  "Resolve a node's kind generically: explicit node :kind, else the config
  :kind-fn applied to its id, else :default. Callers that want pooling by
  kind must annotate structures with :kind or supply :kind-fn."
  [cfg n]
  (or (:kind n)
      (when-let [kf (:kind-fn cfg)]
        (kf (:id n)))
      :default))

(defn- default-share
  ^double [cfg src-kind ^long s ^long c ^long c2]
  (let [sh (:share cfg)
        [same cross] (case src-kind
                       :self [(:self-same sh) (:self-cross sh)]
                       :parent [(:parent-same sh) (:parent-cross sh)]
                       :neighbor [(:neighbor-same sh) (:neighbor-cross sh)])]
    (double (* (double (nth (:scale-split cfg) s))
               (double (if (= c c2) same cross))))))

(defn- fill-prior!
  [node cfg pool ^long C ^long S ^long sc]
  (let [k (long (:k node))
        ^doubles prior (:prior node)
        ^doubles mu-share (:mu-share node)
        scale-split (:scale-split cfg)
        kinds (:kinds node)
        kind (:kind node)
        ksc (* k sc)
        sh (:share cfg)
        mu-default (double (:mu sh))
        pooled-mu (when pool (get-in pool [:mu kind]))
        pooled-shares (when pool (:shares pool))]
    ;; fill prior rows: source j outer so kind-share lookup is once per source
    (dotimes [j k]
      (let [src-kind (nth kinds j)
            shared (when pool (get pooled-shares [kind src-kind]))
            [same cross] (when-not shared (kind-shares cfg src-kind))]
        (if shared
          (dotimes [c C]
            (let [dst (+ (* (long c) ksc) (* (long j) sc))
                  srcbase (* (long c) sc)]
              (dotimes [s S]
                (System/arraycopy ^doubles shared
                                  (+ srcbase (* (long s) C))
                                  prior
                                  (+ dst (* (long s) C))
                                  C))))
          (dotimes [c C]
            (let [dst (+ (* (long c) ksc) (* (long j) sc))]
              (dotimes [s S]
                (let [sv (nth scale-split s)
                      diag (* sv same)
                      off (* sv cross)
                      base (+ dst (* (long s) C))]
                  (dotimes [c2 C]
                    (aset prior (+ base (long c2))
                          (double (if (= c c2) diag off)))))))))))
    ;; mu-share and per-channel normalization
    (dotimes [c C]
      (if pool
        (let [pv (if pooled-mu (nth pooled-mu c) nil)]
          (aset mu-share c (Math/min 0.8 (Math/max 0.02
                                                   (double (or pv mu-default))))))
        (aset mu-share c mu-default))
      (let [row-start (* (long c) ksc)
            total-kind (fn []
                         (loop [j 0 seen [] acc 0.0]
                           (if (< j k)
                             (let [kd (nth kinds j)
                                   dup? (loop [p 0]
                                          (if (< p (count seen))
                                            (if (= (nth seen p) kd) true (recur (inc p)))
                                            false))]
                               (if dup?
                                 (recur (inc j) seen acc)
                                 (let [srow (loop [q 0 a 0.0]
                                              (if (< q sc)
                                                (recur (inc q)
                                                       (+ a (aget prior (+ row-start (* (long j) sc) q))))
                                                a))]
                                   (recur (inc j) (conj seen kd) (+ acc srow)))))
                             acc)))
            total (if (if pool true (= :total (:prior-normalize cfg)))
                    (loop [i 0 acc 0.0]
                      (if (< i ksc)
                        (recur (inc i) (+ acc (aget prior (+ row-start i))))
                        acc))
                    (total-kind))
            f (/ (- 1.0 (aget mu-share c)) (Math/max 1e-12 total))]
        (dotimes [i ksc]
          (aset prior (+ row-start i) (* f (aget prior (+ row-start i)))))))
    node))

(declare refresh! refresh-node! predict-rates fill-issued!)

(defn- ones ^doubles [^long n]
  (let [a (double-array n)]
    (dotimes [i n] (aset a i 1.0))
    a))

(defn- make-node
  "Build one lattice node from a structure node description."
  [n index cfg pool ^long C ^long S ^long sc]
  (let [id (:id n)
        has? #(contains? index %)
        srcs (into [[id :self]]
                   (concat (map (fn [p] [p :parent]) (filter has? (:parents n)))
                           (map (fn [p] [p :neighbor]) (filter has? (:neighbors n)))))
        k (count srcs)
        src (long-array (map (comp index first) srcs))
        node {:id id
              :kind (node-kind cfg n)
              :level (:level n)
              :parents (vec (filter has? (:parents n)))
              :neighbors (vec (filter has? (:neighbors n)))
              :children (vec (:children n))
              :child-idx (long-array (keep #(index %) (:children n)))
              :sources (mapv first srcs)
              :kinds (mapv second srcs)
              :src src
              :k k
              :prior (double-array (* C k sc))
              :mu-share (double-array C)
              :h (double-array sc)
              :obs (double-array C)
              :ybar (double-array C)
              :mu (double-array C)
              :smu (double-array C)
              :tmu (double-array C)
              :alpha (double-array (* C k sc))
              :sa (double-array (* C k sc))
              :ta (double-array (* C k sc))
              :r (double-array C)
              :lam-own (double-array C)
              :lam (double-array C)
              :calib-pred (double-array C)
              :lam-ch (double-array C)
              :chsum (double-array C)
              :kappa (ones C)
              :sk (double-array C)
              :tk (double-array C)
              :loss-own (ones C)
              :loss-ch (ones C)
              :disp (ones C)
              :cal-n (double-array (* C (count (:calib-edges cfg))))
              :cal-pos (double-array (* C (count (:calib-edges cfg))))
              :cal-scale (ones C)
              :frac (double-array C)
              :res-hist (double-array (* C (long (:cov-bins cfg))))
              :res-scale (ones C)
              :res-total (double-array C)}
        node (if (:cusum-enabled cfg)
               (let [flags (long-array C)
                     lasts (long-array C)]
                 (dotimes [c C] (aset flags c -1) (aset lasts c -1))
                 (assoc node
                        :cusum-pos (double-array C)
                        :cusum-neg (double-array C)
                        :regime-flag flags
                        :regime-strength (double-array C)
                        :regime-last lasts))
               node)]
    (fill-prior! node cfg pool C S sc)
    node))

(defn- normalize-structure
  "Normalize a structure's parent/child links. An explicit :parents or
  :children collection is preserved in the given order (a parent's children
  may deliberately exclude auxiliary view nodes, and source
  order matters for deterministic learning/forecast draws); a node missing
  the :parents key gets parents inferred from the explicit :children lists,
  and a node missing :children gets children inferred from explicit :parents.
  Links to unknown node ids are ignored."
  [structure]
  (let [nodes (vec (:nodes structure))
        ids (mapv :id nodes)
        index (into {} (map-indexed (fn [i id] [id i]) ids))
        n (count nodes)
        ps0 (mapv (fn [nd]
                    (when (contains? nd :parents)
                      (vec (distinct (keep index (:parents nd))))))
                  nodes)
        cs0 (mapv (fn [nd]
                    (when (contains? nd :children)
                      (vec (distinct (keep index (:children nd))))))
                  nodes)
        ;; explicit edges contribute to the opposite side only when that
        ;; side was not given explicitly
        ps1 (vec (for [i (range n)]
                   (if (some? (nth ps0 i))
                     (nth ps0 i)
                     (vec (keep-indexed (fn [j cs]
                                          (when (and cs (some #(= i %) cs)) j))
                                        cs0)))))
        cs1 (vec (for [i (range n)]
                   (if (some? (nth cs0 i))
                     (nth cs0 i)
                     (vec (keep-indexed (fn [j ps]
                                          (when (and ps (some #(= i %) ps)) j))
                                        ps0)))))]
    (mapv (fn [i nd]
            (assoc nd
                   :parents (mapv #(nth ids %) (or (nth ps1 i) []))
                   :children (mapv #(nth ids %) (or (nth cs1 i) []))))
          (range n) nodes)))

(defn- sort-order
  "Topological order with children before parents, derived from :children
  links (not from :level). Ties break by node index. Throws on cycles."
  [nodes]
  (let [n (count nodes)
        id->idx (into {} (map-indexed (fn [i nd] [(:id nd) i]) nodes))
        children (mapv (fn [nd]
                         (distinct (keep id->idx (:children nd))))
                       nodes)
        indeg (long-array n)
        ^objects dependents (object-array n)
        _ (dotimes [p n]
            (let [ch (nth children p)]
              (aset indeg p (long (count ch)))
              (loop [xs (seq ch)]
                (when xs
                  (let [ci (long (first xs))
                        v (aget dependents ci)]
                    (aset dependents ci (conj v (long p)))
                    (recur (next xs)))))))
        heap (long-array (max 1 n))
        init-size (loop [i 0 sz 0]
                    (if (< i n)
                      (if (zero? (aget indeg i))
                        (do (aset heap sz (long i)) (recur (inc i) (inc sz)))
                        (recur (inc i) sz))
                      sz))]
    (loop [size (long init-size) order (transient []) left n]
      (if (zero? left)
        (persistent! order)
        (if (zero? size)
          (throw (ex-info "cycle in lattice structure links"
                          {:nodes (mapv :id nodes)}))
          (let [pick (long (aget heap 0))
                newsize (dec size)
                lastv (long (aget heap newsize))]
            ;; sift down lastv at root over [0,newsize)
            (loop [pos 0]
              (let [l (inc (* 2 pos))]
                (if (< l newsize)
                  (let [r (inc l)
                        best (if (and (< r newsize)
                                      (< (aget heap r) (aget heap l)))
                               r l)]
                    (if (< (aget heap best) lastv)
                      (do (aset heap pos (aget heap best))
                          (recur best))
                      (aset heap pos lastv)))
                  (aset heap pos lastv))))
            ;; release newly zero-indegree dependents onto heap
            (let [size' (loop [ps (aget dependents pick) j 0 sz (long newsize)]
                          (if (and ps (< j (count ps)))
                            (let [p (long (nth ps j))
                                  d (dec (aget indeg p))]
                              (aset indeg p d)
                              (if (zero? d)
                                ;; push p (sift up)
                                (let [sz2 (loop [pos (long sz)]
                                            (if (pos? pos)
                                              (let [par (quot (dec pos) 2)
                                                    pv (aget heap par)]
                                                (if (< p pv)
                                                  (do (aset heap pos pv) (recur par))
                                                  (do (aset heap pos p) (inc sz))))
                                              (do (aset heap 0 p) (inc sz))))]
                                  (recur ps (inc j) (long sz2)))
                                (recur ps (inc j) sz)))
                            sz))]
              (recur (long size') (conj! order pick) (dec left)))))))))

(defn- apply-order
  "Attach topological order and an index -> rank lookup to `model`."
  [model nodes]
  (let [order (sort-order nodes)
        rank (long-array (count nodes))]
    (dotimes [r (count order)] (aset rank (long (nth order r)) (long r)))
    (assoc model :nodes nodes :order order :rank rank)))

(defn- make-scratch [^long n ^long C decays cfg]
  (let [S (long (count decays))
        sc (* S C)
        K (long (count (:calib-edges cfg)))]
    {:h-flat (double-array (* n sc))
     :ybar-flat (double-array (* n C))
     :lam-flat (double-array (* n C))
     :calib-flat (double-array (* n C))
     :rates-flat (double-array (* n C))
     :zero-c (double-array C)
     :ip (long-array 3)
     :dp (double-array 4)
     :cusum-ip (long-array 3)
     :cusum-dp (double-array 3)
     :seen-pack (long-array n)
     :pack-gen (long-array 1)
     :flat-gen (long-array 1)
     :closure-cache (object-array 1)
     :flat-cache (object-array 1)
     :seen-active (long-array n)
     :active-gen (long-array 1)
     :stack (long-array n)
     :active-buf (long-array n)
     :slot (long-array n)
     :ys (object-array n)
     :rho-c (double-array C)
     :level-c (double-array C)
     :obs-ch (double-array C)
     :cal-edges (double-array (map double (:calib-edges cfg)))
     :pi-ip (long-array 5)
     :pi-dp (double-array 2)
     :cd-ip (long-array 3)
     :cd-dp (double-array 6)
     :disp-rel (double-array C)
     :pav-y (double-array K)
     :pav-w (double-array K)
     :pav-t (long-array K)
     :decays (double-array (map double decays))}))

(defn- ensure-scratch!
  "Return `model` with scratch buffers sized for its nodes."
  [model]
  (let [s (:scratch model)
        nodes (:nodes model)
        cfg (:config model)
        C (long (:channels cfg))
        S (long (count (:decays cfg)))
        sc (* S C)
        n (count nodes)]
    (if (and s
             (let [^doubles hf (:h-flat s)]
               (and (= (alength hf) (* n sc))
                    (= (alength ^doubles (:zero-c s)) C)
                    (= (alength ^objects (:ys s)) n)
                    (= (alength ^doubles (:rates-flat s)) (* n C)))))
      model
      (assoc model :scratch (make-scratch n C (:decays cfg) cfg)))))

(defn- pack-flats!
  "Copy histories and running means into scratch flat buffers: all nodes
  when `active-idxs` is nil (dense), otherwise the active nodes and their
  source nodes (the only histories/means the sparse kernels read)."
  [model active-idxs]
  (let [cfg (:config model)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        nodes (:nodes model)
        n (count nodes)
        s (:scratch model)
        ^doubles hf (:h-flat s)
        ^doubles yf (:ybar-flat s)
        copy! (fn [i]
                (let [node (nth nodes i)]
                  (System/arraycopy ^doubles (:h node) 0 hf (* (long i) sc) sc)
                  (System/arraycopy ^doubles (:ybar node) 0 yf (* (long i) C) C)))]
    (if (nil? active-idxs)
      (dotimes [i n] (copy! i))
      (let [^longs seen (:seen-pack s)
            ^longs gen-arr (:pack-gen s)
            gen (inc (aget gen-arr 0))]
        (aset gen-arr 0 gen)
        (doseq [i active-idxs]
          (let [i (long i)]
            (when (not= (aget seen i) gen)
              (aset seen i gen)
              (copy! i))
            (let [^longs src (:src (nth nodes i))]
              (dotimes [j (alength src)]
                (let [si (long (aget src j))]
                  (when (not= (aget seen si) gen)
                    (aset seen si gen)
                    (copy! si)))))))))
    (let [^longs fg (:flat-gen s)]
      (when fg (aset fg 0 (inc (aget fg 0)))))
    model))

(defn- pack-ybar!
  "Copy the running means of `idxs` (all nodes when nil) into ybar-flat."
  [model idxs]
  (let [C (long (get-in model [:config :channels]))
        nodes (:nodes model)
        ^doubles yf (:ybar-flat (:scratch model))
        is (or idxs (range (count nodes)))]
    (doseq [i is]
      (let [i (long i)]
        (System/arraycopy ^doubles (:ybar (nth nodes i)) 0 yf (* i C) C))))
  model)

(defn- build-model
  "Build a fresh model without the final refresh pass (callers that copy
  state into it refresh once at the end)."
  [structure config pool]
  (let [cfg (merge-config config)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (normalize-structure structure)
        index (into {} (map-indexed (fn [i n] [(:id n) i]) nodes))
        _ (when-not (= (count index) (count nodes))
            (throw (ex-info "duplicate node ids in lattice structure" {:nodes (mapv :id nodes)})))
        built (mapv (fn [i n] (make-node n index cfg pool C S sc)) (range) nodes)]
    (-> (apply-order {:config cfg :pool pool :index index :nodes built :bin -1
                      :struct-gen 0 :unit 1.0
                      :stats {:bins 0 :se 0.0 :points 0}}
                     built)
        (assoc :scratch (make-scratch (count built) C (:decays cfg) cfg)))))

(defn create
  "A fresh model over `structure`:
    {:nodes [{:id \"a\" :level 0 :parents [...] :neighbors [...] :children [...]} ...]}"
  ([structure] (create structure {}))
  ([structure config] (create structure config nil))
  ([structure config pool]
   (refresh! (build-model structure config pool))))
(defn add-node
  "Add one node to an existing model at runtime. The node spec has :id, :level
  and optional :parents, :neighbors, :children. Parents already in the model
  get this node added to their :children (so bottom-up composition sees it).
  Returns the model unchanged if the id already exists."
  [model n]
  (let [id (:id n)]
    (if (contains? (:index model) id)
      model
      (let [cfg (:config model)
            C (long (:channels cfg))
            S (count (:decays cfg))
            sc (* S C)
            old-nodes (:nodes model)
            new-idx (count old-nodes)
            index' (assoc (:index model) id new-idx)
            node (let [nd (make-node n index' cfg (:pool model) C S sc)
                       u (double (or (:unit model) 1.0))]
                   (when-not (== u 1.0)
                     (java.util.Arrays/fill ^doubles (:disp nd) u))
                   nd)
            parent-set (set (:parents n))
            nodes' (mapv (fn [nd]
                           (if (contains? parent-set (:id nd))
                             (let [kids (conj (vec (:children nd)) id)]
                               (assoc nd
                                      :children kids
                                      :child-idx (long-array (keep #(index' %) kids))))
                             nd))
                         old-nodes)
            all-nodes (conj nodes' node)
            model' (-> (assoc model :index index')
                       (apply-order all-nodes)
                       (update :struct-gen (fnil inc 0))
                       (ensure-scratch!))]
        (refresh-node! model' node)
        model'))))

(defn- refresh-node-native!
  "Refresh one node with the native kernel; scratch ybar-flat must hold its
  sources' current running means."
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        w (double (:prior-weight cfg))
        l1 (double (or (get-in model [:config :alpha-l1]) 0.0))
        ybarflat (:ybar-flat (:scratch model))]
    (k/refresh-node! (:mu node) (:alpha node) (:smu node) (:tmu node)
                     (:h node) (:mu-share node) (:sa node) (:ta node)
                     (:prior node) (:ybar node) ybarflat
                     (:src node) (long (:k node)) C sc w l1)
    node))

(defn- refresh-node!
  "Refresh one node, first packing its sources' running means into scratch."
  [model node]
  (let [model (ensure-scratch! model)
        cfg (:config model)
        C (long (:channels cfg))
        nodes (:nodes model)
        ^doubles yf (:ybar-flat (:scratch model))
        ^longs src (:src node)]
    (dotimes [j (alength src)]
      (let [si (long (aget src j))]
        (System/arraycopy ^doubles (:ybar (nth nodes si)) 0 yf (* si C) C)))
    (refresh-node-native! model node)))

(defn refresh!
  "Recompute every node's mu and alpha from sufficient statistics."
  [model]
  (let [model (ensure-scratch! model)
        cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        w (double (:prior-weight cfg))
        l1 (double (or (get-in model [:config :alpha-l1]) 0.0))
        nodes (:nodes model)
        ybarflat (:ybar-flat (:scratch model))]
    (pack-ybar! model nil)
    (let [n (count nodes)]
      (dotimes [i n]
        (let [node (nth nodes i)]
          (k/refresh-node! (:mu node) (:alpha node) (:smu node) (:tmu node)
                           (:h node) (:mu-share node) (:sa node) (:ta node)
                           (:prior node) (:ybar node) ybarflat
                           (:src node) (long (:k node)) C sc w l1))))
    model))

(defn- own-rate!
  "Fill :lam-own of one node from its baseline and its sources' histories;
  scratch h-flat must hold all node histories."
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        hf (:h-flat (:scratch model))]
    (k/own-rate! (:lam-own node) (:mu node) (:alpha node) hf
                 (:src node) (long (:k node)) C sc)
    node))

(defn- blend-node!
  "Fill :chsum, :lam-ch and :lam for one node from its own rate and its
  children's already-computed blended rates (scratch lam-flat holds rates by
  node index)."
  [model node idx]
  (let [cfg (:config model)
        C (long (:channels cfg))
        max-growth (double (:max-growth cfg))
        lamflat (:lam-flat (:scratch model))]
    (k/blend! (:lam node) (:lam-ch node) (:chsum node) (:lam-own node)
              (:kappa node) (:loss-own node) (:loss-ch node) (:ybar node)
              lamflat (:child-idx node) (long (alength ^longs (:child-idx node)))
              (long idx) C max-growth)
    node))

(defn- predict-all!
  "Fill :lam-own, :chsum, :lam-ch and :lam for every node, or only the
  active node indices in `active-idxs` (already sorted children-before-parents
  by rank), without scanning inactive nodes. Scratch h-flat/ybar-flat must be
  packed by the caller."
  ([model] (predict-all! model nil))
  ([model active-idxs]
   (let [cfg (:config model)
         C (long (:channels cfg))
         sc (* (count (:decays cfg)) C)
         max-growth (double (:max-growth cfg))
         nodes (:nodes model)
         scratch (:scratch model)
         ^doubles hf (:h-flat scratch)
         ^doubles lamflat (:lam-flat scratch)
         own! (fn [node]
                (k/own-rate! (:lam-own node) (:mu node) (:alpha node) hf
                             (:src node) (long (:k node)) C sc))
         blend! (fn [node idx]
                  (let [^longs ch (:child-idx node)]
                    (k/blend! (:lam node) (:lam-ch node) (:chsum node)
                              (:lam-own node) (:kappa node) (:loss-own node)
                              (:loss-ch node) (:ybar node) lamflat ch
                              (long (alength ch)) (long idx) C max-growth)))]
     (if active-idxs
       (do
         (doseq [i active-idxs] (own! (nodes (long i))))
         (doseq [i active-idxs] (blend! (nodes (long i)) i)))
       (do
         (doseq [node nodes] (own! node))
         (doseq [i (:order model)] (blend! (nth nodes (long i)) i)))))))

(defn- update-cusum!
  "Update per-node/channel two-sided CUSUM accumulators on Anscombe residuals
  of the projected issued rate, standardized by max(1, dispersion) ^
  :cusum-disp-power, after predictions are made and before learning. Channels
  with fewer than :cusum-warmup prior observations are skipped. On an alarm
  set the timestamped regime flag and strength=1 for that channel and reset
  both accumulators."
  [model active-idxs ys bin pure? unit]
  (let [cfg (:config model)
        C (long (:channels cfg))
        nodes (:nodes model)
        scratch (:scratch model)
        ^longs ip (:cusum-ip scratch)
        ^doubles dp (:cusum-dp scratch)
        ^doubles drel (:disp-rel scratch)]
    (aset ip 0 C)
    (aset ip 1 bin)
    (aset ip 2 (long (:cusum-warmup cfg)))
    (aset dp 0 (double (:cusum-k cfg)))
    (aset dp 1 (double (:cusum-h cfg)))
    (aset dp 2 (double (:cusum-disp-power cfg)))
    (dotimes [slot (count active-idxs)]
      (let [node (nodes (long (nth active-idxs slot)))
            ^doubles disp (:disp node)
            _ (dotimes [c C] (aset drel c (/ (aget disp c) unit)))]
        (if pure?
          (k/update-cusum-pure! (aget ys slot) (:calib-pred node)
                                (:cusum-pos node) (:cusum-neg node)
                                (:regime-strength node) (:regime-flag node)
                                (:obs node) drel ip dp)
          (k/update-cusum! (aget ys slot) (:calib-pred node)
                           (:cusum-pos node) (:cusum-neg node)
                           (:regime-strength node) (:regime-flag node)
                           (:obs node) drel ip dp))))))

(defn- validate-observation!
  [model obs]
  (when-not (map? obs)
    (throw (ex-info "lattice observation must be a map of node id -> double-array" {:obs obs})))
  (let [C (long (:channels (:config model)))
        index (:index model)]
    (doseq [[id arr] obs]
      (when-not (contains? index id)
        (throw (ex-info "unknown lattice node id in observation" {:id id})))
      (when-not (instance? double-array-class arr)
        (throw (ex-info "observation value must be a double-array" {:id id :type (some-> arr type)})))
      (when-not (= C (alength ^doubles arr))
        (throw (ex-info "observation array has wrong channel count"
                        {:id id :length (alength ^doubles arr) :channels C})))
      (dotimes [c C]
        (let [v (aget ^doubles arr c)]
          (when-not (and (>= v 0.0) (< (Math/abs v) Double/POSITIVE_INFINITY) (= v v))
            (throw (ex-info "observation values must be finite and non-negative"
                            {:id id :channel c :value v}))))))))

(defn- raw-p-any
  "Model P(y>0) for mean lam and quasi-Poisson dispersion phi: negative
  binomial P0 when phi > 1, Poisson otherwise."
  ^double [^double lam ^double phi]
  (if (<= lam 0.0)
    0.0
    (let [p (if (> phi (+ 1.0 1e-9))
              (let [r (/ lam (- phi 1.0))]
                (- 1.0 (Math/exp (- (* r (Math/log phi))))))
              (- 1.0 (Math/exp (- lam))))]
      (Math/min 1.0 (Math/max 0.0 p)))))

(defn- edge-bin ^long [edges ^long k ^double p]
  (loop [i 0]
    (if (< i k)
      (if (<= p (double (nth edges i))) i (recur (inc i)))
      (dec k))))

(defn- calibrated-p-any
  "Outcome-calibrated P(y>0) for one node/channel under its online
  exceedance table."
  ^double [node ^long c ^double raw-p cfg ^doubles edges ^doubles sy
           ^doubles sw ^longs st]
  (let [K (alength edges)
        shrink (double (:calib-shrink cfg))
        ^doubles caln (:cal-n node)
        ^doubles calpos (:cal-pos node)
        scale (aget ^doubles (:cal-scale node) c)
        off (* c K)]
    (k/calibrated-p! caln calpos scale off edges shrink K raw-p sy sw st)))

(defn- hist-quantile
  "Quantile `p` of a lazily-decayed residual histogram row: `hist` holds
  unscaled counts, `scale` and `total` their decayed weight and sum."
  ^double [^doubles hist ^long off ^double scale ^double total ^long nb
           ^double elo ^double ehi ^double p]
  (if (<= total 1e-9)
    Double/NaN
    (let [target (* p total)
          width (/ (- ehi elo) (double nb))]
      (loop [j 0 acc 0.0]
        (let [cj (* scale (aget hist (+ off j)))
              acc2 (+ acc cj)]
          (if (or (>= acc2 target) (= j (dec nb)))
            (let [frac (if (> cj 1e-12) (max 0.0 (min 1.0 (/ (- target acc) cj))) 0.0)]
              (+ elo (* (+ j frac) width)))
            (recur (inc j) acc2)))))))

(defn observe!
  "Feed one bin: `obs` maps node id -> double-array of per-channel counts
  (values for channels are normalized or raw, consistently). Nodes absent
  from `obs` saw zero. Predicts, learns by online EM, advances histories and
  refreshes. Returns the model (arrays updated in place).

  Options:
    :unit    positive raw count unit for this bin (default 1.0), used by the
             constant-rate dispersion floor and kappa prior weight.
    :active  collection of node ids to update sparsely. When omitted every
             node is updated (dense mode); when given those nodes, any node in
             `obs` (never silently dropped), and their descendant children are
             predicted and learned, with absent children fed zero observations
             so parent child sums stay fresh and match dense blending. The
             zero observations also count toward :obs for descendants, so
             routing uncertainty for a child reflects its parent-scope
             exposure."
  ([model bin obs] (observe! model bin obs nil))
  ([model ^long bin obs opts]
   (validate-observation! model obs)
   (let [model (ensure-scratch! model)
         cfg (:config model)
         C (long (:channels cfg))
         S (count (:decays cfg))
         sc (* S C)
         nodes (:nodes model)
         index (:index model)
         n (count nodes)
         active-ids (:active opts)
         unit (double (or (:unit opts) 1.0))
         _ (when-not (and (finite? unit) (pos? unit))
             (throw (ex-info "lattice observe :unit must be a positive finite number"
                             {:unit unit})))
         sparse? (some? active-ids)
         scratch (:scratch model)
         struct-gen (long (or (:struct-gen model) 0))
         pure-threshold (long (or (:sparse-pure-threshold cfg) 16))
         active-idxs
         (if sparse?
           (let [^longs seen (:seen-active scratch)
                 ^longs gen-arr (:active-gen scratch)
                 ^longs stack (:stack scratch)
                 ^longs buf (:active-buf scratch)
                 idx (:index model)
                 seed-vec (vec (sort (distinct
                                      (map long
                                           (concat
                                            (keep (fn [id]
                                                    (let [i (idx id)]
                                                      (when-not (some? i)
                                                        (throw (ex-info "unknown active node id" {:id id})))
                                                      i))
                                                  active-ids)
                                            (keep #(idx %) (keys obs)))))))
                 ^objects ccache (:closure-cache scratch)
                 cached (aget ccache 0)]
             (if (and cached (= (:seed cached) seed-vec)
                      (= (:gen cached) struct-gen))
               (:idxs cached)
               (let [gen (inc (aget gen-arr 0))
                     _ (aset gen-arr 0 gen)
                     top0 (loop [xs seed-vec top 0]
                            (if (seq xs)
                              (let [i (long (first xs))]
                                (if (= (aget seen i) gen)
                                  (recur (next xs) top)
                                  (do (aset seen i gen)
                                      (aset stack (long top) i)
                                      (recur (next xs) (inc (long top))))))
                              top))
                     cm (loop [top (long top0) m 0]
                          (if (> top 0)
                            (let [top (dec top)
                                  i (long (aget stack top))
                                  _ (aset buf (long m) i)
                                  ^longs ch (:child-idx (nth nodes i))
                                  nch (alength ch)
                                  top2 (loop [j 0 top top]
                                         (if (< j nch)
                                           (let [ci (long (aget ch j))]
                                             (if (= (aget seen ci) gen)
                                               (recur (inc j) top)
                                               (do (aset seen ci gen)
                                                   (aset stack (long top) ci)
                                                   (recur (inc j) (inc top)))))
                                           top))]
                              (recur top2 (inc (long m))))
                            (long m)))
                     _ (if (<= cm pure-threshold)
                         (k/sort-idxs-by-rank-pure! buf cm (:rank model))
                         (k/sort-idxs-by-rank! buf cm (:rank model)))
                     idxs (vec (for [j (range cm)] (aget buf (long j))))]
                 (aset ccache 0 {:seed seed-vec :gen struct-gen :idxs idxs})
                 idxs)))
           (vec (range n)))
         m (count active-idxs)
         small? (and sparse? (<= m pure-threshold))
         ^objects fcache (:flat-cache scratch)
         ^longs fg (:flat-gen scratch)
         fcached (when sparse? (aget fcache 0))
         flat-hit? (and sparse? fcached
                        (= (:idxs fcached) active-idxs)
                        (= (:gen fcached) struct-gen)
                        (= (:flat-gen fcached) (aget fg 0)))
         model (cond
                 flat-hit? model
                 sparse?
                 (let [model (pack-flats! model active-idxs)]
                   (aset fcache 0 {:idxs active-idxs :gen struct-gen
                                   :flat-gen (aget fg 0)})
                   model)
                 :else (pack-flats! model nil))
         ^longs slot-arr (:slot scratch)
         _ (when sparse?
             (dotimes [s m] (aset slot-arr (long (nth active-idxs s)) (long s))))
         zeros (:zero-c scratch)
         ^objects ys (:ys scratch)
         _ (dotimes [slot m] (aset ys slot zeros))
         _ (if sparse?
             (doseq [[id arr] obs]
               (aset ys (long (aget slot-arr (long (index id)))) arr))
             (doseq [[id arr] obs]
               (aset ys (long (index id)) arr)))
                  rho0 (double (:forget cfg))
         level0 (double (:level-discount cfg))
         w (double (:prior-weight cfg))
         l1 (double (or (get-in model [:config :alpha-l1]) 0.0))
         cusum? (boolean (:cusum-enabled cfg))
         cusum-forget (double (:cusum-forget cfg))
         cusum-level (double (:cusum-level-discount cfg))
         cusum-decay (double (:cusum-decay cfg))
         regime-eps 1.0e-3
         ^doubles rho-c (:rho-c scratch)
         ^doubles level-c (:level-c scratch)
         decays (:decays cfg)
         calib? (boolean (:calib? cfg))
         cal-edges (:calib-edges cfg)
         cal-K (long (count cal-edges))
         rho-cal (double (:calib-forget cfg))
         pnb? (= :posterior-nb (:forecast-mode cfg))
         cov-config? (boolean (:coverage? cfg))
         cov-nb (long (:cov-bins cfg))
         cov-elo (double (:cov-lo cfg))
         cov-ehi (double (:cov-hi cfg))
         cov-rho (double (:cov-forget cfg))
         disp-min (double (:disp-min cfg))
         disp-max (double (:disp-max cfg))
         disp-rate (double (:disp-rate cfg))
         disp-rate-min (double (:disp-rate-min cfg))
         const-disp? (= :constant-rate (:disp-update cfg))
         blend-rb (double (:blend-forget cfg))
         obs-ch-buf (:obs-ch scratch)
         cal-edges-arr (:cal-edges scratch)
         ^longs cd-ip (:cd-ip scratch)
         ^doubles cd-dp (:cd-dp scratch)
         _ (do (aset cd-ip 0 C)
               (aset cd-ip 1 cal-K)
               (aset cd-ip 2 (if calib? 1 0))
               (aset cd-dp 0 rho-cal)
               (aset cd-dp 1 disp-min)
               (aset cd-dp 2 disp-max)
               (aset cd-dp 3 disp-rate)
               (aset cd-dp 4 disp-rate-min)
               (aset cd-dp 5 unit))]
     ;; decay regime strength for bins this node missed while inactive
     (when cusum?
       (doseq [i active-idxs]
         (let [node (nodes (long i))
               ^doubles rs (:regime-strength node)
               ^longs lasts (:regime-last node)]
           (dotimes [c C]
             (let [last (aget lasts c)]
               (when (and (>= last 0) (> bin (inc last)))
                 (aset rs c (* (aget rs c)
                               (Math/pow cusum-decay
                                         (double (- bin (inc last))))))))))))
     ;; predictions before update: :lam from predict-all! feeds learning/history;
     ;; calibration/CUSUM use the projected one-step rates issued by
     ;; predict-rates (same cap and recursive blend as forecast/scoring)
     (if sparse?
       (let [^doubles lamflat (:lam-flat scratch)
             ^doubles calibflat (:calib-flat scratch)
             ^doubles hflat (:h-flat scratch)
             ^doubles ybarflat (:ybar-flat scratch)
             ^longs pi-ip (:pi-ip scratch)
             ^doubles pi-dp (:pi-dp scratch)
             max-growth (double (:max-growth cfg))]
         (aset pi-dp 0 max-growth)
         (aset pi-dp 1 (double (:max-branching cfg)))
         (doseq [i active-idxs]
           (let [i (long i)
                 node (nodes i)
                 ^longs ch (:child-idx node)]
             (aset pi-ip 0 (long (:k node)))
             (aset pi-ip 1 C)
             (aset pi-ip 2 sc)
             (aset pi-ip 3 (long (alength ch)))
             (aset pi-ip 4 i)
             (if small?
               (k/predict-issued-node-pure!
                (:lam-own node) (:lam node) (:lam-ch node) (:chsum node)
                (:calib-pred node) (:mu node) (:alpha node) (:ybar node)
                (:kappa node) (:loss-own node) (:loss-ch node)
                hflat ybarflat lamflat calibflat (:src node) ch pi-ip pi-dp)
               (k/predict-issued-node!
                (:lam-own node) (:lam node) (:lam-ch node) (:chsum node)
                (:calib-pred node) (:mu node) (:alpha node) (:ybar node)
                (:kappa node) (:loss-own node) (:loss-ch node)
                hflat ybarflat lamflat calibflat (:src node) ch pi-ip pi-dp)))))
       (do
         (predict-all! model nil)
         (fill-issued! model (:order model))))
     (when cusum?
       (update-cusum! model active-idxs ys bin small? unit))
     ;; learn each active node from fixed inputs into its own arrays
    (let [^longs ip (:ip scratch)
          ^doubles dp (:dp scratch)
          _ (aset dp 0 rho0)
          _ (aset dp 1 level0)
          _ (aset dp 2 cusum-forget)
          _ (aset dp 3 cusum-level)
          zero-c (:zero-c scratch)
          ^doubles hf (:h-flat scratch)]
      (let [se (loop [slot 0 se 0.0]
                 (if (< slot m)
                   (let [node (nodes (long (nth active-idxs slot)))
                         ^doubles y (aget ys slot)
                         ^doubles own (:lam-own node)
                         ^doubles r (:r node)
                         ^doubles alpha (:alpha node)
                         ^doubles sa (:sa node)
                         ^doubles ta (:ta node)
                         ^longs src (:src node)
                         k (long (:k node))
                         ^doubles smu (:smu node)
                         ^doubles tmu (:tmu node)
                         ^doubles mu (:mu node)
                         ^doubles ybar (:ybar node)
                         ^doubles obs-count (:obs node)
                         rs (or (:regime-strength node) zero-c)]
                     (aset ^longs ip 0 k)
                     (aset ^longs ip 1 C)
                     (aset ^longs ip 2 sc)
                     (if small?
                       (k/learn-pure! y own r alpha sa ta obs-count (:frac node)
                                           rho-c level-c mu smu tmu ybar rs hf src ip dp)
                       (k/learn-node! y own r alpha sa ta obs-count (:frac node)
                                      rho-c level-c mu smu tmu ybar rs hf src ip dp))
                    ;; exceedance calibration + dispersion from pre-update prediction
                    (let [^doubles old-disp (when const-disp? (aclone ^doubles (:disp node)))]
                      (if small?
                        (k/calib-disp-node-pure!
                         y (:calib-pred node) (:disp node)
                         (:frac node) (:cal-n node) (:cal-pos node)
                         (:cal-scale node) cal-edges-arr (:obs node) cd-ip cd-dp)
                        (k/calib-disp-node!
                         y (:calib-pred node) (:disp node)
                         (:frac node) (:cal-n node) (:cal-pos node)
                         (:cal-scale node) cal-edges-arr (:obs node) cd-ip cd-dp))
                      (when const-disp?
                        ;; constant-rate dispersion step: quasi-Poisson dispersion in raw
                        ;; units, constant :disp-rate, floor u
                        (let [^doubles lam (:lam node)
                              ^doubles disp (:disp node)
                              eta disp-rate]
                          (dotimes [c C]
                            (let [yc (aget y c)
                                  l (Math/max 1e-6 (aget lam c))
                                  dev (- yc l)
                                  nv (+ (* (- 1.0 eta) (aget old-disp c))
                                        (* eta (/ (* dev dev) (Math/max unit l))))]
                              (aset disp c (Math/max unit nv)))))))
                    (when cov-config?
                      (let [^doubles hist (:res-hist node)
                            ^doubles scales (:res-scale node)
                            ^doubles totals (:res-total node)
                            ^doubles frac-arr (:frac node)
                            nb cov-nb
                            elo cov-elo
                            ehi cov-ehi
                            rho-res cov-rho
                            ^doubles lam (:calib-pred node)]
                        (dotimes [c C]
                          ;; posterior-nb only consumes residual histograms
                          ;; for fractional channels (used for their calibrated
                          ;; bounds); skip the unused integer-channel work.
                          (when (or (not pnb?) (> (aget frac-arr c) 0.5))
                          (let [yc (aget y c)
                                pred (Math/max 0.0 (aget lam c))
                                e (- (Math/log1p yc) (Math/log1p pred))
                                b (max 0 (min (dec nb)
                                              (int (* nb (/ (- e elo) (- ehi elo))))))
                                off (* (long c) nb)
                                s (* rho-res (aget scales c))
                                s (if (< s 1e-100)
                                    (do
                                      (dotimes [j nb]
                                        (aset hist (+ off j) (* s (aget hist (+ off j)))))
                                      (aset scales c 1.0)
                                      1.0)
                                    (do (aset scales c s) s))]
                            (aset hist (+ off b) (+ (aget hist (+ off b)) (/ 1.0 s)))
                            (aset totals c (+ (* rho-res (aget totals c)) 1.0)))))))
                    ;; bottom-up blend track record (only nodes with children)
                    (let [^longs ch (:child-idx node)
                          nch (alength ch)]
                      (when (pos? nch)
                        (let [^doubles lm-ch (:lam-ch node)
                              ^doubles lo (:loss-own node)
                              ^doubles lc (:loss-ch node)
                              ^doubles kappa (:kappa node)
                              ^doubles sk (:sk node)
                              ^doubles tk (:tk node)
                              rb blend-rb
                              wp w
                              wu (* wp unit)
                              ^doubles obs-ch obs-ch-buf]
                          (dotimes [c C] (aset obs-ch c 0.0))
                          ;; observed child sums feed kappa (not predicted child sums)
                          (dotimes [j nch]
                            (let [child-id (:id (nodes (aget ch j)))
                                  child-y (get obs child-id)]
                              (when child-y
                                (let [^doubles cy child-y]
                                  (dotimes [c C]
                                    (aset obs-ch c (+ (aget obs-ch c) (aget cy c))))))))
                          (dotimes [c C]
                            (let [eo (- (Math/log1p (aget y c)) (Math/log1p (Math/max 0.0 (aget own c))))
                                  ec (- (Math/log1p (aget y c)) (Math/log1p (Math/max 0.0 (aget lm-ch c))))]
                              (aset lo c (+ (* rb (aget lo c)) (* eo eo)))
                              (aset lc c (+ (* rb (aget lc c)) (* ec ec))))
                            (let [rc (aget rho-c c)]
                              (aset sk c (+ (* rc (aget sk c)) (aget y c)))
                              (aset tk c (+ (* rc (aget tk c)) (aget obs-ch c))))
                            (aset kappa c (/ (+ wu (aget sk c))
                                             (+ wu (aget tk c))))))))
                    (let [e (loop [c 0 acc 0.0]
                              (if (< c C)
                                (let [diff (- (Math/log1p (aget y c))
                                              (Math/log1p (Math/max 0.0 (aget own c))))]
                                  (recur (inc c) (+ acc (* diff diff))))
                                acc))]
                      (recur (inc slot) (+ se e))))
                  se))]
       ;; advance histories only after every active node has learned from old ones
       (dotimes [slot m]
         (let [node (nodes (long (nth active-idxs slot)))
               ^doubles y (aget ys slot)
               ^doubles h (:h node)
               ^doubles decays-arr (:decays scratch)]
           (dotimes [s S]
             (let [d (aget decays-arr s)
                   off (* s C)]
               (dotimes [c C]
                 (aset h (+ off c)
                       (+ (* d (aget h (+ off c))) (* (- 1.0 d) (aget y c)))))))))
       ;; keep cached packed histories current for active nodes
       (when sparse?
         (let [^doubles hf (:h-flat scratch)]
           (dotimes [slot m]
             (let [i (long (nth active-idxs slot))
                   node (nodes i)
                   ^doubles h (:h node)
                   off (* i sc)]
               (System/arraycopy h 0 hf off sc)))))
       ;; refresh only active nodes; decay regime strength after using it and
       ;; record this bin so skipped updates decay lazily
       (pack-ybar! model active-idxs)
       (let [^doubles ybarflat (:ybar-flat (:scratch model))]
         (doseq [i active-idxs]
           (let [node (nodes (long i))]
             (if small?
               (k/refresh-pure! (:mu node) (:alpha node) (:smu node) (:tmu node)
                                     (:h node) (:mu-share node) (:sa node) (:ta node)
                                     (:prior node) (:ybar node) ybarflat
                                     (:src node) (long (:k node)) C sc w l1)
               (k/refresh-node! (:mu node) (:alpha node) (:smu node) (:tmu node)
                                (:h node) (:mu-share node) (:sa node) (:ta node)
                                (:prior node) (:ybar node) ybarflat
                                (:src node) (long (:k node)) C sc w l1))
             (when cusum?
               (let [^doubles rs (:regime-strength node)
                     ^longs lasts (:regime-last node)]
                 (dotimes [c C]
                   (let [v (* cusum-decay (aget rs c))]
                     (aset rs c (if (< v regime-eps) 0.0 v))
                     (aset lasts c bin))))))))
       (assoc model
              :bin bin
              :unit unit
              :stats (-> (:stats model)
                         (update :bins inc)
                         (update :se + se)
                         (update :points + (* m C)))))))))

(defn- project-node
  "Projected [mu-copy alpha-copy] for one node: excitation capped at
  max-branching, excess moved into the baseline."
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        k (long (:k node))
        ^longs src (:src node)
        ^doubles alpha (:alpha node)
        ^doubles ybar (:ybar node)
        cap (double (:max-branching cfg))
        mu-c (double-array C)
        alpha-c (double-array alpha)]
    (System/arraycopy ^doubles (:mu node) 0 mu-c 0 C)
    (dotimes [c C]
      (let [total (loop [j 0 acc 0.0]
                    (if (< j k)
                      (let [^doubles sybar (:ybar (nodes (aget src j)))
                            base (+ (* (long c) k sc) (* (long j) sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (recur (inc q)
                                          (+ acc (* (aget alpha (+ base q))
                                                    (aget sybar (mod q C)))))
                                   acc))))
                      acc))
            share (/ total (Math/max 1e-9 (aget ybar c)))]
        (when (> share cap)
          (let [f (/ cap share)
                row (* (long c) k sc)]
            (dotimes [i (* k sc)]
              (aset alpha-c (+ row i) (* f (aget alpha-c (+ row i)))))
            (aset mu-c c (+ (aget mu-c c) (* (- share cap) (aget ybar c))))))))
    [mu-c alpha-c]))

(defn- own-rate-projected
  "Projected own rate of one node for the next bin, from projected [mu alpha]
  and current source histories, clipped at max-growth times its typical rate."
  [model node pair ^long C ^long sc ^double max-growth]
  (let [^doubles mu-c (nth pair 0)
        ^doubles alpha-c (nth pair 1)
        k (long (:k node))
        ^longs src (:src node)
        nodes (:nodes model)
        ^doubles ybar (:ybar node)
        out (double-array C)]
    (dotimes [c C]
      (let [base (* (long c) k sc)
            v (loop [j 0 acc (aget mu-c c)]
                (if (< j k)
                  (let [^doubles sh (:h (nth nodes (aget src j)))
                        off (+ base (* (long j) sc))]
                    (recur (inc j)
                           (loop [q 0 acc acc]
                             (if (< q sc)
                               (recur (inc q) (+ acc (* (aget alpha-c (+ off q)) (aget sh q))))
                               acc))))
                  acc))]
        (aset out c (Math/min (Math/max 0.0 v)
                              (* max-growth (+ 1.0 (aget ybar c)))))))
    out))

(defn- fill-issued!
  "Write projected one-step rates for `idxs` (children-before-parents order,
  including each node's children) into node :calib-pred arrays and
  calib-flat, matching predict-rates without allocating projection copies or
  a result map. Scratch h-flat/ybar-flat must be packed by the caller."
  [model idxs]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        max-growth (double (:max-growth cfg))
        cap (double (:max-branching cfg))
        scratch (:scratch model)
        ^doubles hf (:h-flat scratch)
        ^doubles yf (:ybar-flat scratch)
        ^doubles cf (:calib-flat scratch)]
    (doseq [i idxs]
      (let [i (long i)
            node (nodes i)
            ^longs ch (:child-idx node)]
        (k/fill-issued! (:calib-pred node) (:mu node) (:alpha node) (:ybar node)
                        (:kappa node) (:loss-own node) (:loss-ch node)
                        hf yf cf (:src node) ch (long (alength ch)) i
                        (long (:k node)) C sc max-growth cap))))
  nil)

(defn predict-rates
  "Projected one-step-ahead rates for every node, map id -> double-array,
  blending each parent's own rate with kappa * sum of children's rates by
  recent accuracy (children before parents). With `ids`, only those nodes
  and their child closure are evaluated, so sparse streaming work does not
  scan the whole lattice."
  ([model] (predict-rates model nil))
  ([model ids]
   (let [m (ensure-scratch! model)
         cfg (:config m)
         C (long (:channels cfg))
         sc (* (count (:decays cfg)) C)
         nodes (:nodes m)
         n (count nodes)
         index (:index m)
         max-growth (double (:max-growth cfg))
         max-branching (double (:max-branching cfg))
         scratch (:scratch m)
         wanted (when (some? ids)
                  (loop [xs (seq ids) acc []]
                    (if xs
                      (let [id (first xs)
                            i (or (index id)
                                  (throw (ex-info "predict-rates requested unknown node id"
                                                  {:id id})))]
                        (recur (next xs) (conj acc (long i))))
                      acc)))
         closure
         (if (nil? wanted)
           (:order m)
           (let [^longs seen (:seen-active scratch)
                 ^longs gen-arr (:active-gen scratch)
                 gen (inc (aget gen-arr 0))
                 ^longs stack (:stack scratch)
                 ^longs buf (:active-buf scratch)]
             (aset gen-arr 0 gen)
             (let [top0 (loop [xs (seq wanted) top 0]
                          (if xs
                            (let [i (long (first xs))]
                              (if (= (aget seen i) gen)
                                (recur (next xs) (long top))
                                (do (aset seen i gen)
                                    (aset stack (long top) i)
                                    (recur (next xs) (inc (long top))))))
                            top))]
               (loop [top (long top0) cnt 0]
                 (if (> (long top) 0)
                   (let [top (dec (long top))
                         i (long (aget stack top))
                         _ (aset buf (long cnt) i)
                         ^longs ch (:child-idx (nodes i))
                         nch (alength ch)
                         top2 (loop [j 0 top top]
                                (if (< j nch)
                                  (let [ci (long (aget ch j))]
                                    (if (= (aget seen ci) gen)
                                      (recur (inc j) (long top))
                                      (do (aset seen ci gen)
                                          (aset stack (long top) ci)
                                          (recur (inc j) (inc (long top))))))
                                  top))]
                     (recur (long top2) (inc (long cnt))))
                   (do
                     (k/sort-idxs-by-rank! buf (long cnt) (:rank m))
                     (loop [j 0 acc []]
                       (if (< j cnt)
                         (recur (inc j) (conj acc (aget buf (long j))))
                         acc))))))))
         m (if (nil? wanted)
             (pack-flats! m nil)
             (pack-flats! m closure))
         scratch (:scratch m)
         ^doubles ratesflat (:rates-flat scratch)
         ^doubles hf (:h-flat scratch)
         ^doubles yf (:ybar-flat scratch)]
     (loop [xs (seq closure)]
       (when xs
         (let [i (long (first xs))
               node (nodes i)
               ^longs ch (:child-idx node)]
           (k/rate-node! ratesflat hf yf (:alpha node) (:mu node) (:ybar node)
                         (:kappa node) (:loss-own node) (:loss-ch node)
                         (:src node) ch (long (alength ch)) i
                         (long (:k node)) C sc max-growth max-branching)
           (recur (next xs)))))
     (if (nil? wanted)
       (loop [i 0 acc (transient {})]
         (if (< i n)
           (let [a (double-array C)]
             (System/arraycopy ratesflat (* i C) a 0 C)
             (recur (inc i) (assoc! acc (:id (nodes i)) a)))
           (persistent! acc)))
       (loop [xs (seq wanted) acc (transient {})]
         (if xs
           (let [i (long (first xs))
                 a (double-array C)]
             (System/arraycopy ratesflat (* i C) a 0 C)
             (recur (next xs) (assoc! acc (:id (nodes i)) a)))
           (persistent! acc)))))))

(defn emergent-features
  "Features that exist only at a parent (nodes with children), computed from
  the children's current projected rates: per channel :child-sum, :dispersion
  (std across children), :breadth (fraction of children above their own
  typical rate) and :disagreement (dispersion / mean). Returns a map node id ->
  {:child-sum double-array :dispersion .. :breadth .. :disagreement ..} for
  nodes that have children. With `ids`, only computes those parent nodes."
  ([model] (emergent-features model nil))
  ([model ids]
   (let [cfg (:config model)
         C (long (:channels cfg))
         nodes0 (:nodes model)
         index (:index model)
         nodes (if (some? ids)
                 (let [wanted (set ids)
                       idxs (loop [xs wanted acc []]
                              (if (seq xs)
                                (let [id (first xs)
                                      i (get index id)]
                                  (when-not (some? i)
                                    (throw (ex-info "emergent-features requested unknown node ids"
                                                    {:requested (vec wanted)})))
                                  (recur (next xs) (conj acc (long i))))
                                acc))]
                   (mapv (fn [^long i] (nodes0 i)) (sort idxs)))
                 nodes0)
         needed-ids (if (some? ids)
                      (let [extra (loop [ns nodes acc []]
                                    (if (seq ns)
                                      (let [^longs ch (:child-idx (first ns))
                                            nch (alength ch)
                                            acc (loop [j 0 acc acc]
                                                  (if (< j nch)
                                                    (recur (inc j)
                                                           (conj acc (:id (nodes0 (aget ch j)))))
                                                    acc))]
                                        (recur (next ns) acc))
                                      acc))]
                        (vec (distinct (concat ids extra))))
                      nil)
         rates (predict-rates model needed-ids)]
     (into {}
           (for [node nodes
                 :let [^longs ch (:child-idx node)]
                 :when (pos? (alength ch))]
            (let [nch (alength ch)
                  child-rates (object-array nch)
                  child-ybars (object-array nch)]
              (dotimes [j nch]
                (let [cnode (nodes0 (aget ch j))]
                  (aset child-rates j ^doubles (get rates (:id cnode)))
                  (aset child-ybars j ^doubles (:ybar cnode))))
              (let [sums (double-array C) disp (double-array C)
                    breadth (double-array C) disagree (double-array C)]
                (dotimes [c C]
                  (let [mean (/ (loop [j 0 s 0.0]
                                  (if (< j nch)
                                    (recur (inc j)
                                           (+ s (aget ^doubles (aget child-rates j) c)))
                                    s))
                                (double nch))
                        var (loop [j 0 s 0.0]
                              (if (< j nch)
                                (let [d (- (aget ^doubles (aget child-rates j) c) mean)]
                                  (recur (inc j) (+ s (* d d))))
                                (/ s (double nch))))
                        above (loop [j 0 cnt 0]
                                (if (< j nch)
                                  (let [r (aget ^doubles (aget child-rates j) c)
                                        yb (aget ^doubles (aget child-ybars j) c)]
                                    (recur (inc j) (if (> r yb) (inc cnt) cnt)))
                                  cnt))
                        sd (Math/sqrt (Math/max 0.0 var))]
                    (aset sums c (* mean (double nch)))
                    (aset disp c sd)
                    (aset breadth c (/ (double above) (double nch)))
                    (aset disagree c (/ sd (Math/max 1e-9 mean)))))
                [(:id node) {:child-sum sums :dispersion disp :breadth breadth :disagreement disagree}])))))))

(defn node
  "The node map for `id`."
  [model id]
  (get (:nodes model) ((:index model) id)))

(defn- add-parent-source
  "Return `node` with a new :parent source id appended, preserving old
  sufficient statistics and re-normalizing priors for the new source count."
  [model node parent-id]
  (if (some #{parent-id} (:sources node))
    node
    (let [cfg (:config model)
          C (long (:channels cfg))
          S (count (:decays cfg))
          sc (* S C)
          k0 (long (:k node))
          k1 (inc k0)
          old-row (* k0 sc)
          new-row (* k1 sc)
          ^doubles old-alpha (:alpha node)
          ^doubles old-sa (:sa node)
          ^doubles old-ta (:ta node)
          new-alpha (double-array (* C k1 sc))
          new-sa (double-array (* C k1 sc))
          new-prior (double-array (* C k1 sc))
          new-ta (double-array (* C k1 sc))
          ^longs old-src (:src node)
          new-src (long-array k1)]
      (dotimes [c C]
        (System/arraycopy old-alpha (+ (* c old-row)) new-alpha (+ (* c new-row)) old-row)
        (System/arraycopy old-sa (+ (* c old-row)) new-sa (+ (* c new-row)) old-row)
        (System/arraycopy old-ta (+ (* c old-row)) new-ta (+ (* c new-row)) old-row))
      (System/arraycopy old-src 0 new-src 0 (alength old-src))
      (aset new-src k0 (long (get (:index model) parent-id)))
      (let [node' (assoc node
                         :k k1
                         :src new-src
                         :sources (conj (vec (:sources node)) parent-id)
                         :kinds (conj (vec (:kinds node)) :parent)
                         :alpha new-alpha
                         :sa new-sa
                         :prior new-prior
                         :ta new-ta)]
        (fill-prior! node' cfg (:pool model) C S sc)
        node'))))

(defn- id-present? [ids id]
  (loop [i 0 n (count ids)]
    (if (< i n)
      (if (= (nth ids i) id) true (recur (inc i) n))
      false)))

(defn link-child!
  "Declare a parent -> child link in the lattice, adding both the parent's
  child entry and (if missing) the parent as a :parent source of the child.
  Idempotent: an already-linked pair returns the model unchanged without
  rebuilding the topological order. Expands the child's arrays so learned
  weights for old sources survive. Returns the updated model."
  [model parent-id child-id]
  (let [pidx (get (:index model) parent-id)
        cidx (get (:index model) child-id)]
    (when (or (nil? pidx) (nil? cidx))
      (throw (ex-info "link-child! requires existing nodes"
                      {:parent parent-id :child child-id})))
    (when (= pidx cidx)
      (throw (ex-info "a node cannot be its own child" {:id parent-id})))
    (let [nodes (:nodes model)
          pnode (nth nodes pidx)
          cnode (nth nodes cidx)]
      (if (and (id-present? (:parents cnode) parent-id)
               (id-present? (:children pnode) child-id))
        model
        (let [cnode' (if (id-present? (:parents cnode) parent-id)
                       cnode
                       (-> (add-parent-source model cnode parent-id)
                           (update :parents (fn [ps] (conj (vec ps) parent-id)))))
              pnode' (if (id-present? (:children pnode) child-id)
                       pnode
                       (let [kids (conj (vec (:children pnode)) child-id)]
                         (assoc pnode
                                :children kids
                                :child-idx (long-array (keep #(get (:index model) %) kids)))))
              nodes' (mapv (fn [i nd]
                             (cond
                               (= i pidx) pnode'
                               (= i cidx) cnode'
                               :else nd))
                           (range) nodes)
              model' (-> (apply-order model nodes')
                         (update :struct-gen (fnil inc 0)))]
          (refresh-node! model' cnode')
          model')))))

(defn source-weight
  "Total learned excitation from `source-id` to node `id` on channel pair
  (target-c, source-c), summed over time scales. For inspecting the learned
  interaction graph."
  ^double [model id source-id ^long target-c ^long source-c]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        node (get (:nodes model) ((:index model) id))
        j (.indexOf ^java.util.List (vec (:sources node)) source-id)]
    (if (neg? j)
      0.0
      (let [k (long (:k node))
            ^doubles alpha (:alpha node)]
        (loop [s 0 acc 0.0]
          (if (< s S)
            (recur (inc s)
                   (+ acc (aget alpha (+ (* (long target-c) k sc) (* (long j) sc) (* (long s) C) source-c))))
            acc))))))

(defn regime-flag
  "Last CUSUM alarm bin for node `id` channel `c`, or -1 when none/disabled."
  ^long [model id ^long c]
  (let [nd (get (:nodes model) ((:index model) id))]
    (if-let [flags (:regime-flag nd)]
      (aget ^longs flags c)
      -1)))

(defn regime-strength
  "Current decaying regime adaptation strength for node `id` channel `c`
  in [0,1], or 0.0 when disabled/not adapting."
  ^double [model id ^long c]
  (let [nd (get (:nodes model) ((:index model) id))]
    (if-let [rs (:regime-strength nd)]
      (aget ^doubles rs c)
      0.0)))

(defn regime-active?
  "True when node `id` channel `c` has been observed in a regime window and
  its adaptation strength is still positive."
  [model id ^long c]
  (> (regime-strength model id c) 0.0))

(defn- forecast-one-step
  "One-step Monte Carlo forecast per node: map id -> {:mean [C means]
  :p-any [C P(count>0)] :lo [..] :hi [..]}. The predictive distribution uses
  each node/channel's online quasi-Poisson dispersion learned from outcomes
  against the pre-update point prediction. Integer-valued channels draw
  discrete counts (negative binomial for dispersion > 1, dispersion-scaled
  Poisson with stochastic rounding for dispersion <= 1); channels that have
  observed fractional values draw zero-inflated Gamma with an online
  exceedance calibration table learned from outcomes. With :coverage? true
  (default) :lo/:hi are calibrated 10/90 bounds from the node/channel's
  learned outcome log-residual quantiles around the issued point rate (from
  predict-rates, matching calibration in observe!); with
  :coverage? false they are the sample 10/90 quantiles. Calibration only
  reads realized outcomes and the point prediction, never prior forecast
  samples or intervals. With :samples? true each node map also has :samples,
  a vector of C double arrays of length :sims in draw order (the same draws
  used for the summary); the default false keeps the output unchanged."
  ([model] (forecast-one-step model {}))
  ([model {:keys [sims seed nodes samples?] :or {sims 200 seed 1}}]
   (when-not (and (integral? sims) (pos? (long sims)))
     (throw (ex-info "forecast :sims must be a positive integer" {:sims sims})))
   (let [model (ensure-scratch! model)
         scratch (:scratch model)
         cfg (:config model)
         C (long (:channels cfg))
         cal-edges (:cal-edges scratch)
         pav-y (:pav-y scratch)
         pav-w (:pav-w scratch)
         pav-t (:pav-t scratch)
         forecast-nodes
         (if (some? nodes)
           (let [wanted (set nodes)
                 index (:index model)
                 all-nodes (:nodes model)
                 idxs (loop [xs wanted acc []]
                        (if (seq xs)
                          (let [id (first xs)
                                i (get index id)]
                            (when-not (some? i)
                              (throw (ex-info "forecast requested unknown node ids"
                                              {:requested (vec wanted)})))
                            (recur (next xs) (conj acc (long i))))
                          acc))]
             (mapv (fn [^long i] (all-nodes i)) (sort idxs)))
           (:nodes model))
         rates (if (some? nodes)
                 (predict-rates model (mapv :id forecast-nodes))
                 (predict-rates model))
         g (m/rng seed)
         sims (long sims)
         u (double (or (:unit model) 1.0))
         dmin (double (:disp-min cfg))
         dmax (double (:disp-max cfg))
         cov? (boolean (:coverage? cfg))
         cov-nb (long (:cov-bins cfg))
         cov-elo (double (:cov-lo cfg))
         cov-ehi (double (:cov-hi cfg))
         cov-qlo (double (:cov-qlo cfg))
         cov-qhi (double (:cov-qhi cfg))
         cov-cmin (double (:cov-min cfg))
         qbuf (double-array 2)
         sample-buf (when-not samples? (double-array sims))]
     (persistent!
      (reduce
       (fn [acc node]
         (let [id (:id node)
               ^doubles lam (get rates id)
               ^doubles frac (:frac node)
               ^doubles disp (:disp node)
               ^doubles hist (:res-hist node)
               ^doubles scales (:res-scale node)
               ^doubles totals (:res-total node)
               samples (when samples? (object-array C))
               means (double-array C)
               p-any (double-array C)
               lo (double-array C)
               hi (double-array C)]
           (dotimes [c C]
             (let [lam-c (Math/max 0.0 (aget lam c))
                   phi (Math/min dmax (Math/max dmin (/ (aget disp c) u)))
                   integer? (< (aget frac c) 0.5)
                   q (if (and (not integer?) (:calib? cfg))
                       (calibrated-p-any node c (raw-p-any lam-c phi) cfg
                                         cal-edges pav-y pav-w pav-t)
                       (if (not integer?) (raw-p-any lam-c phi) 0.0))
                   q (Math/min 0.999999 (Math/max 1e-6 q))
                   arr (if samples? (double-array sims) sample-buf)
                   [mode mean-p shape scale]
                   (if integer?
                     [(if (> phi (+ 1.0 1e-9)) 0 1) 0.0 0.0 0.0]
                     (if (<= lam-c 0.0)
                       [2 0.0 0.0 0.0]
                       (let [mean-p (/ lam-c q)
                             var-p (- (/ (* phi lam-c) q)
                                      (* lam-c lam-c (/ (- 1.0 q) (* q q))))
                             var-p (Math/max (* 1e-8 mean-p mean-p) var-p)]
                         (if (< var-p (* 1e-12 mean-p mean-p))
                           [3 mean-p 0.0 0.0]
                           [2 mean-p
                            (/ (* mean-p mean-p) var-p)
                            (/ var-p mean-p)]))))]
               (k/draw-samples! g arr sims mode lam-c phi q mean-p shape scale)
               (when samples? (aset samples c arr))
               (let [s (loop [k 0 acc 0.0]
                         (if (< k sims) (recur (inc k) (+ acc (aget arr k))) acc))
                     any (loop [k 0 cnt 0]
                           (if (< k sims) (recur (inc k) (if (pos? (aget arr k)) (inc cnt) cnt)) cnt))
                     off (* (long c) cov-nb)
                     sc (aget scales c)
                     tot (aget totals c)]
                 (aset means c (/ s (double sims)))
                 (aset p-any c (/ (double any) (double sims)))
                 (if (and cov? (>= tot cov-cmin))
                   (do
                     (k/hist-bounds! hist off sc tot cov-nb cov-elo cov-ehi cov-qlo cov-qhi qbuf)
                     (let [qlo (aget qbuf 0)
                           qhi (aget qbuf 1)
                           l (Math/max 0.0 (Math/expm1 (+ (Math/log1p lam-c) qlo)))
                           h (Math/max 0.0 (Math/expm1 (+ (Math/log1p lam-c) qhi)))]
                       (aset lo c (Math/min l h))
                       (aset hi c (Math/max l h))))
                   (let [sorted (java.util.Arrays/copyOf arr (int sims))]
                     (java.util.Arrays/sort sorted)
                     (aset lo c (aget sorted (quot sims 10)))
                     (aset hi c (aget sorted (quot (* 9 sims) 10))))))))
           (assoc! acc id
                   (cond-> {:mean means :p-any p-any :lo lo :hi hi}
                     samples? (assoc :samples (vec (map #(aget samples %) (range C))))))))
       (transient {}) forecast-nodes)))))


;; --- multi-step hierarchical forecast (Stage 2 D1) -------------------------------------------

(defn- forecast-select-nodes
  [model nodes]
  (if (some? nodes)
    (let [wanted (set nodes)
          index (:index model)
          all-nodes (:nodes model)
          idxs (loop [xs wanted acc []]
                 (if (seq xs)
                   (let [id (first xs)
                         i (get index id)]
                     (when-not (some? i)
                       (throw (ex-info "forecast requested unknown node ids"
                                       {:requested (vec wanted)})))
                     (recur (next xs) (conj acc (long i))))
                   acc))]
      (mapv (fn [^long i] (all-nodes i)) (sort idxs)))
    (:nodes model)))

(defn- forecast-needed-order
  "Node indices in children-before-parents order needed to simulate
  `forecast-nodes` including their descendant closures and all source
  dependencies (self, parents, neighbors), transitively."
  [model forecast-nodes]
  (let [nodes (:nodes model)
        index (:index model)
        seeds (mapv (fn [node] (long (index (:id node)))) forecast-nodes)
        needed (loop [stack seeds acc #{}]
                 (if (seq stack)
                   (let [i (long (peek stack))
                         st (pop stack)]
                     (if (contains? acc i)
                       (recur st acc)
                       (let [node (nth nodes i)
                             acc (conj acc i)
                             ^longs ch (:child-idx node)
                             ^longs src (:src node)
                             st (loop [j 0 st st]
                                  (if (< j (alength ch))
                                    (recur (inc j) (conj st (long (aget ch j))))
                                    st))
                             st (loop [j 0 st st]
                                  (if (< j (alength src))
                                    (recur (inc j) (conj st (long (aget src j))))
                                    st))]
                         (recur st acc))))
                   acc))]
    (filterv #(contains? needed (long %)) (:order model))))

(defn- sim-node-rate!
  "Projected one-step rate for node `idx` under simulated histories `hs`
  into `rates[idx]`, matching predict-rates projection and bottom-up blend."
  [model idx ^objects hs ^objects rates ^long C ^long sc
   ^double max-growth ^double max-branching]
  (let [nodes (:nodes model)
        node (nth nodes idx)
        ^doubles own-out (aget rates idx)
        k (long (:k node))
        ^longs src (:src node)
        ^doubles alpha (:alpha node)
        ^doubles mu (:mu node)
        ^doubles ybar (:ybar node)
        ^longs ch (:child-idx node)
        nch (alength ch)]
    (dotimes [c C]
      (let [total (loop [j 0 acc 0.0]
                    (if (< j k)
                      (let [^doubles sybar (:ybar (nth nodes (aget src j)))
                            base (+ (* (long c) k sc) (* (long j) sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (recur (inc q)
                                          (+ acc (* (aget alpha (+ base q))
                                                    (aget sybar (mod q C)))))
                                   acc))))
                      acc))
            share (/ total (Math/max 1e-9 (aget ybar c)))
            over? (> share max-branching)
            f (if over? (/ max-branching share) 1.0)
            mu-c (if over?
                   (+ (aget mu c) (* (- share max-branching) (aget ybar c)))
                   (aget mu c))
            own0 (loop [j 0 acc mu-c]
                   (if (< j k)
                     (let [^doubles sh (aget hs (aget src j))
                           off (+ (* (long c) k sc) (* (long j) sc))]
                       (recur (inc j)
                              (loop [q 0 acc acc]
                                (if (< q sc)
                                  (recur (inc q)
                                         (+ acc (* (* f (aget alpha (+ off q)))
                                                   (aget sh q))))
                                  acc))))
                     acc))
            growth-cap (* max-growth (+ 1.0 (aget ybar c)))
            own (Math/min (Math/max 0.0 own0) growth-cap)]
        (aset own-out c
              (if (zero? nch)
                own
                (let [cs (loop [j 0 acc 0.0]
                           (if (< j nch)
                             (let [^doubles cr (aget rates (aget ch j))]
                               (recur (inc j) (+ acc (aget cr c))))
                             acc))
                      ^doubles lo (:loss-own node)
                      ^doubles lc (:loss-ch node)
                      ^doubles kp (:kappa node)
                      l1 (aget lo c)
                      l2 (aget lc c)
                      widx (/ l2 (+ l1 l2 1e-12))
                      b (* (aget kp c) cs)
                      v (+ (* widx own) (* (- 1.0 widx) b))]
                  (Math/min (Math/max 0.0 v) growth-cap))))))))

(defn- draw-sim-count
  "One simulated count for node/channel at effective `rate` `lam-c`; the
  stored unit-scaled dispersion is divided by `u` before clamping."
  ^double [model node ^long c ^double lam-c g ^doubles edges ^doubles sy
           ^doubles sw ^longs st ^double u]
  (let [cfg (:config model)
        ^doubles disp (:disp node)
        dmin (double (:disp-min cfg))
        dmax (double (:disp-max cfg))
        phi (Math/min dmax (Math/max dmin (/ (aget disp c) u)))
        integer? (< (aget ^doubles (:frac node) c) 0.5)
        lam-c (Math/max 0.0 lam-c)
        raw-p (raw-p-any lam-c phi)
        q (if (and (not integer?) (:calib? cfg))
            (calibrated-p-any node c raw-p cfg edges sy sw st)
            raw-p)
        q (Math/min 0.999999 (Math/max 1e-6 q))]
    (if integer?
      (if (> phi (+ 1.0 1e-9))
        (m/neg-binomial! g lam-c phi)
        (if (<= lam-c 0.0)
          0.0
          (let [base (double (m/poisson! g lam-c))
                sc (Math/sqrt phi)
                v (Math/max 0.0 (+ lam-c (* sc (- base lam-c))))
                fl (Math/floor v)
                fr (- v fl)]
            (if (> (m/next-double! g) fr) fl (inc fl)))))
      (let [u (m/next-double! g)]
        (if (> u q)
          0.0
          (if (<= lam-c 0.0)
            0.0
            (let [mean-p (/ lam-c q)
                  var-p (- (/ (* phi lam-c) q)
                           (* lam-c lam-c (/ (- 1.0 q) (* q q))))
                  var-p (Math/max (* 1e-8 mean-p mean-p) var-p)]
              (if (< var-p (* 1e-12 mean-p mean-p))
                mean-p
                (let [shape (/ (* mean-p mean-p) var-p)
                      scale (/ var-p mean-p)]
                  (Math/max 0.0 (m/gamma! g shape scale)))))))))))

(defn- forecast-multistep
  [model {:keys [sims seed samples? horizon paths? shock level-noise]
          requested-nodes :nodes
          :or {sims 200 seed 1 horizon 1}}]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        index (:index model)
        n (count nodes)
        forecast-nodes (forecast-select-nodes model requested-nodes)
        order (forecast-needed-order model forecast-nodes)
        sims (long sims)
        horizon (long horizon)
        _ (when (and (some? shock) (not (map? shock)))
            (throw (ex-info "forecast :shock must be a map" {:shock shock})))
        shock-map (merge (:shock cfg {:sd 0.0 :volume 20.0})
                         (when (some? shock) shock))
        shock-sd-base (double (or (:sd shock-map) 0.0))
        shock-volume (double (or (:volume shock-map) 20.0))
        level-noise (double (if (some? level-noise) level-noise (:level-noise cfg)))
        _ (when-not (map? shock-map)
            (throw (ex-info "forecast :shock must be a map" {:shock shock})))
        _ (when-not (and (finite? shock-sd-base) (>= shock-sd-base 0.0))
            (throw (ex-info "forecast :shock :sd must be non-negative" {:shock shock-map})))
        _ (when-not (and (finite? shock-volume) (pos? shock-volume))
            (throw (ex-info "forecast :shock :volume must be positive" {:shock shock-map})))
        _ (when-not (and (finite? level-noise) (>= level-noise 0.0))
            (throw (ex-info "forecast :level-noise must be non-negative" {:level-noise level-noise})))
        max-growth (double (:max-growth cfg))
        max-branching (double (:max-branching cfg))
        u (double (or (:unit model) 1.0))
        decays (:decays cfg)
        output-ids (set (map :id forecast-nodes))
        output-idxs (filterv (fn [idx] (contains? output-ids (:id (nth nodes idx)))) order)
        fast? (and (zero? shock-sd-base) (zero? level-noise))
        K (count (:calib-edges cfg))
        dmin (double (:disp-min cfg))
        dmax (double (:disp-max cfg))
        shrink (double (:calib-shrink cfg))
        order-arr (when fast? (long-array order))
        edges (double-array (map double (:calib-edges cfg)))
        dispflat (when fast? (double-array (* n C)))
        fracflat (when fast? (double-array (* n C)))
        calscale (when fast? (double-array (* n C)))
        calnflat (when fast? (double-array (* n C K)))
        calposflat (when fast? (double-array (* n C K)))
        _ (when fast?
            (doseq [idx order]
              (let [i (long idx)
                    node (nodes i)
                    b (* i C)
                    kb (* b K)]
                (let [^doubles dsrc (:disp node)]
                  (dotimes [c C] (aset dispflat (+ b c) (/ (aget dsrc c) u))))
                (System/arraycopy ^doubles (:frac node) 0 fracflat b C)
                (System/arraycopy ^doubles (:cal-scale node) 0 calscale b C)
                (System/arraycopy ^doubles (:cal-n node) 0 calnflat kb (* C K))
                (System/arraycopy ^doubles (:cal-pos node) 0 calposflat kb (* C K)))))
        ip (when fast? (long-array [C K (count order) (if (:calib? cfg) 1 0)]))
        dpar (when fast? (double-array [shrink dmin dmax]))
        sy (double-array K)
        sw (double-array K)
        st (long-array K)
        m (-> model ensure-scratch! (pack-flats! order))
        scratch (:scratch m)
        ^doubles base-hf (:h-flat scratch)
        ^doubles ybarflat (:ybar-flat scratch)
        ^doubles ratesflat (:rates-flat scratch)
        sim-hf (double-array (alength base-hf))
        yflat (when fast? (double-array (* n C)))
        norder (count order)
        total-alpha (if fast?
                      (long (reduce + 0 (for [idx order]
                                          (* C (long (:k (nodes (long idx)))) sc))))
                      0)
        total-src (if fast?
                    (long (reduce + 0 (for [idx order] (long (:k (nodes (long idx)))))))
                    0)
        total-ch (if fast?
                   (long (reduce + 0 (for [idx order]
                                       (alength ^longs (:child-idx (nodes (long idx)))))))
                   0)
        muflat (when fast? (double-array (* n C)))
        kappaflat (when fast? (double-array (* n C)))
        loflat (when fast? (double-array (* n C)))
        lcflat (when fast? (double-array (* n C)))
        alphaflat (when fast? (double-array total-alpha))
        alphaoff (when fast? (long-array n))
        srcflat (when fast? (long-array total-src))
        srcoff (when fast? (long-array n))
        srccnt (when fast? (long-array n))
        chflat (when fast? (long-array total-ch))
        choff (when fast? (long-array n))
        chcnt (when fast? (long-array n))
        rate-ip (when fast? (long-array [C sc norder]))
        rate-dpar (when fast? (double-array [max-growth max-branching]))
        mueff (when fast? (double-array (* n C)))
        gcap (when fast? (double-array (* n C)))
        widxflat (when fast? (double-array (* n C)))
        omwflat (when fast? (double-array (* n C)))
        effalpha (when fast? (double-array total-alpha))
        _ (when fast?
            (let [aoff (volatile! 0) soff (volatile! 0) coff (volatile! 0)]
              (doseq [idx order]
                (let [i (long idx)
                      node (nodes i)
                      b (* i C)
                      k (long (:k node))
                      ^longs src (:src node)
                      ^longs ch (:child-idx node)
                      ^doubles alpha (:alpha node)
                      alen (* C k sc)
                      so (long @soff)
                      co (long @coff)
                      ao (long @aoff)
                      nch (alength ch)]
                  (System/arraycopy ^doubles (:mu node) 0 muflat b C)
                  (System/arraycopy ^doubles (:kappa node) 0 kappaflat b C)
                  (System/arraycopy ^doubles (:loss-own node) 0 loflat b C)
                  (System/arraycopy ^doubles (:loss-ch node) 0 lcflat b C)
                  (aset ^longs alphaoff i ao)
                  (System/arraycopy alpha 0 alphaflat ao alen)
                  (aset ^longs srcoff i so)
                  (aset ^longs srccnt i k)
                  (System/arraycopy src 0 srcflat so k)
                  (aset ^longs choff i co)
                  (aset ^longs chcnt i nch)
                  (System/arraycopy ch 0 chflat co nch)
                  (vreset! aoff (+ ao alen))
                  (vreset! soff (+ so k))
                  (vreset! coff (+ co nch))))))
        _ (when fast?
            (k/rate-step-precompute! ybarflat muflat loflat lcflat
                                     alphaflat alphaoff srcflat srcoff srccnt
                                     order-arr norder rate-ip rate-dpar
                                     mueff gcap widxflat omwflat effalpha))
        hip (when fast? (long-array [S C sc]))
        decays-arr (when fast? (double-array (map double decays)))
        totflat (when fast? (double-array (* (count output-idxs) C sims)))
        outidxs-arr (when fast? (long-array output-idxs))
        outslots-arr (when fast? (long-array (range (count output-idxs))))
        ys (when-not fast? (object-array n))
        shocks (when-not fast? (object-array n))
        levels (when-not fast? (object-array n))
        totals (object-array n)
        paths (when paths? (object-array n))
        _ (when-not fast?
            (doseq [idx order]
              (aset ys idx (double-array C))
              (aset shocks idx (double-array C))
              (aset levels idx (double-array C))))
        _ (doseq [idx output-idxs]
            (let [tot (object-array C)]
              (dotimes [c C] (aset tot c (double-array sims)))
              (aset totals idx tot))
            (when paths?
              (let [pp (object-array C)]
                (dotimes [c C] (aset pp c (double-array (* sims horizon))))
                (aset paths idx pp))))
        g (m/rng seed)
        step (/ level-noise (Math/sqrt 52.0))]
    (dotimes [s sims]
      (System/arraycopy base-hf 0 sim-hf 0 (alength base-hf))
      (when-not fast?
        (doseq [idx order]
          (let [node (nth nodes idx)
                ^doubles lv (aget levels idx)
                ^doubles sh (aget shocks idx)
                ^doubles yb (:ybar node)]
            (dotimes [c C] (aset lv c 0.0))
            (if (pos? shock-sd-base)
              (dotimes [c C]
                (let [sd (* shock-sd-base
                            (Math/sqrt (/ shock-volume
                                          (+ shock-volume (Math/max 0.0 (aget yb c))))))]
                  (aset sh c (Math/exp (- (* sd (m/normal! g)) (* 0.5 sd sd))))))
              (dotimes [c C] (aset sh c 1.0))))))
      (dotimes [t horizon]
        (when (pos? level-noise)
          (doseq [idx order]
            (let [^doubles lv (aget levels idx)]
              (dotimes [c C] (aset lv c (+ (aget lv c) (* step (m/normal! g))))))))
        (if fast?
          (k/rate-step-pre! ratesflat sim-hf mueff gcap kappaflat widxflat
                            omwflat effalpha alphaoff srcflat srcoff srccnt
                            chflat choff chcnt order-arr rate-ip)
          (doseq [idx order]
            (let [i (long idx)
                  node (nodes i)
                  ^longs ch (:child-idx node)]
              (k/rate-node! ratesflat sim-hf ybarflat (:alpha node) (:mu node)
                            (:ybar node) (:kappa node) (:loss-own node)
                            (:loss-ch node) (:src node) ch (long (alength ch))
                            i (long (:k node)) C sc max-growth max-branching))))
        (if fast?
          (k/draw-step-fast! g ratesflat yflat order-arr (long (count order))
                             ip dpar dispflat fracflat calnflat calposflat
                             calscale edges sy sw st)
          (let [half-var (* 0.5 step step (double (inc t)))]
            (doseq [idx order]
              (let [node (nth nodes idx)
                    i (long idx)
                    ^doubles y (aget ys idx)
                    ^doubles sh (aget shocks idx)
                    ^doubles lv (aget levels idx)]
                (dotimes [c C]
                  (let [lf (if (pos? level-noise)
                             (Math/exp (- (aget lv c) half-var))
                             1.0)
                        eff (* (aget ratesflat (+ (* i C) c)) (aget sh c) lf)]
                    (aset y c (draw-sim-count m node c eff g edges sy sw st u))))))))
        (if fast?
          (k/history-step-batch! sim-hf yflat order-arr norder hip decays-arr)
          (doseq [idx order]
            (let [^doubles y (aget ys idx)
                  hb (* (long idx) sc)]
              (dotimes [sidx S]
                (let [d (double (nth decays sidx))
                      off (* sidx C)]
                  (dotimes [c C]
                    (let [hi (+ hb off c)]
                      (aset sim-hf hi
                            (+ (* d (aget sim-hf hi)) (* (- 1.0 d) (aget y c)))))))))))
        (if fast?
          (do
            (k/accumulate-totals! yflat totflat outidxs-arr outslots-arr
                                  (long (count output-idxs)) s C sims)
            (when paths?
              (doseq [idx output-idxs]
                (let [i (long idx)
                      yb (* i C)
                      ^objects pp (aget paths idx)]
                  (dotimes [c C]
                    (let [^doubles pa (aget pp c)]
                      (aset pa (+ (* s horizon) t) (aget yflat (+ yb c)))))))))
          (doseq [idx output-idxs]
            (let [^doubles y (aget ys idx)
                  ^objects tot (aget totals idx)
                  ^objects pp (when paths? (aget paths idx))]
              (dotimes [c C]
                (let [^doubles ta (aget tot c)]
                  (aset ta s (+ (aget ta s) (aget y c))))
                (when pp
                  (let [^doubles pa (aget pp c)]
                    (aset pa (+ (* s horizon) t) (aget y c))))))))))
    (when fast?
      (dotimes [oi (count output-idxs)]
        (let [idx (long (nth output-idxs oi))
              ^objects tot (aget totals idx)]
          (dotimes [c C]
            (let [^doubles ta (aget tot c)
                  base (+ (* oi C sims) (* c sims))]
              (System/arraycopy totflat base ta 0 sims))))))
    (into {}
          (for [node forecast-nodes]
            (let [idx (long (index (:id node)))
                  ^objects tot (aget totals idx)
                  ^objects pp (when paths? (aget paths idx))
                  means (double-array C)
                  p-any (double-array C)
                  lo (double-array C)
                  hi (double-array C)]
              (dotimes [c C]
                (let [^doubles a (aget tot c)
                      ssum (loop [k 0 acc 0.0]
                             (if (< k sims) (recur (inc k) (+ acc (aget a k))) acc))
                      any (loop [k 0 cnt 0]
                            (if (< k sims)
                              (recur (inc k) (if (pos? (aget a k)) (inc cnt) cnt))
                              cnt))
                      sorted (java.util.Arrays/copyOf a (int sims))]
                  (java.util.Arrays/sort sorted)
                  (aset means c (/ ssum (double sims)))
                  (aset p-any c (/ (double any) (double sims)))
                  (aset lo c (aget sorted (quot sims 10)))
                  (aset hi c (aget sorted (quot (* 9 sims) 10)))))
              [(:id node)
               (cond-> {:mean means :p-any p-any :lo lo :hi hi}
                 samples? (assoc :samples (vec (map #(aget tot %) (range C))))
                 paths? (assoc :paths (vec (map #(aget pp %) (range C)))))])))))

(def ^:private forecast-sim-chunks 8)

(def ^:private forecast-parallel-min-work
  "Node-bin-simulation work below which a forecast runs inline: tiny
  forecasts should not pay pool or thread overhead."
  100000)

(defn- validate-forecast-workers!
  [raw]
  (when (some? raw)
    (when-not (and (integral? raw) (pos? (long raw)))
      (throw (ex-info "forecast :workers must be a positive integer"
                      {:workers raw}))))
  raw)

(defn- active-forecast-chunks
  "Number of non-empty deterministic sim chunks for `sims`."
  ^long [^long sims]
  (count (filter (fn [chunk]
                   (< (quot (* (long chunk) sims) forecast-sim-chunks)
                      (quot (* (long (inc chunk)) sims) forecast-sim-chunks)))
                 (range forecast-sim-chunks))))
(defn- pnb-dot-off
  ^double [^doubles a ^long off ^doubles b ^long n]
  (loop [q 0 acc 0.0]
    (if (< q n)
      (recur (inc q) (+ acc (* (aget a (+ off q)) (aget b q))))
      acc)))

(defn- pnb-own-rate!
  [node ^objects hs ^doubles out ^long sc ^long C]
  (let [^longs src (:src node)
        k (alength src)
        ksc (* k sc)
        ^doubles alpha (:alpha node)]
    (System/arraycopy ^doubles (:mu node) 0 out 0 C)
    (dotimes [j k]
      (let [^doubles h (aget hs (aget src j))
            jsc (* j sc)]
        (dotimes [c C]
          (aset out c (+ (aget out c)
                         (pnb-dot-off alpha (+ (* c ksc) jsc) h sc))))))))

(defn- pnb-own-rate-drawn!
  [node ^objects hs ^doubles out ^long sc ^long C ^doubles g]
  (let [^longs src (:src node)
        k (alength src)
        ksc (* k sc)
        ^doubles alpha (:alpha node)]
    (dotimes [c C]
      (aset out c (* (aget ^doubles (:mu node) c) (aget g c))))
    (dotimes [j k]
      (let [^doubles h (aget hs (aget src j))
            jsc (* j sc)]
        (dotimes [c C]
          (aset out c (+ (aget out c)
                         (* (aget g (+ C (* c k) j))
                            (pnb-dot-off alpha (+ (* c ksc) jsc) h sc)))))))))

(defn- pnb-posterior-shapes
  ^doubles [node ^long sc ^double w ^double u ^long C]
  (let [^longs src (:src node)
        k (alength src)
        ksc (* k sc)
        ^doubles prior (:prior node)
        ^doubles sa (:sa node)
        ^doubles ybar (:ybar node)
        ^doubles smu (:smu node)
        ^doubles disp (:disp node)
        ^doubles mu-share (:mu-share node)
        out (double-array (+ C (* C k)))]
    (dotimes [c C]
      (let [yb (aget ybar c)
            d (Math/max u (aget disp c))]
        (aset out c (/ (+ (* (aget mu-share c) yb w) (aget smu c)) d))
        (dotimes [j k]
          (let [base (+ (* c ksc) (* j sc))]
            (aset out (+ C (* c k) j)
                  (/ (loop [q 0 acc 0.0]
                       (if (< q sc)
                         (recur (inc q) (+ acc (* (aget prior (+ base q)) yb w)
                                            (aget sa (+ base q))))
                         acc))
                     d))))))
    out))

(defn- pnb-draw-factors!
  [^doubles rng ^doubles out ^doubles shapes]
  (dotimes [i (alength shapes)]
    (let [a (aget shapes i)]
      (aset out i (if (< a 1e-9) 1.0 (m/gamma! rng a (/ 1.0 a)))))))

(defn- pnb-block-shares
  ^doubles [node src-ybars ^long sc ^long C]
  (let [k (count (:sources node))
        ^doubles alpha (:alpha node)
        ^doubles ybar (:ybar node)
        out (double-array (* C k))]
    (dotimes [c C]
      (dotimes [j k]
        (let [^doubles sy (nth src-ybars j)
              base (+ (* c k sc) (* j sc))]
          (aset out (+ (* c k) j)
                (/ (loop [q 0 acc 0.0]
                     (if (< q sc)
                       (recur (inc q) (+ acc (* (aget alpha (+ base q))
                                                 (aget sy (rem q C)))))
                       acc))
                   (Math/max 1e-9 (aget ybar c)))))))
    out))

(defn- pnb-cap-factors!
  [^doubles f ^doubles bs ^doubles mu ^doubles ybar ^long k ^double cap ^long C]
  (dotimes [c C]
    (let [n (loop [j 0 acc 0.0]
              (if (< j k)
                (recur (inc j) (+ acc (* (aget f (+ C (* c k) j))
                                         (aget bs (+ (* c k) j)))))
                acc))]
      (when (> n cap)
        (let [scale (/ cap n)]
          (dotimes [j k]
            (let [i (+ C (* c k) j)]
              (aset f i (* scale (aget f i)))))
          (let [den (Math/max 1e-12 (aget mu c))]
            (aset f c (+ (aget f c) (/ (* (- n cap) (aget ybar c)) den)))))))))

(defn- pnb-stable-params
  "Clone and project parameters only for `needed` node indices; nodes outside
  a sparse request keep their original maps so the whole lattice is not
  copied and simulated."
  [model needed]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        cap (double (:max-branching cfg))
        orig (:nodes model)
        n (count orig)
        arr (object-array n)
        shares (double-array C)]
    (dotimes [i n] (aset arr i (nth orig i)))
    (doseq [idx needed]
      (let [i (long idx)
            node (nth orig i)
            k (long (:k node))
            ^longs src (:src node)
            alpha (aclone ^doubles (:alpha node))
            mu (aclone ^doubles (:mu node))
            ^doubles ybar (:ybar node)]
        ;; excitation shares at typical rates
        (dotimes [c C]
          (let [total (loop [j 0 acc 0.0]
                        (if (< j k)
                          (let [^doubles sy (:ybar (nth orig (aget src j)))
                                base (+ (* c k sc) (* j sc))]
                            (recur (inc j)
                                   (loop [q 0 acc acc]
                                     (if (< q sc)
                                       (recur (inc q)
                                              (+ acc (* (aget alpha (+ base q))
                                                        (aget sy (rem q C)))))
                                       acc))))
                          acc))]
            (aset shares c (/ total (Math/max 1e-9 (aget ybar c))))))
        (dotimes [c C]
          (let [t (aget shares c)]
            (when (> t cap)
              (let [f (/ cap t)
                    off (* c k sc)]
                (dotimes [i (* k sc)]
                  (aset alpha (+ off i) (* f (aget alpha (+ off i)))))
                (aset mu c (+ (aget mu c) (* (- t cap) (aget ybar c))))))))
        (aset arr i (assoc node :alpha alpha :mu mu))))
    (assoc model :nodes (vec arr))))

(defn- pnb-draw-node!
  [^doubles g ^doubles y ^doubles own ^doubles level ^double half-var
   ^doubles disp ^doubles chsum ^doubles kappa ^doubles lo ^doubles lc
   ^doubles ybar leaf? node ctx]
  (let [C (long (:C ctx))
        u (double (:u ctx))
        max-growth (double (:max-growth ctx))
        cfg (:cfg ctx)
        edges (:edges ctx)
        sy (:sy ctx)
        sw (:sw ctx)
        st (:st ctx)
        ^doubles frac (:frac node)
        calib? (boolean (:calib? cfg))]
    (dotimes [c C]
      (let [rate (Math/min (* (Math/max 0.0 (aget own c))
                              (Math/exp (- (aget level c) half-var)))
                           (* max-growth (+ 1.0 (aget ybar c))))
            d (if (< (aget frac c) 0.5)
                (* u (m/neg-binomial! g (/ rate u)
                                      (/ (Math/max u (aget disp c)) u)))
                (let [phi (Math/max 1.0 (/ (Math/max u (aget disp c)) u))
                      raw-p (raw-p-any rate phi)
                      q (if calib?
                          (calibrated-p-any node c raw-p cfg edges sy sw st)
                          raw-p)
                      q (Math/min 0.999999 (Math/max 1e-6 q))
                      ur (m/next-double! g)]
                  (if (> ur q)
                    0.0
                    (if (<= rate 0.0)
                      0.0
                      (let [mean-p (/ rate q)
                            var-p (- (/ (* phi rate) q)
                                     (* rate rate (/ (- 1.0 q) (* q q))))
                            var-p (Math/max (* 1e-8 mean-p mean-p) var-p)]
                        (if (< var-p (* 1e-12 mean-p mean-p))
                          mean-p
                          (let [shape (/ (* mean-p mean-p) var-p)
                                scale (/ var-p mean-p)]
                            (Math/max 0.0 (m/gamma! g shape scale)))))))))]
        (aset y c
              (if leaf?
                d
                (let [l1 (aget lo c)
                      l2 (aget lc c)
                      w (/ l2 (+ l1 l2 1e-12))]
                  (+ (* w d) (* (- 1.0 w) (aget kappa c) (aget chsum c))))))))))

(defn- pnb-shock-sd ^double [^double s ^double v0 ^double raw]
  (* s (Math/sqrt (/ v0 (+ v0 (Math/max 0.0 raw))))))

(defn- pnb-draw-shocks!
  [^doubles g ^doubles out ^doubles sds ^long C]
  (dotimes [c C]
    (let [sd (aget sds c)]
      (aset out c (if (pos? sd)
                    (Math/exp (- (* sd (m/normal! g)) (* 0.5 sd sd)))
                    1.0)))))

(defn- forecast-posterior-nb
  "Posterior-predictive forecast sampler: stable-parameter projection,
  posterior parameter draws, exposure-scaled negative-binomial count draws
  for integer channels and zero-inflated Gamma draws (using learned
  exceedance calibration) for fractional channels, persistent volume-faded
  shocks (including learned shock scales forwarded through :spread), level
  walk, fixed chunk RNG streams, and coherent bottom-up totals for kinds in
  :bottom-up. Sparse :nodes requests simulate only their needed closure in
  forecast-needed-order instead of the whole lattice. Returns the same
  per-id summary map as the holon forecast path."
  [model {:keys [sims seed samples? horizon paths? shock level-noise workers]
          requested-nodes :nodes forecast-spread :spread
          forecast-channels :channel-names
          :or {sims 200 seed 1 horizon 1}}]
  (let [cfg (:config model)
        _ (when (and (some? shock) (not (map? shock)))
            (throw (ex-info "forecast :shock must be a map" {:shock shock})))
        shock-map (merge (:shock cfg {:sd 0.0 :volume 20.0})
                         (when (some? shock) shock))
        shock-sd-base (double (or (:sd shock-map) 0.0))
        shock-volume (double (or (:volume shock-map) 20.0))
        _ (when-not (and (finite? shock-sd-base) (>= shock-sd-base 0.0))
            (throw (ex-info "forecast :shock :sd must be non-negative" {:shock shock-map})))
        _ (when-not (and (finite? shock-volume) (pos? shock-volume))
            (throw (ex-info "forecast :shock :volume must be positive" {:shock shock-map})))
        level-noise (double (if (some? level-noise) level-noise (:level-noise cfg)))
        _ (when-not (and (finite? level-noise) (>= level-noise 0.0))
            (throw (ex-info "forecast :level-noise must be non-negative" {:level-noise level-noise})))
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        horizon (long horizon)
        sims (long sims)
        seed (long seed)
        forecast-nodes (forecast-select-nodes model requested-nodes)
        order-idxs (forecast-needed-order model forecast-nodes)
        n (count (:nodes model))
        norder (count order-idxs)
        stable (pnb-stable-params model order-idxs)
        nodes (:nodes stable)
        requested-workers (validate-forecast-workers! (or workers (:workers cfg)))
        active-chunks (active-forecast-chunks sims)
        work (* (long sims) (long horizon) (long norder))
        forecast-workers (if (< work (long forecast-parallel-min-work))
                           1
                           (parallel/resolve-workers requested-workers
                                                     (long active-chunks)))
        order (long-array order-idxs)
        index (:index stable)
        u (double (or (:unit stable) 1.0))
        uncertain? (boolean (:param-uncertainty cfg))
        w-prior (double (:prior-weight cfg))
        cap (double (:max-branching cfg))
        max-growth (double (:max-growth cfg))
        decays (:decays cfg)
        step (/ level-noise (Math/sqrt 52.0))
        shapes (when uncertain?
                 (let [a (object-array n)]
                   (doseq [idx order-idxs]
                     (aset a (long idx)
                           (pnb-posterior-shapes (nth nodes (long idx)) sc w-prior u C)))
                   a))
        bshares (when uncertain?
                  (let [a (object-array n)]
                    (doseq [idx order-idxs]
                      (let [i (long idx)
                            node (nth nodes i)]
                        (aset a i
                              (pnb-block-shares node
                                                (mapv #(:ybar (nth nodes %)) (:src node))
                                                sc C))))
                    a))
        spread (merge (:spread cfg) (or forecast-spread {}))
        channel-names (or forecast-channels (:channel-names cfg))
        shock-sds
        (let [arr (object-array n)
              any? (volatile! false)]
          (doseq [idx order-idxs
                  :let [i (long idx)
                        node (nth nodes i)
                        ^doubles yb (:ybar node)
                        kind (:kind node)
                        out (double-array C)]]
            (dotimes [c C]
              (let [ch (if (and channel-names (< c (count channel-names)))
                         (nth channel-names c)
                         (keyword (str "ch" c)))
                    s (hcal/shock-scale spread kind ch shock-sd-base)
                    sd (pnb-shock-sd (double s) shock-volume
                                     (/ (aget yb c) u))]
                (when (pos? sd) (vreset! any? true))
                (aset out c sd)))
            (aset arr i out))
          (when @any? arr))
        totals (object-array n)
        paths-arr (when paths? (object-array n))
        stride (* horizon C)
        cal-K (count (:calib-edges cfg))
        edges (double-array (map double (:calib-edges cfg)))]
    (doseq [idx order-idxs
            :let [i (long idx)]]
      (aset totals i (double-array (* sims C)))
      (when paths?
        (aset paths-arr i (double-array (* sims stride)))))
    (let [run-chunk
          (fn [chunk]
            (let [from (quot (* chunk sims) forecast-sim-chunks)
                  to (quot (* (inc chunk) sims) forecast-sim-chunks)]
              (when (< from to)
                (let [g (m/rng (+ (* 7919 seed) chunk))
                      gs (m/rng (+ (* 7919 seed) chunk 104729))
                      own (double-array C)
                      chsum (double-array C)
                      factors (when uncertain?
                                (let [a (object-array n)]
                                  (doseq [idx order-idxs
                                          :let [i (long idx)]]
                                    (aset a i (double-array
                                               (alength ^doubles (aget ^objects shapes i)))))
                                  a))
                      hs (let [a (object-array n)]
                           (doseq [idx order-idxs
                                   :let [i (long idx)]]
                             (aset a i (double-array
                                        (alength ^doubles (:h (nth nodes i))))))
                           a)
                      ys (let [a (object-array n)]
                           (doseq [idx order-idxs
                                   :let [i (long idx)]]
                             (aset a i (double-array C)))
                           a)
                      levels (let [a (object-array n)]
                               (doseq [idx order-idxs
                                       :let [i (long idx)]]
                                 (aset a i (double-array C)))
                               a)
                      shocks (when shock-sds
                               (let [a (object-array n)]
                                 (doseq [idx order-idxs
                                         :let [i (long idx)]]
                                   (aset a i (double-array C)))
                                 a))
                      sy (double-array cal-K)
                      sw (double-array cal-K)
                      st (long-array cal-K)
                      draw-ctx {:u u :C C :max-growth max-growth :cfg cfg
                                :edges edges :sy sy :sw sw :st st}]
                  (doseq [s (range from to)]
                    (when uncertain?
                      (doseq [idx order-idxs
                              :let [i (long idx)]]
                        (pnb-draw-factors! g (aget ^objects factors i)
                                           (aget ^objects shapes i))
                        (let [node (nth nodes i)]
                          (pnb-cap-factors! (aget ^objects factors i)
                                            (aget ^objects bshares i)
                                            (:mu node) (:ybar node)
                                            (long (:k node)) cap C))))
                    (doseq [idx order-idxs
                            :let [i (long idx)]]
                      (let [^doubles src (:h (nth nodes i))
                            ^doubles dst (aget ^objects hs i)]
                        (System/arraycopy src 0 dst 0 (alength src)))
                      (java.util.Arrays/fill ^doubles (aget ^objects levels i) 0.0))
                    (when shocks
                      (doseq [idx order-idxs
                              :let [i (long idx)]]
                        (pnb-draw-shocks! gs (aget ^objects shocks i)
                                          (aget ^objects shock-sds i) C)))
                    (dotimes [t horizon]
                      (let [half-var (* 0.5 step step (inc t))]
                        (dotimes [oi norder]
                          (let [i (long (aget order oi))
                                node (nth nodes i)
                                ^longs ch (:child-idx node)
                                leaf? (zero? (alength ch))]
                            (if uncertain?
                              (pnb-own-rate-drawn! node hs own sc C
                                                   (aget ^objects factors i))
                              (pnb-own-rate! node hs own sc C))
                            (when shocks
                              (let [^doubles sk (aget ^objects shocks i)]
                                (dotimes [c C] (aset own c (* (aget own c) (aget sk c))))))
                            (when-not leaf?
                              (java.util.Arrays/fill chsum 0.0)
                              (dotimes [j (alength ch)]
                                (let [^doubles cy (aget ^objects ys (aget ch j))]
                                  (dotimes [c C]
                                    (aset chsum c (+ (aget chsum c) (aget cy c)))))))
                            (when (pos? step)
                              (let [^doubles lv (aget ^objects levels i)]
                                (dotimes [c C]
                                  (aset lv c (+ (aget lv c) (* step (m/normal! g)))))))
                            (pnb-draw-node! g (aget ^objects ys i) own
                                            (aget ^objects levels i)
                                            half-var (:disp node) chsum (:kappa node)
                                            (:loss-own node) (:loss-ch node) (:ybar node)
                                            leaf? node draw-ctx)))
                        (doseq [idx order-idxs
                                :let [i (long idx)]]
                          (let [^doubles yi (aget ^objects ys i)
                                ^doubles tot (aget ^objects totals i)]
                            (dotimes [c C]
                              (let [off (+ (* s C) c)]
                                (aset tot off (+ (aget tot off) (aget yi c)))))
                            (when paths?
                              (let [^doubles pp (aget ^objects paths-arr i)
                                    base (+ (* s stride) (* t C))]
                                (dotimes [c C] (aset pp (+ base c) (aget yi c)))))
                            (let [^doubles h (aget ^objects hs i)]
                              (dotimes [si S]
                                (let [d (double (nth decays si))
                                      off (* si C)]
                                  (dotimes [c C]
                                    (aset h (+ off c)
                                          (+ (* d (aget h (+ off c)))
                                             (* (- 1.0 d) (aget yi c)))))))))))))))))]
      (parallel/run-chunks forecast-sim-chunks (long forecast-workers) run-chunk))
    ;; coherent bottom-up: a node whose kind is in :bottom-up forecasts the
    ;; sum of its children's simulated totals
    (let [kinds (set (:bottom-up cfg))]
      (when (seq kinds)
        (doseq [oi (range norder)
                :let [i (long (aget order oi))
                      node (nth nodes i)
                      ^longs ch (:child-idx node)]
                :when (and (contains? kinds (:kind node)) (pos? (alength ch)))]
          (let [^doubles tot (aget ^objects totals i)]
            (java.util.Arrays/fill tot 0.0)
            (dotimes [j (alength ch)]
              (let [^doubles tc (aget ^objects totals (aget ch j))]
                (dotimes [x (alength tot)] (aset tot x (+ (aget tot x) (aget tc x)))))))
          (when paths?
            (let [^doubles pp (aget ^objects paths-arr i)]
              (java.util.Arrays/fill pp 0.0)
              (dotimes [j (alength ch)]
                (let [^doubles pc (aget ^objects paths-arr (aget ch j))]
                  (dotimes [x (alength pp)] (aset pp x (+ (aget pp x) (aget pc x)))))))))))
    (let [cov? (boolean (:coverage? cfg))
          cov-nb (long (:cov-bins cfg))
          cov-elo (double (:cov-lo cfg))
          cov-ehi (double (:cov-hi cfg))
          cov-qlo (double (:cov-qlo cfg))
          cov-qhi (double (:cov-qhi cfg))
          cov-cmin (double (:cov-min cfg))]
      (into {}
            (for [node forecast-nodes]
              (let [idx (long (index (:id node)))
                    ^doubles tot (aget ^objects totals idx)
                    ^doubles pp (when paths? (aget ^objects paths-arr idx))
                    ^doubles frac (:frac node)
                    means (double-array C)
                    p-any (double-array C)
                    lo (double-array C)
                    hi (double-array C)
                    samples (when samples?
                              (object-array C))
                    paths-out (when paths?
                                (object-array C))]
                (dotimes [c C]
                  (let [a (double-array (for [s (range sims)]
                                          (aget tot (+ (* s C) c))))
                        ssum (loop [k 0 acc 0.0]
                               (if (< k sims) (recur (inc k) (+ acc (aget ^doubles a k))) acc))
                        any (loop [k 0 cnt 0]
                              (if (< k sims)
                                (recur (inc k) (if (pos? (aget ^doubles a k)) (inc cnt) cnt))
                                cnt))
                        sorted (java.util.Arrays/copyOf ^doubles a (int sims))]
                    (java.util.Arrays/sort sorted)
                    (let [mean-c (/ ssum (double sims))]
                      (aset means c mean-c)
                      (aset p-any c (/ (double any) (double sims)))
                      (let [res-total (aget ^doubles (:res-total node) c)
                            use-hist? (and cov?
                                           (> (aget frac c) 0.5)
                                           (>= res-total cov-cmin)
                                           (>= res-total 1e-9))
                            qlo (when use-hist?
                                  (hist-quantile ^doubles (:res-hist node)
                                                 (* c cov-nb)
                                                 (aget ^doubles (:res-scale node) c)
                                                 res-total cov-nb cov-elo cov-ehi cov-qlo))
                            qhi (when use-hist?
                                  (hist-quantile ^doubles (:res-hist node)
                                                 (* c cov-nb)
                                                 (aget ^doubles (:res-scale node) c)
                                                 res-total cov-nb cov-elo cov-ehi cov-qhi))]
                        (if (and use-hist? (finite? qlo) (finite? qhi))
                          (let [l (Math/max 0.0 (Math/expm1 (+ (Math/log1p (Math/max 0.0 mean-c)) qlo)))
                                h (Math/max 0.0 (Math/expm1 (+ (Math/log1p (Math/max 0.0 mean-c)) qhi)))]
                            (aset lo c (Math/min l h))
                            (aset hi c (Math/max l h)))
                          (do
                            (aset lo c (aget sorted (quot sims 10)))
                            (aset hi c (aget sorted (quot (* 9 sims) 10))))))
                    (when samples? (aset samples c a))
                    (when paths?
                      (aset paths-out c
                            (double-array
                             (for [s (range sims) t (range horizon)]
                               (aget pp (+ (* s stride) (* t C) c)))))))))
                [(:id node)
                 (cond-> {:mean means :p-any p-any :lo lo :hi hi}
                   samples? (assoc :samples (vec (seq samples)))
                   paths? (assoc :paths (vec (seq paths-out))))]))))))

(defn forecast
  "Monte Carlo forecast per node: map id -> {:mean [C means] :p-any [C
  P(count>0)] :lo [..] :hi [..]}. With horizon 1 (default) and no optional
  shock/level noise/paths, this is the one-step forecast unchanged. With
  :horizon h > 1, simulates h bins forward per path from the current state:
  histories/baseline/excitation propagate per path, bottom-up child blends
  use the same projection/max-branching rules, draws use the node/channel
  dispersion and fractional exceedance calibration, and optional
  :shock {:sd .. :volume ..} (persistent mean-one lognormal multiplier per
  path/node/channel, volume-faded) and :level-noise (mean-one lognormal
  random walk with 52-bin sd; defaults from config, both off by default)
  widen paths. Summaries are over period totals (sum over h bins): :samples
  when true are period-total draws per simulation (C arrays of length sims),
  and :paths when true are per-bin draws per simulation (C arrays of length
  sims*horizon, indexed (+ (* s horizon) t)); summing each path's bins equals
  the totals sample. Default :shock in config is off ({:sd 0 :volume 20}),
  :level-noise 0."
  ([model] (forecast model {}))
  ([model {:keys [sims seed nodes samples? horizon paths? shock level-noise]
           :or {sims 200 seed 1 horizon 1} :as opts}]
   (when-not (and (integral? sims) (pos? (long sims)))
     (throw (ex-info "forecast :sims must be a positive integer" {:sims sims})))
   (when-not (and (integral? horizon) (pos? (long horizon)))
     (throw (ex-info "forecast :horizon must be a positive integer" {:horizon horizon})))
   (if (= :posterior-nb (:forecast-mode (:config model)))
     (forecast-posterior-nb model opts)
     (let [cfg (:config model)
         _ (when (and (some? shock) (not (map? shock)))
             (throw (ex-info "forecast :shock must be a map" {:shock shock})))
         shock-map (merge (:shock cfg {:sd 0.0 :volume 20.0})
                          (when (some? shock) shock))
         shock-sd (double (or (:sd shock-map) 0.0))
         shock-volume (double (or (:volume shock-map) 20.0))
         _ (when-not (and (finite? shock-sd) (>= shock-sd 0.0))
             (throw (ex-info "forecast :shock :sd must be non-negative" {:shock shock-map})))
         _ (when-not (and (finite? shock-volume) (pos? shock-volume))
             (throw (ex-info "forecast :shock :volume must be positive" {:shock shock-map})))
         level-noise (double (if (some? level-noise) level-noise (:level-noise cfg)))
         _ (when-not (and (finite? level-noise) (>= level-noise 0.0))
             (throw (ex-info "forecast :level-noise must be non-negative" {:level-noise level-noise})))
         paths? (boolean paths?)]
     (if (and (= 1 (long horizon)) (not paths?)
              (zero? shock-sd) (zero? level-noise))
       (forecast-one-step model opts)
       (forecast-multistep model (assoc opts :horizon (long horizon))))))))


;; --- partial pooling and restructure (Stage 2 D2) -------------------------------------------

(def ^:private pool-prior-weight 1.0)

(defn learn-pool
  "Empirical-Bayes priors learned from every node's posterior: per node kind
  and channel the baseline share of its typical rate, and per [kind
  source-kind] the source share by target channel, time scale and source
  channel. Quiet nodes (no typical rate) contribute nothing; each node is
  weighted by data over prior; hand-set shares count as
  `pool-prior-weight` evidence."
  [model]
  (let [cfg (:config model)
        nodes (:nodes model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        w (double (:prior-weight cfg))
        mu-acc (java.util.HashMap.)
        sh-acc (java.util.HashMap.)
        acc! (fn [^java.util.HashMap m k n]
               (or (.get m k)
                   (let [v [(double-array n) (double-array n)]]
                     (.put m k v) v)))]
    (doseq [node nodes]
      (let [kind (:kind node)
            ^doubles ybar (:ybar node)
            ^doubles mu (:mu node)
            ^doubles tmu (:tmu node)
            ^doubles alpha (:alpha node)
            ^doubles ta (:ta node)
            ^longs src (:src node)
            k (long (:k node))
            ksc (* k sc)
            kinds (:kinds node)
            positive? (loop [c 0 pos false]
                        (if (< c C)
                          (recur (inc c) (or pos (> (aget ybar c) 1e-9)))
                          pos))]
        (when positive?
          (let [[^doubles msum ^doubles mwt] (acc! mu-acc kind C)
                ^objects ssums (object-array k)
                ^objects swts (object-array k)
                ^objects sybars (object-array k)]
            (dotimes [j k]
              (let [[^doubles ssum ^doubles swt]
                    (acc! sh-acc [kind (nth kinds j)] (* C sc))]
                (aset ssums j ssum)
                (aset swts j swt)
                (aset sybars j (:ybar (nth nodes (aget src j))))))
            (dotimes [c C]
              (let [yb (aget ybar c)]
                (when (> yb 1e-9)
                  (let [wt (/ (aget tmu c) (+ (aget tmu c) w))]
                    (aset msum c (+ (aget msum c) (* wt (/ (aget mu c) yb))))
                    (aset mwt c (+ (aget mwt c) wt)))
                  (let [floor (+ 1e-6 (* 0.1 yb))
                        cb (* (long c) ksc)
                        csc (* (long c) sc)]
                    (dotimes [j k]
                      (let [^doubles ssum (aget ssums j)
                            ^doubles swt (aget swts j)
                            ^doubles sybar (aget sybars j)
                            joff (* (long j) sc)
                            base (+ cb joff)]
                        (dotimes [q sc]
                          (let [i (+ base q)
                                sb (Math/max (aget sybar (rem q C)) floor)
                                t (aget ta i)
                                wt (/ t (+ t (* w sb)))
                                g (+ csc q)]
                            (aset ssum g (+ (aget ssum g)
                                            (* wt (/ (* (aget alpha i) sb) yb))))
                            (aset swt g (+ (aget swt g) wt))))))))))))))
    (let [w0 (double pool-prior-weight)
          dflt-mu (double (get-in cfg [:share :mu]))]
      {:mu (into {}
                 (for [[kind [^doubles msum ^doubles mwt]] mu-acc]
                   [kind (mapv (fn [c]
                                 (Math/min 0.8
                                           (Math/max 0.02
                                                     (/ (+ (aget msum c) (* w0 dflt-mu))
                                                        (+ (aget mwt c) w0)))))
                               (range C))]))
       :shares (into {}
                     (for [[[kind src-kind :as key] [^doubles ssum ^doubles swt]] sh-acc]
                       [key
                        (let [out (double-array (* C sc))]
                          (dotimes [c C]
                            (dotimes [q sc]
                              (let [g (+ (* (long c) sc) q)
                                    d (default-share cfg src-kind (quot q C) c (rem q C))]
                                (aset out g (/ (+ (aget ssum g) (* w0 d))
                                               (+ (aget swt g) w0))))))
                          out)]))})))

(defn pool->data
  "The pool as plain EDN data (`:shares` arrays as vectors)."
  [pool]
  (when pool
    (update pool :shares
            #(into {} (for [[k a] %] [k (vec a)])))))

(defn data->pool
  "Restore a pool from `pool->data`."
  [data]
  (when data
    (update data :shares
            #(into {} (for [[k v] %] [k (double-array v)])))))

(defn restructure
  "A model over `structure` carrying everything learned about nodes and
  surviving source blocks (histories, baselines, EM statistics, links,
  dispersion, exceedance/coverage calibration, CUSUM/regime state) from
  `old`; new nodes start fresh and new sources start from prior. Priors are
  recomputed from `learn-pool` over `old` unless `:pooling` is false (then
  the old pool is reused). Old arrays are not mutated."
  [old structure]
  (let [cfg (:config old)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        pool (if (:pooling cfg true) (learn-pool old) (:pool old))
        mdl (build-model structure cfg pool)
        old-index (:index old)
        old-nodes (:nodes old)
        new-nodes (:nodes mdl)
        carried-double
        [:h :ybar :mu :smu :tmu :kappa :sk :tk :loss-own :loss-ch :disp
         :obs :calib-pred :cal-n :cal-pos :cal-scale :frac :res-hist :res-scale
         :res-total :cusum-pos :cusum-neg :regime-strength]
        carried-long [:regime-flag :regime-last]]
    (doseq [node new-nodes]
      (when-let [prev-idx (get old-index (:id node))]
        (let [prev (nth old-nodes prev-idx)]
          (doseq [k carried-double]
            (let [from (get prev k)
                  to (get node k)]
              (when (and from to
                         (instance? double-array-class from)
                         (instance? double-array-class to)
                         (= (alength ^doubles from) (alength ^doubles to)))
                (System/arraycopy ^doubles from 0 ^doubles to 0 (alength ^doubles from)))))
          (doseq [k carried-long]
            (let [from (get prev k)
                  to (get node k)]
              (when (and from to
                         (instance? long-array-class from)
                         (instance? long-array-class to)
                         (= (alength ^longs from) (alength ^longs to)))
                (System/arraycopy ^longs from 0 ^longs to 0 (alength ^longs from)))))
          (let [k-old (long (:k prev))
                k-new (long (:k node))]
            (if (and (= k-old k-new) (= (:sources prev) (:sources node)))
              (let [n (* C k-old sc)]
                (System/arraycopy ^doubles (:alpha prev) 0 ^doubles (:alpha node) 0 n)
                (System/arraycopy ^doubles (:sa prev) 0 ^doubles (:sa node) 0 n)
                (System/arraycopy ^doubles (:ta prev) 0 ^doubles (:ta node) 0 n))
              (let [old-j (zipmap (:sources prev) (range))
                    new-srcs (:sources node)]
                (dotimes [j k-new]
                  (when-let [j0 (get old-j (nth new-srcs j))]
                    (let [j0 (long j0)
                          j (long j)]
                      (doseq [arr [:alpha :sa :ta]]
                        (let [^doubles from (get prev arr)
                              ^doubles to (get node arr)]
                          (dotimes [c C]
                            (System/arraycopy from (+ (* (long c) k-old sc) (* j0 sc))
                                              to (+ (* (long c) k-new sc) (* j sc)) sc)))))))))))))
    (let [u (double (or (:unit old) 1.0))]
      (doseq [node new-nodes
              :when (not (contains? old-index (:id node)))]
        (java.util.Arrays/fill ^doubles (:disp node) u)))
    (refresh! (merge mdl (select-keys old [:bin :stats :unit])))))
