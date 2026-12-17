(ns holon.lattice.model
  "A lattice of interacting dynamic-GLM nodes, learned online by EM with
  forgetting under Gamma priors, following the design of
  bayesian-news-model's bnm.model, adapted to arbitrary channels and scopes.

  Every node has C channels and predicts its next-bin counts from

      own(c) = mu(c) + sum over sources j, scales s, source channels c'
                         alpha(c, j, s, c') * h_j(s, c')

  where h_j are the source's fast and slow exponential histories. Sources
  are declared as :self, :parent (top-down context) or :neighbor (lateral
  interaction); each kind has its own prior share, so a link is bought with
  evidence. Default prior shares follow bnm.model's sparse hierarchical
  priors (:mu 0.8, :self-same 0.6, :parent-same 0.05, :neighbor-same 0.03
  with the matching cross shares) and :prior-weight 0.5; all are config
  overridable. Learning is online EM: observed counts are split among the
  baseline and sources in proportion to their contributions (E step), and
  enough statistics are discounted by :forget before mu and alpha are
  recomputed as posterior means under centred scale-free Gamma priors
  (M step). An L1 penalty on excitation weights keeps uninformative source
  candidates sparse, and priors are normalized per source kind so adding a
  candidate does not shrink an existing source's prior. A baseline
  level-discount keeps the baseline a local level. `predict-rates` caps
  excitation at :max-branching times the typical rate (excess moved to the
  baseline), and `forecast` draws parameters from approximate Gamma posteriors
  and counts from Poisson. :alpha-l1 (default 1.0) is a Laplace sparsity
  penalty on excitation: it shrinks uninformative candidates, and also
  shrinks weak/moderate true links (lower it if graph magnitudes matter more
  than pruning noise links). Sparse observation (:active) updates the
  requested and observed nodes plus their descendants (absent children get
  zero observations) so child sums stay fresh and match dense blending.

  Forecasts learn online from realized outcomes, never from forecast samples
  or intervals. Calibration residuals use the projected pre-update one-step
  rate from `predict-rates` (the same issued point rate forecast and scoring
  use; `:calib-pred` on each node records it), not the unprojected learning
  `:lam`. Each node/channel tracks quasi-Poisson dispersion (adaptive
  EWMA of squared pre-update residuals over that issued point rate, rate up to
  :disp-rate 0.2 falling to :disp-rate-min 0.005; :disp-min/:disp-max clamp it),
  an exceedance calibration table of P(y>0) over :calib-edges (shrunk by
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
            [clojure.string :as str]))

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
   :alpha-l1 1.0
   :cusum-enabled true
   :cusum-warmup 10
   :cusum-k 0.5
   :cusum-h 4.5
   :cusum-forget 0.98
   :cusum-level-discount 0.3
   :cusum-decay 0.85
   :cusum-disp-power 1.0
   :disp-rate 0.2
   :disp-rate-min 0.005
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

(defn- kind-of-id
  "Node kind by id syntax (bnm.geo patterns) when no :kind is given."
  [id]
  (cond (= id "world") :world
        (str/starts-with? id "r/") :region
        (str/starts-with? id "s/") :subregion
        (re-matches #"[A-Z]{3}\|[A-Z]{3}" id) :dyad
        (re-matches #"[A-Z]{3}:[A-Z]{3}\|[A-Z]{3}:[A-Z]{3}" id) :pair
        (str/ends-with? id ":*") :rest
        (re-matches #"[A-Z]{3}:[A-Z]{3}" id) :actor
        (re-matches #"[A-Z]{3}\.[A-Z0-9]+" id) :province
        :else :country))

(defn- node-kind [n]
  (or (:kind n) (kind-of-id (:id n))))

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
        pooled-mu (get-in pool [:mu kind])
        pooled-shares (:shares pool)]
    (dotimes [c C]
      (if pool
        (let [pv (or (some-> pooled-mu (nth c)) (double (get-in cfg [:share :mu])))]
          (aset mu-share c (Math/min 0.8 (Math/max 0.02 (double pv)))))
        (aset mu-share c (double (get-in cfg [:share :mu]))))
      (dotimes [j k]
        (let [src-kind (nth kinds j)
              shared (when pool (get pooled-shares [kind src-kind]))]
          (dotimes [s S]
            (dotimes [c2 C]
              (let [i (+ (* (long c) k sc) (* (long j) sc) (* (long s) C) c2)]
                (aset prior i
                      (if shared
                        (double (aget ^doubles shared (+ (* (long c) sc) (* (long s) C) c2)))
                        (double (* (nth scale-split s)
                                    (if (= c c2)
                                      (first (kind-shares cfg src-kind))
                                      (second (kind-shares cfg src-kind))))))))))))
      (let [row-start (* (long c) k sc)
            total (if pool
                    (loop [i 0 acc 0.0]
                      (if (< i (* k sc))
                        (recur (inc i) (+ acc (aget prior (+ row-start i))))
                        acc))
                    ;; default holon normalization: one source's share per
                    ;; distinct kind so adding candidates doesn't shrink others
                    (let [seen (java.util.HashSet.)]
                      (loop [j 0 acc 0.0]
                        (if (< j k)
                          (let [kd (nth kinds j)]
                            (if (.add seen (str kd))
                              (recur (inc j)
                                     (+ acc (loop [q 0 a 0.0]
                                              (if (< q sc)
                                                (recur (inc q)
                                                       (+ a (aget prior (+ row-start (* (long j) sc) q))))
                                                a))))
                              (recur (inc j) acc)))
                          acc))))
            f (/ (- 1.0 (aget mu-share c)) (Math/max 1e-12 total))]
        (dotimes [i (* k sc)]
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
        src (int-array (map (comp index first) srcs))
        node {:id id
              :kind (node-kind n)
              :level (:level n)
              :parents (vec (filter has? (:parents n)))
              :neighbors (vec (filter has? (:neighbors n)))
              :children (vec (:children n))
              :child-idx (int-array (keep #(index %) (:children n)))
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
              :ta (double-array (* k sc))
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
  "Normalize a structure's parent/child links so both directions agree.
  A parent listing a child and a child listing a parent are equivalent;
  links to unknown node ids are ignored."
  [structure]
  (let [nodes (vec (:nodes structure))
        ids (mapv :id nodes)
        index (into {} (map-indexed (fn [i id] [id i]) ids))
        n (count nodes)
        ps0 (mapv (fn [nd] (set (filter index (:parents nd)))) nodes)
        cs0 (mapv (fn [nd] (set (filter index (:children nd)))) nodes)
        ps1 (reduce (fn [ps [pi ch-set]]
                      (reduce (fn [ps cid]
                                (update ps (index cid) conj (nth ids pi)))
                              ps ch-set))
                    ps0 (map-indexed vector cs0))
        cs1 (reduce (fn [cs [ci p-set]]
                      (reduce (fn [cs pid]
                                (let [pi (index pid)]
                                  (update cs pi conj (nth ids ci))))
                              cs p-set))
                    cs0 (map-indexed vector ps1))]
    (mapv (fn [i nd]
            (assoc nd
                   :parents (vec (sort (nth ps1 i)))
                   :children (vec (sort (nth cs1 i)))))
          (range n) nodes)))

(defn- sort-order
  "Topological order with children before parents, derived from :children
  links (not from :level). Ties break by node index. Throws on cycles."
  [nodes]
  (let [n (count nodes)
        id->idx (into {} (map-indexed (fn [i nd] [(:id nd) i]) nodes))
        children (mapv (fn [nd]
                         (vec (distinct (keep id->idx (:children nd)))))
                       nodes)
        indeg (int-array n)
        dependents (reduce
                    (fn [d parent]
                      (reduce (fn [d ci]
                                (aset indeg parent (inc (aget indeg parent)))
                                (update d ci (fnil conj []) parent))
                              d (children parent)))
                    {} (range n))]
    (loop [done (int-array n) order (transient []) left n]
      (if (zero? left)
        (persistent! order)
        (let [pick (loop [i 0]
                     (cond
                       (= i n) -1
                       (and (zero? (aget done i)) (zero? (aget indeg i))) i
                       :else (recur (inc i))))]
          (if (neg? pick)
            (throw (ex-info "cycle in lattice structure links"
                            {:nodes (mapv :id nodes)}))
            (do
              (aset done pick 1)
              (doseq [p (get dependents pick [])]
                (aset indeg (long p) (dec (aget indeg (long p)))))
              (recur done (conj! order pick) (dec left)))))))))

(defn- apply-order
  "Attach topological order and an index -> rank lookup to `model`."
  [model nodes]
  (let [order (sort-order nodes)
        rank (int-array (count nodes))]
    (dotimes [r (count order)] (aset rank (long (nth order r)) (int r)))
    (assoc model :nodes nodes :order order :rank rank)))

(defn create
  "A fresh model over `structure`:
    {:nodes [{:id \"a\" :level 0 :parents [...] :neighbors [...] :children [...]} ...]}"
  ([structure] (create structure {}))
  ([structure config] (create structure config nil))
  ([structure config pool]
   (let [cfg (merge-config config)
         C (long (:channels cfg))
         S (count (:decays cfg))
         sc (* S C)
         nodes (normalize-structure structure)
         index (into {} (map-indexed (fn [i n] [(:id n) i]) nodes))
         _ (when-not (= (count index) (count nodes))
             (throw (ex-info "duplicate node ids in lattice structure" {:nodes (mapv :id nodes)})))
         built (mapv (fn [i n] (make-node n index cfg pool C S sc)) (range) nodes)
         model (apply-order {:config cfg :pool pool :index index :nodes built :bin -1
                             :stats {:bins 0 :se 0.0 :points 0}}
                            built)]
     (refresh! model)
     model)))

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
            node (make-node n index' cfg (:pool model) C S sc)
            parent-set (set (:parents n))
            nodes' (mapv (fn [nd]
                           (if (contains? parent-set (:id nd))
                             (let [kids (conj (vec (:children nd)) id)]
                               (assoc nd
                                      :children kids
                                      :child-idx (int-array (keep #(index' %) kids))))
                             nd))
                         old-nodes)
            all-nodes (conj nodes' node)
            model' (-> (assoc model :index index')
                       (apply-order all-nodes))]
        (refresh-node! model' node)
        model'))))

(defn- refresh-node!
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        w (double (:prior-weight cfg))
        src (:src node)
        k (long (:k node))
        nodes (:nodes model)
        ^doubles ybar (:ybar node)
        ^doubles mu (:mu node)
        ^doubles smu (:smu node)
        ^doubles tmu (:tmu node)
        ^doubles h (:h node)
        ^doubles mu-share (:mu-share node)
        ^doubles any (:alpha node)
        ^doubles sa (:sa node)
        ^doubles ta (:ta node)
        ^doubles prior (:prior node)]
    ;; baseline: Gamma posterior centred on the fast-history local level
    (dotimes [c C]
      (aset mu c (/ (+ (* (aget mu-share c) (aget h c) w) (aget smu c))
                    (+ w (aget tmu c)))))
    ;; excitation weights: per target channel, source, scale, source channel
    (let [l1 (double (or (get-in model [:config :alpha-l1]) 0.0))]
      (dotimes [c C]
        (let [yb (aget ybar c)
              floor (+ 1e-6 (* 0.1 yb))]
          (dotimes [j k]
            (let [src-node (nodes (aget src j))
                  ^doubles sybar (:ybar src-node)]
              (dotimes [q sc]
                (let [i (+ (* (long c) k sc) (* (long j) sc) (long q))
                      sb (Math/max (aget sybar (mod (long q) C)) floor)]
                  (aset any i (/ (+ (* (aget prior i) yb w) (aget sa i))
                                 (+ (* w sb) (aget ta (+ (* (long j) sc) (long q))) l1)))))))))))
  node)

(defn refresh!
  "Recompute every node's mu and alpha from sufficient statistics."
  [model]
  (doseq [node (:nodes model)] (refresh-node! model node))
  model)

(defn- own-rate!
  "Fill :lam-own of one node from its baseline and its sources' histories."
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        k (long (:k node))
        src (:src node)
        nodes (:nodes model)
        ^doubles alpha (:alpha node)
        ^doubles mu (:mu node)
        ^doubles out (:lam-own node)]
    (dotimes [c C]
      (let [base (* (long c) k sc)]
        (loop [j 0 acc (aget mu c)]
          (if (< j k)
            (let [^doubles sh (:h (nth nodes (aget src j)))
                  off (+ base (* (long j) sc))]
              (recur (inc j)
                     (loop [q 0 acc acc]
                       (if (< q sc)
                         (recur (inc q) (+ acc (* (aget alpha (+ off q)) (aget sh q))))
                         acc))))
            (aset out c (Math/max 0.0 acc))))))
    node))

(defn- blend-node!
  "Fill :chsum, :lam-ch and :lam for one node from its own rate and its
  children's already-computed blended rates: leaves use capped own, parents
  blend own with kappa * children sum by recent loss (bnm.model blend!).
  Sparse observation expands the active set to descendants and feeds absent
  children zero observations, so every child's rate is fresh here."
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        max-growth (double (:max-growth cfg))
        ^ints ch (:child-idx node)
        nodes (:nodes model)
        ^doubles lam (:lam node)
        ^doubles own (:lam-own node)
        ^doubles chsum (:chsum node)
        ^doubles lam-ch (:lam-ch node)
        ^doubles kappa (:kappa node)
        ^doubles lo (:loss-own node)
        ^doubles lc (:loss-ch node)
        ^doubles ybar (:ybar node)
        nch (alength ch)]
    (if (zero? nch)
      (do
        (dotimes [c C]
          (aset chsum c 0.0)
          (let [cap (* max-growth (+ 1.0 (aget ybar c)))]
            (aset lam c (Math/min (Math/max 0.0 (aget own c)) cap)))))
      (do
        (dotimes [c C]
          (aset chsum c
                (loop [j 0 acc 0.0]
                  (if (< j nch)
                    (let [^doubles cl (:lam (nodes (aget ch j)))]
                      (recur (inc j) (+ acc (aget cl c))))
                    acc))))
        (dotimes [c C]
          (let [l1 (aget lo c) l2 (aget lc c)
                widx (/ l2 (+ l1 l2 1e-12))
                b (* (aget kappa c) (aget chsum c))
                v (+ (* widx (aget own c)) (* (- 1.0 widx) b))
                cap (* max-growth (+ 1.0 (aget ybar c)))]
            (aset lam-ch c b)
            (aset lam c (Math/min (Math/max 0.0 v) cap))))))
    node))

(defn- predict-all!
  "Fill :lam-own, :chsum, :lam-ch and :lam for every node, or only the
  active node indices in `active-idxs` (already sorted children-before-parents
  by rank), without scanning inactive nodes."
  ([model] (predict-all! model nil))
  ([model active-idxs]
   (if active-idxs
     (let [nodes (:nodes model)]
       (doseq [i active-idxs] (own-rate! model (nodes (long i))))
       (doseq [i active-idxs] (blend-node! model (nodes (long i)))))
     (do
       (doseq [node (:nodes model)] (own-rate! model node))
       (doseq [i (:order model)] (blend-node! model (nth (:nodes model) i)))))))

(defn- update-cusum!
  "Update per-node/channel two-sided CUSUM accumulators on Anscombe residuals
  of the projected issued rate, standardized by max(1, dispersion) ^
  :cusum-disp-power, after predictions are made and before learning. Channels
  with fewer than :cusum-warmup prior observations are skipped. On an alarm
  set the timestamped regime flag and strength=1 for that channel and reset
  both accumulators."
  [model active-idxs ys bin]
  (let [cfg (:config model)
        C (long (:channels cfg))
        k (double (:cusum-k cfg))
        h (double (:cusum-h cfg))
        warmup (long (:cusum-warmup cfg))
        nodes (:nodes model)]
    (dotimes [slot (count active-idxs)]
      (let [node (nodes (long (nth active-idxs slot)))
            ^doubles y (aget ys slot)
            ^doubles lam (:calib-pred node)
            ^doubles sp (:cusum-pos node)
            ^doubles sn (:cusum-neg node)
            ^longs flags (:regime-flag node)
            ^doubles strength (:regime-strength node)
            ^doubles obs-count (:obs node)
            ^doubles disp (:disp node)
            dpos (double (:cusum-disp-power cfg))]
        (dotimes [c C]
          (let [pred (Math/max 0.0 (aget lam c))
                yc (aget y c)
                dscale (Math/pow (Math/max 1.0 (aget disp c)) dpos)
                resid (/ (* 2.0 (- (Math/sqrt (+ yc 0.375))
                                   (Math/sqrt (+ pred 0.375))))
                         dscale)
                sp' (Math/max 0.0 (+ (aget sp c) resid (- k)))
                sn' (Math/max 0.0 (+ (aget sn c) (- resid) (- k)))]
            (if (< (aget obs-count c) (double warmup))
              nil
              (if (or (>= sp' h) (>= sn' h))
                (do
                  (aset flags c bin)
                  (aset strength c 1.0)
                  (aset sp c 0.0)
                  (aset sn c 0.0))
                (do
                  (aset sp c sp')
                  (aset sn c sn'))))))))))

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
  ^double [node ^long c ^double raw-p cfg]
  (let [edges (:calib-edges cfg)
        K (count edges)
        ^doubles cal-n (:cal-n node)
        ^doubles cal-pos (:cal-pos node)
        scale (aget ^doubles (:cal-scale node) c)
        shrink (double (:calib-shrink cfg))
        b (edge-bin edges K raw-p)
        off (* (long c) K)
        centers (mapv (fn [i]
                        (* 0.5 (+ (if (zero? i) 0.0 (double (nth edges (dec i))))
                                  (double (nth edges i)))))
                      (range K))
        est (mapv (fn [i]
                    (let [ni (* scale (aget cal-n (+ off i)))
                          pi (* scale (aget cal-pos (+ off i)))
                          raw (if (= i b) raw-p (nth centers i))]
                      (/ (+ pi (* shrink raw)) (max 1e-12 (+ ni shrink)))))
                  (range K))
        ws (mapv (fn [i] (+ shrink (* scale (aget cal-n (+ off i))))) (range K))]
    (double (nth (ac/isotonic est ws) b))))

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
   (let [cfg (:config model)
         C (long (:channels cfg))
         S (count (:decays cfg))
         sc (* S C)
         nodes (:nodes model)
         index (:index model)
         n (count nodes)
         active-ids (:active opts)
         sparse? (some? active-ids)
         active-idxs
         (if sparse?
           (let [seeds
                 (loop [xs active-ids acc []]
                   (if (seq xs)
                     (let [id (first xs)
                           idx (index id)]
                       (when-not (some? idx)
                         (throw (ex-info "unknown active node id" {:id id})))
                       (recur (next xs) (conj acc (long idx))))
                     acc))
                 seeds (loop [xs (keys obs) acc seeds]
                         (if (seq xs)
                           (recur (next xs) (conj acc (long (index (first xs)))))
                           acc))]
             ;; expand to all descendant children so absent children get zero
             ;; observations and their rates/child sums stay fresh (matching
             ;; dense blending and predict-rates)
             (loop [stack seeds seen (long-array n) out (transient [])]
               (if (seq stack)
                 (let [i (long (peek stack))
                       stack (pop stack)]
                   (if-not (zero? (aget seen i))
                     (recur stack seen out)
                     (do
                       (aset seen i 1)
                       (let [^ints ch (:child-idx (nth nodes i))
                             nch (alength ch)
                             stack (loop [k 0 st stack]
                                     (if (< k nch)
                                       (recur (inc k) (conj st (long (aget ch k))))
                                       st))]
                         (recur stack seen (conj! out i))))))
                 (persistent! out))))
           (vec (range n)))
         active-idxs (if sparse?
                       (let [rank (:rank model)]
                         (vec (sort-by (fn [i] (aget ^ints rank (long i))) active-idxs)))
                       active-idxs)
         m (count active-idxs)
         pos (when sparse? (into {} (map-indexed (fn [slot idx] [idx slot]) active-idxs)))
         zeros (double-array C)
         ys (object-array m)
         _ (dotimes [slot m] (aset ys slot zeros))
         _ (doseq [[id arr] obs]
             (let [idx (index id)]
               (when (or (nil? pos) (contains? pos idx))
                 (aset ys (if sparse? (long (get pos idx)) (long idx)) arr))))
         rho0 (double (:forget cfg))
         level0 (double (:level-discount cfg))
         cusum? (boolean (:cusum-enabled cfg))
         cusum-forget (double (:cusum-forget cfg))
         cusum-level (double (:cusum-level-discount cfg))
         cusum-decay (double (:cusum-decay cfg))
         regime-eps 1.0e-3
         ^doubles rho-c (double-array C)
         ^doubles level-c (double-array C)
         decays (:decays cfg)]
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
     (predict-all! model (when sparse? active-idxs))
     (fill-issued! model (if sparse? active-idxs (:order model)))
     (when cusum?
       (update-cusum! model active-idxs ys bin))
     ;; learn each active node from fixed inputs into its own arrays
     (let [se (loop [slot 0 se 0.0]
                (if (< slot m)
                  (let [node (nodes (long (nth active-idxs slot)))
                        ^doubles y (aget ys slot)
                        ^doubles rs (when cusum? (:regime-strength node))
                        _ (dotimes [c C]
                            (let [s (if rs (Math/min 1.0 (aget rs c)) 0.0)]
                              (aset rho-c c (if (pos? s)
                                              (- rho0 (* s (- rho0 cusum-forget)))
                                              rho0))
                              (aset level-c c (if (pos? s)
                                                (- level0 (* s (- level0 cusum-level)))
                                                level0))))
                        rho-max (loop [c 0 mx rho0]
                                  (if (< c C)
                                    (recur (inc c) (max mx (aget rho-c c)))
                                    mx))
                        ^doubles own (:lam-own node)
                        ^doubles r (:r node)
                        ^doubles alpha (:alpha node)
                        ^doubles sa (:sa node)
                        ^doubles ta (:ta node)
                        ^ints src (:src node)
                        k (long (:k node))
                        ^doubles smu (:smu node)
                        ^doubles tmu (:tmu node)
                        ^doubles mu (:mu node)
                        ^doubles ybar (:ybar node)
                        ^doubles obs-count (:obs node)]
                    (let [^doubles frac (:frac node)]
                      (dotimes [c C]
                        (aset obs-count c (+ (aget obs-count c) 1.0))
                        (when (> (Math/abs (- (aget y c) (Math/rint (aget y c)))) 1e-9)
                          (aset frac c 1.0))
                        (aset r c (/ (aget y c) (Math/max 1e-9 (aget own c))))))
                    ;; baseline E step (per-channel local level reset)
                    (dotimes [c C]
                      (let [lr (aget level-c c)]
                        (aset smu c (+ (* lr (aget smu c)) (* (aget r c) (aget mu c))))
                        (aset tmu c (+ (* lr (aget tmu c)) 1.0))))
                    ;; source E steps
                    (dotimes [j k]
                      (let [^doubles sh (:h (nth nodes (aget src j)))
                            joff (* j sc)]
                        (dotimes [q sc]
                          (let [hq (aget sh q)]
                            (aset ta (+ joff q) (+ (* rho-max (aget ta (+ joff q))) hq))
                            (when (not= hq 0.0)
                              (dotimes [c C]
                                (let [rc (aget rho-c c)
                                      idx (+ (* (long c) k sc) joff q)]
                                  (aset sa idx (+ (* rc (aget sa idx))
                                                  (* (aget r c) (aget alpha idx) hq))))))))))
                    ;; running mean
                    (dotimes [c C]
                      (let [rc (aget rho-c c)]
                        (aset ybar c (+ (* rc (aget ybar c)) (* (- 1.0 rc) (aget y c))))))
                    ;; outcome-driven exceedance calibration and residual
                    ;; quantiles for coverage, from the pre-update prediction
                    (when (:calib? cfg)
                      (let [^doubles cal-n (:cal-n node)
                            ^doubles cal-pos (:cal-pos node)
                            ^doubles cal-scales (:cal-scale node)
                            ^doubles frac (:frac node)
                            edges (:calib-edges cfg)
                            K (count edges)
                            rho-cal (double (:calib-forget cfg))
                            ^doubles lam (:calib-pred node)
                            ^doubles disp (:disp node)]
                        (dotimes [c C]
                          ;; only fractional channels use the exceedance table
                          (when (> (aget frac c) 0.5)
                            (let [raw-p (raw-p-any (Math/max 0.0 (aget lam c)) (aget disp c))
                                  b (edge-bin edges K raw-p)
                                  off (* (long c) K)
                                  o (if (> (aget y c) 0.0) 1.0 0.0)
                                  s (* rho-cal (aget cal-scales c))
                                  s (if (< s 1e-100)
                                      (do
                                        (dotimes [i K]
                                          (aset cal-n (+ off i) (* s (aget cal-n (+ off i))))
                                          (aset cal-pos (+ off i) (* s (aget cal-pos (+ off i)))))
                                        (aset cal-scales c 1.0)
                                        1.0)
                                      (do (aset cal-scales c s) s))
                                  inv (/ 1.0 s)]
                              (aset cal-n (+ off b) (+ (aget cal-n (+ off b)) inv))
                              (aset cal-pos (+ off b) (+ (aget cal-pos (+ off b)) (* o inv))))))))
                    (when (:coverage? cfg)
                      (let [^doubles hist (:res-hist node)
                            ^doubles scales (:res-scale node)
                            ^doubles totals (:res-total node)
                            nb (long (:cov-bins cfg))
                            elo (double (:cov-lo cfg))
                            ehi (double (:cov-hi cfg))
                            rho-res (double (:cov-forget cfg))
                            ^doubles lam (:calib-pred node)]
                        (dotimes [c C]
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
                            (aset totals c (+ (* rho-res (aget totals c)) 1.0))))))
                    ;; online quasi-Poisson dispersion from pre-update prediction
                    (let [^doubles disp (:disp node)
                          dmin (double (:disp-min cfg))
                          dmax (double (:disp-max cfg))
                          rmax (double (:disp-rate cfg))
                          rmin (double (:disp-rate-min cfg))
                          ^doubles lam (:calib-pred node)
                          ^doubles obs-c (:obs node)]
                      (dotimes [c C]
                        (let [pred (Math/max 0.0 (aget lam c))
                              yv (aget y c)
                              dev (- yv pred)
                              dep (if (> pred 1e-9)
                                    (/ (* dev dev) pred)
                                    (if (> yv 0.0) dmax 0.0))
                              eta (max rmin (min rmax (/ 1.0 (+ 10.0 (* 0.25 (aget obs-c c))))))
                              nv (+ (* (- 1.0 eta) (aget disp c)) (* eta dep))]
                          (aset disp c (Math/min dmax (Math/max dmin nv))))))
                    ;; bottom-up blend track record (only nodes with children)
                    (let [^ints ch (:child-idx node)
                          nch (alength ch)]
                      (when (pos? nch)
                        (let [^doubles lm-ch (:lam-ch node)
                              ^doubles lo (:loss-own node)
                              ^doubles lc (:loss-ch node)
                              ^doubles kappa (:kappa node)
                              ^doubles sk (:sk node)
                              ^doubles tk (:tk node)
                              rb (double (:blend-forget cfg))
                              wp (double (:prior-weight cfg))
                              obs-ch (double-array C)]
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
                            (aset kappa c (/ (+ (* wp 1.0) (aget sk c))
                                             (+ (* wp 1.0) (aget tk c))))))))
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
               ^doubles h (:h node)]
           (dotimes [s S]
             (let [d (double (nth decays s))
                   off (* s C)]
               (dotimes [c C]
                 (aset h (+ off c)
                       (+ (* d (aget h (+ off c))) (* (- 1.0 d) (aget y c)))))))))
       ;; refresh only active nodes; decay regime strength after using it and
       ;; record this bin so skipped updates decay lazily
       (doseq [i active-idxs]
         (let [node (nodes (long i))]
           (refresh-node! model node)
           (when cusum?
             (let [^doubles rs (:regime-strength node)
                   ^longs lasts (:regime-last node)]
               (dotimes [c C]
                 (let [v (* cusum-decay (aget rs c))]
                   (aset rs c (if (< v regime-eps) 0.0 v))
                   (aset lasts c bin)))))))
       (assoc model
              :bin bin
              :stats (-> (:stats model)
                         (update :bins inc)
                         (update :se + se)
                         (update :points + (* m C))))))))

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
        ^ints src (:src node)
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
        ^ints src (:src node)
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
  including each node's children) into node :calib-pred arrays, matching
  predict-rates without allocating projection copies or a result map."
  [model idxs]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        max-growth (double (:max-growth cfg))
        cap (double (:max-branching cfg))]
    (doseq [i idxs]
      (let [node (nodes (long i))
            k (long (:k node))
            ^ints src (:src node)
            ^doubles alpha (:alpha node)
            ^doubles mu (:mu node)
            ^doubles ybar (:ybar node)
            ^ints ch (:child-idx node)
            nch (alength ch)
            ^doubles out (:calib-pred node)
            ^doubles kappa (:kappa node)
            ^doubles lo (:loss-own node)
            ^doubles lc (:loss-ch node)]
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
                share (/ total (Math/max 1e-9 (aget ybar c)))
                over? (> share cap)
                f (if over? (/ cap share) 1.0)
                mu-c (if over?
                       (+ (aget mu c) (* (- share cap) (aget ybar c)))
                       (aget mu c))
                own (loop [j 0 acc mu-c]
                      (if (< j k)
                        (let [^doubles sh (:h (nodes (aget src j)))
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
                own (Math/min (Math/max 0.0 own) growth-cap)]
            (if (zero? nch)
              (aset out c own)
              (let [cs (loop [j 0 acc 0.0]
                         (if (< j nch)
                           (let [^doubles cl (:calib-pred (nodes (aget ch j)))]
                             (recur (inc j) (+ acc (aget cl c))))
                           acc))
                    l1 (aget lo c)
                    l2 (aget lc c)
                    widx (/ l2 (+ l1 l2 1e-12))
                    b (* (aget kappa c) cs)
                    v (+ (* widx own) (* (- 1.0 widx) b))]
                (aset out c (Math/min (Math/max 0.0 v) growth-cap))))))))))

(defn predict-rates
  "Projected one-step-ahead rates for every node, map id -> double-array,
  blending each parent's own rate with kappa * sum of children's rates by
  recent accuracy (children before parents). With `ids`, only those nodes
  and their child closure are evaluated, so sparse streaming work does not
  scan the whole lattice."
  ([model] (predict-rates model nil))
  ([model ids]
   (let [cfg (:config model)
         C (long (:channels cfg))
         sc (* (count (:decays cfg)) C)
         nodes (:nodes model)
         n (count nodes)
         max-growth (double (:max-growth cfg))
         index (:index model)
         wanted (when (some? ids)
                  (let [vs (vec (distinct (map (fn [id]
                                                 (or (index id)
                                                     (throw (ex-info "predict-rates requested unknown node id" {:id id}))))
                                               ids)))]
                    vs))
         memo (java.util.HashMap.)
         rate-of
         (fn rate-of [i]
           (let [i (int i)
                 cached (.get memo i)]
             (if (some? cached)
               cached
               (let [node (nodes i)
                     projected (project-node model node)
                     own (own-rate-projected model node projected C sc max-growth)
                     ^ints ch (:child-idx node)
                     nch (alength ch)
                     out
                     (if (zero? nch)
                       own
                       (let [^doubles kappa (:kappa node)
                             ^doubles lo (:loss-own node)
                             ^doubles lc (:loss-ch node)
                             ^doubles ybar (:ybar node)
                             res (double-array C)]
                         (dotimes [c C]
                           (let [cs (loop [j 0 acc 0.0]
                                      (if (< j nch)
                                        (let [^doubles cl (rate-of (aget ch j))]
                                          (recur (inc j) (+ acc (aget cl c))))
                                        acc))
                                 l1 (aget lo c) l2 (aget lc c)
                                 widx (/ l2 (+ l1 l2 1e-12))
                                 b (* (aget kappa c) cs)
                                 v (+ (* widx (aget own c)) (* (- 1.0 widx) b))
                                 cap (* max-growth (+ 1.0 (aget ybar c)))]
                             (aset res c (Math/min (Math/max 0.0 v) cap))))
                         res))]
                 (.put memo i out)
                 out))))]
     (if wanted
       (into {} (for [i wanted] [(:id (nodes i)) (rate-of i)]))
       (into {} (for [i (range n)] [(:id (nodes i)) (rate-of i)]))))))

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
                                      (let [^ints ch (:child-idx (first ns))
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
                 :let [^ints ch (:child-idx node)]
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
          new-ta (double-array (* k1 sc))
          ^ints old-src (:src node)
          new-src (int-array k1)]
      (dotimes [c C]
        (System/arraycopy old-alpha (+ (* c old-row)) new-alpha (+ (* c new-row)) old-row)
        (System/arraycopy old-sa (+ (* c old-row)) new-sa (+ (* c new-row)) old-row))
      (System/arraycopy old-ta 0 new-ta 0 (alength old-ta))
      (System/arraycopy old-src 0 new-src 0 (alength old-src))
      (aset new-src k0 (int (get (:index model) parent-id)))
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
                           (update :parents (fn [ps] (vec (sort (conj (set ps) parent-id)))))))
              pnode' (if (id-present? (:children pnode) child-id)
                       pnode
                       (let [kids (vec (sort (conj (set (:children pnode)) child-id)))]
                         (assoc pnode
                                :children kids
                                :child-idx (int-array (keep #(get (:index model) %) kids)))))
              nodes' (mapv (fn [i nd]
                             (cond
                               (= i pidx) pnode'
                               (= i cidx) cnode'
                               :else nd))
                           (range) nodes)
              model' (apply-order model nodes')]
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
   (let [cfg (:config model)
         C (long (:channels cfg))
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
         dmin (double (:disp-min cfg))
         dmax (double (:disp-max cfg))
         cov-nb (long (:cov-bins cfg))
         cov-elo (double (:cov-lo cfg))
         cov-ehi (double (:cov-hi cfg))
         cov-qlo (double (:cov-qlo cfg))
         cov-qhi (double (:cov-qhi cfg))
         cov-cmin (double (:cov-min cfg))]
     (into {}
           (for [node forecast-nodes]
             (let [id (:id node)
                   ^doubles lam (get rates id)
                   ^doubles frac (:frac node)
                   samples (object-array C)]
               (dotimes [c C]
                 (let [^doubles disp (:disp node)
                       lam-c (Math/max 0.0 (aget lam c))
                       phi (Math/min dmax (Math/max dmin (aget disp c)))
                       integer? (< (aget frac c) 0.5)
                       raw-p (raw-p-any lam-c phi)
                       q (if (and (not integer?) (:calib? cfg))
                           (calibrated-p-any node c raw-p cfg)
                           raw-p)
                       q (Math/min 0.999999 (Math/max 1e-6 q))
                       arr (double-array sims)]
                   (dotimes [k sims]
                     (let [draw
                           (if integer?
                             (if (> phi (+ 1.0 1e-9))
                               (m/neg-binomial! g lam-c phi)
                               (if (<= lam-c 0.0)
                                 0.0
                                 (let [base (double (m/poisson! g lam-c))
                                       s (Math/sqrt phi)
                                       v (Math/max 0.0 (+ lam-c (* s (- base lam-c))))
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
                                         (Math/max 0.0 (m/gamma! g shape scale)))))))))]
                       (aset arr k (double draw))))
                   (aset samples c arr)))
               (let [means (double-array C)
                     p-any (double-array C)
                     lo (double-array C)
                     hi (double-array C)
                     ^doubles hist (:res-hist node)
                     ^doubles scales (:res-scale node)
                     ^doubles totals (:res-total node)]
                 (dotimes [c C]
                   (let [^doubles a (aget samples c)
                         s (loop [k 0 acc 0.0]
                             (if (< k sims) (recur (inc k) (+ acc (aget a k))) acc))
                         any (loop [k 0 cnt 0]
                               (if (< k sims) (recur (inc k) (if (pos? (aget a k)) (inc cnt) cnt)) cnt))
                         sorted (java.util.Arrays/copyOf a (int sims))
                         _ (java.util.Arrays/sort sorted)
                         off (* (long c) cov-nb)
                         sc (aget scales c)
                         tot (aget totals c)]
                     (aset means c (/ s (double sims)))
                     (aset p-any c (/ (double any) (double sims)))
                     (if (and (:coverage? cfg) (>= tot cov-cmin))
                       (let [qlo (hist-quantile hist off sc tot cov-nb cov-elo cov-ehi cov-qlo)
                             qhi (hist-quantile hist off sc tot cov-nb cov-elo cov-ehi cov-qhi)
                             lam-c (Math/max 0.0 (aget lam c))
                             l (Math/max 0.0 (Math/expm1 (+ (Math/log1p lam-c) qlo)))
                             h (Math/max 0.0 (Math/expm1 (+ (Math/log1p lam-c) qhi)))]
                         (aset lo c (Math/min l h))
                         (aset hi c (Math/max l h)))
                       (do
                         (aset lo c (aget sorted (quot sims 10)))
                         (aset hi c (aget sorted (quot (* 9 sims) 10)))))))
                 [id (cond-> {:mean means :p-any p-any :lo lo :hi hi}
                       samples? (assoc :samples (vec (map #(aget samples %) (range C)))))])))))))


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
                             ^ints ch (:child-idx node)
                             ^ints src (:src node)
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
        ^ints src (:src node)
        ^doubles alpha (:alpha node)
        ^doubles mu (:mu node)
        ^doubles ybar (:ybar node)
        ^ints ch (:child-idx node)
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
  "One simulated count for node/channel at effective `rate` `lam-c`."
  ^double [model node ^long c ^double lam-c g]
  (let [cfg (:config model)
        ^doubles disp (:disp node)
        dmin (double (:disp-min cfg))
        dmax (double (:disp-max cfg))
        phi (Math/min dmax (Math/max dmin (aget disp c)))
        integer? (< (aget ^doubles (:frac node) c) 0.5)
        lam-c (Math/max 0.0 lam-c)
        raw-p (raw-p-any lam-c phi)
        q (if (and (not integer?) (:calib? cfg))
            (calibrated-p-any node c raw-p cfg)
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
        decays (:decays cfg)
        output-ids (set (map :id forecast-nodes))
        output-idxs (filterv (fn [idx] (contains? output-ids (:id (nth nodes idx)))) order)
        hs (object-array n)
        rates (object-array n)
        ys (object-array n)
        shocks (object-array n)
        levels (object-array n)
        totals (object-array n)
        paths (when paths? (object-array n))
        _ (doseq [idx order]
            (aset hs idx (double-array sc))
            (aset rates idx (double-array C))
            (aset ys idx (double-array C))
            (aset shocks idx (double-array C))
            (aset levels idx (double-array C)))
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
      (doseq [idx order]
        (let [node (nth nodes idx)
              ^doubles hdst (aget hs idx)
              ^doubles hsrc (:h node)
              ^doubles lv (aget levels idx)
              ^doubles sh (aget shocks idx)
              ^doubles yb (:ybar node)]
          (System/arraycopy hsrc 0 hdst 0 sc)
          (dotimes [c C] (aset lv c 0.0))
          (if (pos? shock-sd-base)
            (dotimes [c C]
              (let [sd (* shock-sd-base
                          (Math/sqrt (/ shock-volume
                                        (+ shock-volume (Math/max 0.0 (aget yb c))))))]
                (aset sh c (Math/exp (- (* sd (m/normal! g)) (* 0.5 sd sd))))))
            (dotimes [c C] (aset sh c 1.0)))))
      (dotimes [t horizon]
        (when (pos? level-noise)
          (doseq [idx order]
            (let [^doubles lv (aget levels idx)]
              (dotimes [c C] (aset lv c (+ (aget lv c) (* step (m/normal! g))))))))
        (doseq [idx order]
          (sim-node-rate! model idx hs rates C sc max-growth max-branching))
        (let [half-var (* 0.5 step step (double (inc t)))]
          (doseq [idx order]
            (let [node (nth nodes idx)
                  ^doubles r (aget rates idx)
                  ^doubles y (aget ys idx)
                  ^doubles sh (aget shocks idx)
                  ^doubles lv (aget levels idx)]
              (dotimes [c C]
                (let [lf (if (pos? level-noise)
                           (Math/exp (- (aget lv c) half-var))
                           1.0)
                      eff (* (aget r c) (aget sh c) lf)]
                  (aset y c (draw-sim-count model node c eff g)))))))
        (doseq [idx order]
          (let [^doubles h (aget hs idx)
                ^doubles y (aget ys idx)]
            (dotimes [sidx S]
              (let [d (double (nth decays sidx))
                    off (* sidx C)]
                (dotimes [c C]
                  (aset h (+ off c)
                        (+ (* d (aget h (+ off c))) (* (- 1.0 d) (aget y c)))))))))
        (doseq [idx output-idxs]
          (let [^doubles y (aget ys idx)
                ^objects tot (aget totals idx)
                ^objects pp (when paths? (aget paths idx))]
            (dotimes [c C]
              (let [^doubles ta (aget tot c)]
                (aset ta s (+ (aget ta s) (aget y c))))
              (when pp
                (let [^doubles pa (aget pp c)]
                  (aset pa (+ (* s horizon) t) (aget y c)))))))))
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
       (forecast-multistep model (assoc opts :horizon (long horizon)))))))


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
            ^ints src (:src node)
            k (long (:k node))
            ksc (* k sc)
            [^doubles msum ^doubles mwt] (acc! mu-acc kind C)]
        (dotimes [c C]
          (let [yb (aget ybar c)]
            (when (> yb 1e-9)
              (let [wt (/ (aget tmu c) (+ (aget tmu c) w))]
                (aset msum c (+ (aget msum c) (* wt (/ (aget mu c) yb))))
                (aset mwt c (+ (aget mwt c) wt)))
              (let [floor (+ 1e-6 (* 0.1 yb))]
                (dotimes [j k]
                  (let [[^doubles ssum ^doubles swt]
                        (acc! sh-acc [kind (nth (:kinds node) j)] (* C sc))
                        ^doubles sybar (:ybar (nth nodes (aget src j)))]
                    (dotimes [q sc]
                      (let [i (+ (* (long c) ksc) (* (long j) sc) q)
                            sb (Math/max (aget sybar (rem q C)) floor)
                            t (aget ta (+ (* (long j) sc) q))
                            wt (/ t (+ t (* w sb)))
                            g (+ (* (long c) sc) q)]
                        (aset ssum g (+ (aget ssum g)
                                        (* wt (/ (* (aget alpha i) sb) yb))))
                        (aset swt g (+ (aget swt g) wt))))))))))))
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
        mdl (create structure cfg pool)
        old-index (:index old)
        old-nodes (:nodes old)
        new-nodes (:nodes mdl)
        carried-double
        [:h :ybar :mu :smu :tmu :kappa :sk :tk :loss-own :loss-ch :disp
         :obs :cal-pred :cal-n :cal-pos :cal-scale :frac :res-hist :res-scale
         :res-total :cusum-pos :cusum-neg :regime-strength]
        carried-long [:regime-flag :regime-last]]
    (doseq [node new-nodes]
      (when-let [prev-idx (get old-index (:id node))]
        (let [prev (nth old-nodes prev-idx)]
          (doseq [k carried-double]
            (when-let [from (get prev k)]
              (when-let [to (get node k)]
                (when (and (instance? double-array-class from)
                           (instance? double-array-class to)
                           (= (alength ^doubles from) (alength ^doubles to)))
                  (System/arraycopy ^doubles from 0 ^doubles to 0 (alength ^doubles from))))))
          (doseq [k carried-long]
            (when-let [from (get prev k)]
              (when-let [to (get node k)]
                (when (and (instance? long-array-class from)
                           (instance? long-array-class to)
                           (= (alength ^longs from) (alength ^longs to)))
                  (System/arraycopy ^longs from 0 ^longs to 0 (alength ^longs from))))))
          (let [k-old (long (:k prev))
                k-new (long (:k node))
                old-j (zipmap (:sources prev) (range))]
            (doseq [j (range k-new)]
              (when-let [j0 (get old-j (nth (:sources node) j))]
                (let [j0 (long j0)
                      j (long j)]
                  (doseq [arr [:alpha :sa]]
                    (let [^doubles from (get prev arr)
                          ^doubles to (get node arr)]
                      (dotimes [c C]
                        (System/arraycopy from (+ (* (long c) k-old sc) (* j0 sc))
                                          to (+ (* (long c) k-new sc) (* j sc)) sc))))
                  (System/arraycopy ^doubles (:ta prev) (* j0 sc)
                                    ^doubles (:ta node) (* j sc) sc))))))))
    (refresh! (merge mdl (select-keys old [:bin :stats])))))
