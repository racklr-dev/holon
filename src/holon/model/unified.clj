(ns holon.model.unified
  "Unified streaming loop: a hybrid token predictor (TM + readout, delta memory,
  optional GLA expert, optional controller) feeding scope discovery, a
  runtime lattice, controller active-set routing, lattice forecasts, emergent
  parent features, forecast-ledger scoring and online calibration.

  Each token step:
  1. the hybrid issues a calibrated mixture over the next token; temperature
     comes from the previous emergent disagreement, normalized outcome
     surprise and growth state (not from forecast interval width or values;
     only coverage/miss resolution scores can feed growth), TM burst rate
     warms it, and the controller selects the active expert set and internal
     sweeps;
  2. on learning steps the hybrid experts, pool and calibrator update;
  3. the token's pre-observation scope path is resolved first, so any pending
     lattice forecast for that scope is checked against this token's surprise
     (never a forecast from a different scope); a miss or high normalized
     surprise drives the controller's persistent-surprise growth policy, and
     growth force-allocates a fresh scope pair;
  4. the scope runtime links fine/coarse scopes and observes the token's
     surprise (plus TM burst rate when two channels are configured) with
     sparse active-node updates that count only active children;
  5. the controller routes the top active lattice node(s) for this scope
     (default budget 1), emergent parent features feed the sweep/forecast
     budget, and a Monte Carlo lattice forecast is issued for those nodes and
     kept for later outcome scoring without being read back as state;
     emergent disagreement, the current normalized outcome surprise and growth
     set the next token mixture temperature;
  6. a forecast-ledger entry for the hybrid top-1 prediction is issued and
     resolved.

  Sequence boundaries reset the TM state, GLA streaming state and token
  context; delta memory, pool, GLA expert, scope clusters, lattice nodes,
  calibrator and ledger persist across sequences."
  (:require [holon.columns.temporal-memory :as tm]
            [holon.controller :as ctl]
            [holon.features.providers :as providers]
            [holon.lattice.calibrate :as cal]
            [holon.lattice.ledger :as ledger]
            [holon.lattice.model :as lat]
            [holon.lattice.routing :as routing]
            [holon.memory.gla :as gla]
            [holon.model.hybrid :as hybrid]
            [holon.numeric :as numeric]
            [holon.sdr :as sdr]
            [holon.scope.discover :as scope]
            [holon.scope.runtime :as srt]))

(defn make-unified
  "Options: :hybrid-opts (for holon.model.hybrid/make-hybrid),
  :scope-opts (for holon.scope.discover/make-scope), :lattice-cfg (for
  holon.lattice.model/create), :controller (defaults to the hybrid's
  controller or a fresh holon.controller/make-controller), :calibrator
  (defaults to a fresh holon.lattice.calibrate/make-calibrator),
  :lattice-max-active (controller budget for lattice forecast routing,
  default 1), :forecast-sims-per-sweep (Monte Carlo lattice forecast draws per
  controller sweep, default 64), :apical-input-size (optional shorthand for
  the hybrid TM apical input width, default 0 = off), :spatial-pooler
  (optional shorthand for the hybrid's holon.columns.spatial-pooler options;
  default nil leaves the random-SDR path bit-identical). When the TM apical
  width is positive, the unified loop supplies a compact SDR derived from the
  previous token and its scope/lattice path before processing the current
  token; it is reset per sequence. Optional :feature-providers is a sequence
  of holon.features.providers maps (default nil/off); provider bits augment
  scope/lattice SDR features and are forwarded to the hybrid apical path."
  [{:keys [hybrid-opts scope-opts lattice-cfg controller calibrator lattice-max-active
           apical-input-size spatial-pooler forecast-sims-per-sweep growth-mode
           feature-providers]}]
  (let [gm (or growth-mode :fresh)
        fps0 (providers/validate-providers feature-providers)
        _ (when-not (contains? #{:fresh :scale-preserving} gm)
            (throw (ex-info "unified :growth-mode must be :fresh or :scale-preserving"
                            {:growth-mode growth-mode})))
        fsp (or forecast-sims-per-sweep 64)
        _ (when-not (and (integer? fsp) (pos? (long fsp)))
            (throw (ex-info "unified :forecast-sims-per-sweep must be a positive integer"
                            {:forecast-sims-per-sweep forecast-sims-per-sweep})))
        sps (long fsp)
        hopts (cond-> (or hybrid-opts {})
                (some? apical-input-size) (assoc :apical-input-size apical-input-size)
                (some? spatial-pooler) (assoc :spatial-pooler spatial-pooler)
                (seq fps0) (assoc :feature-providers fps0))
        ctrl (or controller (:controller hopts) (ctl/make-controller {}))
        calib (or calibrator (:calibrator hopts) (cal/make-calibrator {}))
        hybrid (hybrid/make-hybrid (assoc hopts
                                         :controller ctrl
                                         :calibrator calib
                                         :burst-temperature? true))
        fps (:feature-providers hybrid)]
    (cond-> {:hybrid hybrid
     :runtime (srt/make-runtime scope-opts lattice-cfg)
     :controller ctrl
     :calibrator calib
     :lattice-max-active (long (or lattice-max-active 1))
     :forecast-sims-per-sweep sps
     :growth-mode gm
     :mix-temperature 1.0
     :prev nil
     :ctx []
     :apical-sdr (long-array 0)
     :ledger (ledger/make-ledger)
     :pending-forecasts {}
     :step 0
     :forecast-covered 0
     :forecast-total 0}
      (seq fps) (assoc :feature-providers fps))))

(defn reset-sequence [u]
  (let [h (get-in u [:hybrid])]
    (cond-> (-> u
                (assoc :prev nil :ctx [] :mix-temperature 1.0
                       :apical-sdr (long-array 0)
                       :pending-forecasts {})
                (assoc-in [:hybrid :tm] (tm/reset (:tm h))))
      (:gla h) (assoc-in [:hybrid :gla-state] (gla/init-stream-state (:gla h))))))

(defn- ^longs compact-apical-sdr
  "Compact apical SDR for the next token derived from state before it: the
  previous token symbol bits folded into `size`, plus the previous scope path
  (coarse/fine scope ids) when available."
  [^long size symbols prev-token info2]
  (if (<= size 0)
    (long-array 0)
    (let [bits (transient [])
          _ (when (some? prev-token)
              (doseq [b (vec (nth symbols (long prev-token)))]
                (conj! bits (mod (long b) size))))
          _ (when info2
              (let [path (:path info2)
                    c (first path)
                    f (second path)]
                (when (some? c) (conj! bits (mod (long c) size)))
                (when (some? f)
                  (conj! bits (mod (+ (long f) (quot (max 2 size) 2)) size)))))
          bits (persistent! bits)]
      (if (seq bits) (sdr/sdr bits) (long-array 0)))))

(defn- surprise-array
  "Observation vector for the lattice: channel 0 is token surprise; channel 1
  is TM burst rate when configured; remaining channels are zero."
  [model surprise burst]
  (let [C (long (get-in model [:config :channels] 1))
        a (double-array C)]
    (aset a 0 (double surprise))
    (when (>= C 2) (aset a 1 (double burst)))
    a))

(defn- resolve-pending
  "Check pending Monte Carlo forecasts for `node-ids` against the current
  surprise value. Only pending entries for these exact nodes are resolved,
  so a forecast from another scope is never compared with this token."
  [pending node-ids surprise]
  (reduce (fn [{:keys [pending covered total errors]} id]
            (if-let [forecast (get pending id)]
              (let [^doubles lo (:lo forecast)
                    ^doubles hi (:hi forecast)
                    ^doubles mean (:mean forecast)
                    v (double surprise)
                    covered? (and (>= v (aget lo 0)) (<= v (aget hi 0)))]
                {:pending (dissoc pending id)
                 :covered (+ (long covered) (if covered? 1 0))
                 :total (inc (long total))
                 :errors (+ (double errors) (Math/abs (- v (aget mean 0))))})
              {:pending pending :covered covered :total total :errors errors}))
          {:pending pending :covered 0 :total 0 :errors 0.0}
          node-ids))

(defn step!
  "Process one token `x` in the unified stream. Returns [unified' info]."
  [{:keys [hybrid runtime controller ledger pending-forecasts step] :as u} x learn?]
  (let [V (long (:vocab hybrid))
        logv (Math/log (double (max 2 V)))
        input-temp (double (:mix-temperature u 1.0))
        [h' info] (hybrid/step-token hybrid (:prev u) (:ctx u) x learn?
                                     {:mix-temperature input-temp
                                      :apical-sdr (:apical-sdr u)})
        surprise (double (:surprise info))
        norm-surprise (Math/min 1.0 (Math/max 0.0 (/ surprise logv)))
        ^doubles mix (:mix info)
        p-top (loop [i 0 m 0.0]
                (if (< i (alength mix)) (recur (inc i) (max m (aget mix i))) m))
        pred-class (numeric/argmax mix)
        correct (long (:correct info))
        ;; forecast ledger + online calibration of top-1 confidence is done in
        ;; the hybrid; the ledger entry records the issued mixture
        [ledger id] (ledger/issue! ledger {:prob (Math/min 1.0 (Math/max 0.0 p-top))
                                           :node "hybrid" :channel 0 :t step
                                           :meta {:pred pred-class :x x}})
        ledger (ledger/resolve! ledger id correct)
        calibrated-confidence (double (:calibrated-confidence info))
        burst (double (:burst-rate info))
        spatial-columns (:spatial-columns info)
        scope-width (long (or (get-in u [:runtime :scope :n]) 1))
        fps (:feature-providers u)
        prov-res (when (seq fps)
                   (providers/collect-features
                    fps
                    {:prev (:prev u) :ctx (:ctx u) :token (long x)
                     :tokens (conj (vec (:ctx u)) (long x))
                     :gla (get-in u [:hybrid :gla]) :step step}
                    scope-width))
        base-sdr (if (seq spatial-columns)
                   spatial-columns
                   (nth (:symbols h') (long x)))
        sdr (if prov-res (providers/merge-bits base-sdr (:bits prov-res)) base-sdr)
        st
        (if learn?
          (let [[_ preview-info] (srt/preview! runtime sdr)
                pre-path-ids [(:node preview-info) (:coarse-node preview-info)]
                resolved (resolve-pending pending-forecasts pre-path-ids surprise)
                forecast-miss? (and (pos? (long (:total resolved)))
                                    (< (long (:covered resolved)) (long (:total resolved))))
                growth-signal (if forecast-miss? 1.0 norm-surprise)
                ctrl (if controller
                       (ctl/note-surprise! controller growth-signal)
                       controller)
                grow? (boolean (and ctrl (ctl/should-grow? ctrl)))
                ctrl (if grow? (ctl/grow! ctrl) ctrl)
                [rt2 info2] (if grow?
                              (srt/force-grow! runtime sdr
                                               {:growth-mode (:growth-mode u :fresh)})
                              (srt/prepare! runtime sdr))
                model (get-in rt2 [:model])
                path-ids (vec (distinct [(:node info2) (:coarse-node info2)]))
                rt (srt/observe-model! rt2 info2
                                       (surprise-array model surprise burst))
                model (:model rt)
                active-selection (when (and (seq path-ids) ctrl)
                                   (routing/active-nodes
                                    (assoc ctrl :max-experts
                                           (long (:lattice-max-active u 1)))
                                    model path-ids))
                active-ids (if (and active-selection (seq (:selected active-selection)))
                             (vec (:selected active-selection))
                             path-ids)
                emergent (when info2
                           (lat/emergent-features model [(:coarse-node info2)]))
                coarse-feat (get emergent (:coarse-node info2))
                em-disagreement (if coarse-feat
                                  (let [^doubles d (:disagreement coarse-feat)]
                                    (loop [c 0 m 0.0]
                                      (if (< c (alength d))
                                        (recur (inc c) (max m (aget d c)))
                                        m)))
                                  0.0)
                lattice-unc (Math/min 1.0 (Math/max (double (:uncertainty info))
                                                    em-disagreement))
                lattice-sweeps (if ctrl (ctl/allocate-sweeps ctrl lattice-unc) 1)
                sims (* (long (:forecast-sims-per-sweep u 64))
                        (long lattice-sweeps))
                forecast (when (seq active-ids)
                           (lat/forecast model {:sims sims :seed (+ 1 (long step))
                                                :nodes active-ids}))
                pending' (if forecast
                           (merge (:pending resolved)
                                  (into {} (map (fn [[node-id f]] [node-id f]) forecast)))
                           (:pending resolved))
                temp-next
                (max 0.75
                     (min 2.0
                          (+ 1.0
                             (* 0.25 (Math/min 1.0 (Math/max 0.0 em-disagreement)))
                             (* 0.25 (Math/min 1.0 (Math/max 0.0 norm-surprise)))
                             (if grow? 0.2 0.0))))]
            {:rt rt :info2 info2 :ctrl ctrl :grow? grow?
             :forecast-miss? forecast-miss? :resolved resolved
             :active-ids active-ids :emergent coarse-feat
             :lattice-sweeps lattice-sweeps :forecast-sims sims :forecast forecast
             :pending pending' :temp-next temp-next
             :lattice-surprise growth-signal
             :fc-covered (+ (long (:forecast-covered u 0)) (long (:covered resolved)))
             :fc-total (+ (long (:forecast-total u 0)) (long (:total resolved)))})
          {:rt runtime :info2 nil :ctrl controller :grow? false
           :forecast-miss? false
           :resolved {:pending pending-forecasts :covered 0 :total 0 :errors 0.0}
           :active-ids nil :emergent nil :lattice-sweeps 1
           :forecast-sims nil :forecast nil
           :pending pending-forecasts :temp-next input-temp
           :lattice-surprise norm-surprise
           :fc-covered (long (:forecast-covered u 0))
           :fc-total (long (:forecast-total u 0))})
        {:keys [rt info2 ctrl grow? forecast-miss? resolved active-ids emergent
                lattice-sweeps forecast-sims forecast pending temp-next lattice-surprise
                fc-covered fc-total]} st
        h'' (assoc h' :controller ctrl :calibrator (:calibrator h'))
        apical-size (long (or (:apical-input-size h'') 0))
        next-apical (if (pos? apical-size)
                      (compact-apical-sdr apical-size (:symbols h'') (long x) info2)
                      (long-array 0))
        u' (assoc u
                  :hybrid h''
                  :controller ctrl
                  :calibrator (:calibrator h'')
                  :runtime rt
                  :prev (long x)
                  :ctx (conj (:ctx u) (long x))
                  :apical-sdr next-apical
                  :ledger ledger
                  :pending-forecasts pending
                  :mix-temperature temp-next
                  :step (inc (long step))
                  :forecast-covered fc-covered
                  :forecast-total fc-total)]
    [u' (cond-> (assoc info
               :scope info2
               :normalized-surprise norm-surprise
               :lattice-surprise lattice-surprise
               :forecast-miss? forecast-miss?
               :input-mix-temperature input-temp
               :next-mix-temperature temp-next
               :burst-rate burst
               :sweeps (:sweeps info)
               :growth? grow?
               :calibrated-confidence calibrated-confidence
               :lattice-active (or active-ids [])
               :lattice-sweeps lattice-sweeps
               :forecast-sims forecast-sims
               :emergent emergent
               :forecast forecast
               :forecast-check {:covered (:covered resolved)
                                :total (:total resolved)
                                :errors (:errors resolved)
                                :pending (count pending)}
               :ledger-id id)
          prov-res (assoc :feature-sources (:sources prov-res)
                          :feature-provider-diagnostics (:diagnostics prov-res)
                          :feature-bits (vec (:bits prov-res))))]))

(defn run
  "Train the unified loop online for `epochs` passes over `sequences`.
  Returns {:unified :stats} with mean loss, accuracy, active experts, node
  and scope counts, growths, sweeps, forecast coverage and ledger scores."
  [u sequences epochs]
  (let [[u stats]
        (reduce (fn [[u st] _]
                  (reduce (fn [[u st] seq]
                            (let [u (reset-sequence u)]
                              (reduce (fn [[u st] x]
                                        (let [[u' info] (step! u x true)]
                                          [u' (-> st
                                                  (update :loss + (:loss info))
                                                  (update :correct + (:correct info))
                                                  (update :active + (count (:selected info)))
                                                  (update :sweeps + (long (:sweeps info)))
                                                  (update :lattice-active + (count (:lattice-active info)))
                                                  (update :growths + (if (:growth? info) 1 0))
                                                  (update :n inc))]))
                                      [u st] seq)))
                          [u st] sequences))
                [u {:loss 0.0 :correct 0 :active 0 :sweeps 0 :lattice-active 0
                    :growths 0 :n 0}] (range epochs))
        n (max 1 (long (:n stats)))
        model (get-in u [:runtime :model])
        sc (get-in u [:runtime :scope])
        lscores (ledger/scores (:ledger u))
        fc-total (long (:forecast-total u 0))
        ctrl (:controller u)
        calibrator (:calibrator u)]
    {:unified u
     :stats {:loss (/ (:loss stats) (double n))
             :accuracy (/ (:correct stats) (double n))
             :mean-active (/ (:active stats) (double n))
             :mean-sweeps (/ (:sweeps stats) (double n))
             :mean-lattice-active (/ (:lattice-active stats) (double n))
             :growths (:growths stats)
             :controller-growths (long (:growths ctrl 0))
             :ledger-n (:n lscores)
             :ledger-brier (:mean-brier lscores)
             :calibrator-a (:a calibrator)
             :forecast-coverage (if (pos? fc-total)
                                  (/ (double (:forecast-covered u 0)) (double fc-total))
                                  nil)
             :forecast-n fc-total
             :nodes (count (:nodes model))
             :coarse-scopes (scope/coarse-count sc)
             :fine-scopes (scope/fine-count sc)}}))
