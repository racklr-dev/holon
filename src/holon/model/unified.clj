(ns holon.model.unified
  "Unified streaming loop: a hybrid token predictor (TM + readout, delta memory,
  optional GLA expert, optional controller) feeding scope discovery, a
  runtime lattice, controller active-set routing, lattice forecasts, emergent
  parent features, forecast-ledger scoring and online calibration.

  Each token step:
  1. the hybrid issues a mixture over the next token; if a controller is
     configured only the selected experts contribute, and internal sweeps
     scale with predictive uncertainty;
  2. on learning steps the hybrid experts and pool update;
  3. the token's surprise drives the controller's persistent-surprise growth
     policy; when it triggers, scope discovery force-allocates a fresh
     fine/coarse scope pair (new structure on surprise);
  4. the token's SDR is passed to the scope runtime, which discovers or
     allocates fine and coarse scopes, links them (including new
     coarse/fine associations), and observes the token's surprise (plus TM
     burst rate when the lattice has two channels) with sparse active-node
     updates;
  5. the controller routes the active lattice nodes for the current scope,
     emergent parent features feed the sweep/forecast budget, and a Monte
     Carlo lattice forecast is issued for those nodes and checked when that
     scope is next observed;
  6. a forecast-ledger entry for the hybrid top-1 prediction is issued and
     resolved, and an online calibrator tracks top-1 confidence.

  Sequence boundaries reset the TM state, GLA streaming state and token
  context; delta memory, pool, GLA expert, scope clusters, lattice nodes,
  ledger and calibrator persist across sequences."
  (:require [holon.columns.metrics :as metrics]
            [holon.columns.temporal-memory :as tm]
            [holon.controller :as ctl]
            [holon.lattice.calibrate :as cal]
            [holon.lattice.ledger :as ledger]
            [holon.lattice.model :as lat]
            [holon.lattice.routing :as routing]
            [holon.memory.gla :as gla]
            [holon.model.hybrid :as hybrid]
            [holon.scope.discover :as scope]
            [holon.scope.runtime :as srt]))

(defn make-unified
  "Options: :hybrid-opts (for holon.model.hybrid/make-hybrid),
  :scope-opts (for holon.scope.discover/make-scope), :lattice-cfg (for
  holon.lattice.model/create), :controller (defaults to the hybrid's
  controller or a fresh holon.controller/make-controller)."
  [{:keys [hybrid-opts scope-opts lattice-cfg controller]}]
  (let [ctrl (or controller (:controller hybrid-opts) (ctl/make-controller {}))
        hybrid (hybrid/make-hybrid (assoc (or hybrid-opts {}) :controller ctrl))]
    {:hybrid hybrid
     :runtime (srt/make-runtime scope-opts lattice-cfg)
     :controller ctrl
     :prev nil
     :ctx []
     :ledger (ledger/make-ledger)
     :calibrator (cal/make-calibrator {})
     :pending-forecasts {}
     :last-forecast nil
     :step 0
     :forecast-covered 0
     :forecast-total 0}))

(defn reset-sequence [u]
  (let [h (get-in u [:hybrid])]
    (cond-> (-> u
                (assoc :prev nil :ctx [])
                (assoc-in [:hybrid :tm] (tm/reset (:tm h))))
      (:gla h) (assoc-in [:hybrid :gla-state] (gla/init-stream-state (:gla h))))))

(defn- surprise-array
  "Observation vector for the lattice: channel 0 is token surprise; channel 1
  is TM burst rate when configured; remaining channels are zero."
  [model surprise burst]
  (let [C (long (get-in model [:config :channels] 1))
        a (double-array C)]
    (aset a 0 (double surprise))
    (when (>= C 2) (aset a 1 (double burst)))
    a))

(defn- argmax ^long [^doubles p]
  (let [n (alength p)]
    (loop [i 1 bi 0 bv (aget p 0)]
      (if (< i n)
        (if (> (aget p i) bv) (recur (inc i) i (aget p i)) (recur (inc i) bi bv))
        bi))))

(defn- resolve-pending
  "Check pending Monte Carlo forecasts for `node-ids` against the current
  surprise value. Returns updated pending map, covered count, total and sum
  of absolute interval errors."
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
  [{:keys [hybrid runtime controller ledger calibrator pending-forecasts step]
    :as u} x learn?]
  (let [V (long (:vocab hybrid))
        logv (Math/log (double (max 2 V)))
        [h' info] (hybrid/step-token hybrid (:prev u) (:ctx u) x learn?)
        surprise (double (:surprise info))
        norm-surprise (Math/min 1.0 (Math/max 0.0 (/ surprise logv)))
        prev-fc (:last-forecast u)
        forecast-miss? (if prev-fc
                         (let [^doubles lo (:lo prev-fc)
                               ^doubles hi (:hi prev-fc)]
                           (or (> surprise (aget hi 0)) (< surprise (aget lo 0))))
                         false)
        growth-signal (if forecast-miss? 1.0 norm-surprise)
        ^doubles mix (:mix info)
        p-top (loop [i 0 m 0.0]
                (if (< i (alength mix)) (recur (inc i) (max m (aget mix i))) m))
        pred-class (argmax mix)
        correct (long (:correct info))
        ;; forecast ledger + online calibration of top-1 confidence
        [ledger id] (ledger/issue! ledger {:prob (Math/min 1.0 (Math/max 0.0 p-top))
                                           :node "hybrid" :channel 0 :t step
                                           :meta {:pred pred-class :x x}})
        ledger (ledger/resolve! ledger id correct)
        calibrator (if learn? (cal/observe! calibrator p-top correct) calibrator)
        calibrated-confidence (cal/calibrate calibrator p-top)
        ;; persistent-surprise growth policy
        ctrl (if controller (ctl/note-surprise! controller growth-signal) controller)
        grow? (boolean (and learn? ctrl (ctl/should-grow? ctrl)))
        ctrl (if grow? (ctl/grow! ctrl) ctrl)
        ;; scope runtime + sparse lattice observation
        burst (metrics/burst-rate (:tm h'))
        sdr (nth (:symbols h') (long x))
        [rt info2] (if learn?
                     (let [model (get-in runtime [:model])]
                       (srt/observe! runtime sdr (surprise-array model surprise burst)
                                     {:force-new? grow?}))
                     [runtime nil])
        model (get-in rt [:model])
        path-ids (when info2 [(:node info2) (:coarse-node info2)])
        ;; resolve prior lattice forecasts for nodes revisited now
        resolved (if (and learn? (seq path-ids))
                   (resolve-pending pending-forecasts path-ids surprise)
                   {:pending pending-forecasts :covered 0 :total 0 :errors 0.0})
        fc-covered (+ (long (:forecast-covered u 0)) (long (:covered resolved)))
        fc-total (+ (long (:forecast-total u 0)) (long (:total resolved)))
        ;; active-node routing on the current path via the controller
        active-selection (when (and learn? (seq path-ids) ctrl)
                           (routing/active-nodes ctrl model path-ids))
        active-ids (if (and active-selection (seq (:selected active-selection)))
                     (vec (:selected active-selection))
                     path-ids)
        ;; emergent parent features and their disagreement raise the sweep
        ;; budget for the lattice forecast
        emergent (when (and learn? info2)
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
        sims (* 8 (long lattice-sweeps))
        forecast (when (and learn? (seq active-ids))
                   (lat/forecast model {:sims sims :seed (+ 1 (long step))
                                        :nodes active-ids}))
        pending' (if forecast
                   (merge (:pending resolved)
                          (into {} (map (fn [[node-id f]] [node-id f]) forecast)))
                   (:pending resolved))
        last-forecast (when (and forecast (seq active-ids))
                        (get forecast (first active-ids)))
        u' (assoc u
                  :hybrid (assoc h' :controller ctrl)
                  :controller ctrl
                  :runtime rt
                  :prev (long x)
                  :ctx (conj (:ctx u) (long x))
                  :ledger ledger
                  :calibrator calibrator
                  :pending-forecasts pending'
                  :last-forecast last-forecast
                  :step (inc (long step))
                  :forecast-covered fc-covered
                  :forecast-total fc-total)]
    [u' (assoc info
               :scope info2
               :normalized-surprise norm-surprise
               :lattice-surprise growth-signal
               :forecast-miss? forecast-miss?
               :burst-rate burst
               :sweeps (:sweeps info)
               :growth? grow?
               :calibrated-confidence calibrated-confidence
               :lattice-active active-ids
               :lattice-sweeps lattice-sweeps
               :emergent coarse-feat
               :forecast forecast
               :forecast-check {:covered (:covered resolved)
                                :total (:total resolved)
                                :errors (:errors resolved)
                                :pending (count pending')}
               :ledger-id id)]))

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
        ctrl (:controller u)]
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
             :calibrator-a (:a (:calibrator u))
             :forecast-coverage (if (pos? fc-total)
                                  (/ (double (:forecast-covered u 0)) (double fc-total))
                                  nil)
             :forecast-n fc-total
             :nodes (count (:nodes model))
             :coarse-scopes (scope/coarse-count sc)
             :fine-scopes (scope/fine-count sc)}}))
