(ns bnm-compat.outlook
  "Outlook, registered-forecast scoring, drivers and connections over the
  compat wrapper, delegating model prediction to the Holon lattice and
  evaluation/calibration to the generic Holon evaluation helpers."
  (:require [augur.calibrate :as pcal]
            [augur.math :as m]
            [bnm-compat.adapter :as adapter]
            [bnm.geo :as geo]
            [bnm.ontology :as ont]
            [holon.lattice.calibrate :as cal]
            [holon.lattice.eval :as heval]
            [holon.lattice.model :as lat]
            [holon.lattice.track :as htrack]))

(defn forecast-lattice
  "The wrapper's Holon model with the current spread attached to its config
  (for learned forecast shock scales) and :bin aligned with the wrapper."
  [w]
  (-> (:lattice w)
      (assoc :bin (:bin w))
      (assoc-in [:config :spread] (or (:spread w) {}))))

(defn run-forecast
  "Holon posterior-predictive forecast for the wrapper. Passes :workers
  through when given in opts or config so Phase 4 parallel forecasting
  (whose default is the machine's core count, capped by Holon) can slot in
  without changing facade semantics."
  [w {:keys [workers] :as opts}]
  (let [workers (or workers
                    (get-in w [:config :workers]))
        opts (if (some? workers) (assoc opts :workers workers) opts)]
    (lat/forecast (forecast-lattice w) opts)))

(defn outlook
  ([w] (outlook w {}))
  ([w {:keys [horizon sims seed levels min-rate workers]
       :or {horizon 13 sims 50 seed 1
            levels #{:local :country :subregion :region :world}
            min-rate 0.5}}]
   (let [fc (run-forecast w {:horizon horizon :sims sims :seed seed
                             :samples? true :workers workers})
         lattice (:lattice w)
         nodes (get-in lattice [:nodes])
         tr (:track w)
         eopts (adapter/eval-options-merged)
         spread-mode (get-in w [:config :spread-mode])
         spread (:spread w)]
     (vec
      (for [node nodes
            :let [id (:id node)
                  kind (geo/kind id)
                  level-name (get adapter/level-names (:level node))]
            :when (levels level-name)
            [c ch] (map-indexed vector adapter/channels)
            :let [samples (get-in fc [id :samples c])
                  raw (double-array (map #(double (aget ^doubles samples %))
                                         (range sims)))
                  _ (java.util.Arrays/sort raw)
                  recent (* (double horizon) (aget ^doubles (:ybar node) c))
                  {:keys [last stratum p-clim p-hist]}
                  (htrack/baseline tr id c horizon recent kind ch eopts)
                  xs (vec (cal/widen-by spread-mode spread [kind ch stratum] raw))
                  mean (/ (reduce + xs) (double sims))]
            :when (>= (max recent mean) min-rate)
            :let [p (heval/escalation-p (double-array xs) last horizon eopts)]]
        {:node id
         :name (adapter/label id)
         :kind kind
         :level level-name
         :channel ch
         :recent recent
         :last last
         :expected mean
         :low (m/quantile (double-array xs) 0.1)
         :median (m/quantile (double-array xs) 0.5)
         :high (m/quantile (double-array xs) 0.9)
         :stratum stratum
         :p-escalate p
         :sims sims
         :p-cal (pcal/calibrate (:calibration w) [ch stratum] p cal/probability)
         :p-clim p-clim
         :p-hist p-hist
         :bin (:bin w)
         :horizon horizon})))))

(defn register
  "The wrapper keeping `rows` as the forecast of the period they cover."
  [w rows]
  (let [st (htrack/register (adapter/eval-state w) rows)]
    (assoc w :track (:track st))))

(defn period-eve?
  [w]
  (htrack/period-eve? (adapter/eval-state w)))

(defn record
  [w]
  (htrack/record (adapter/eval-state w)))

(defn risks
  [outlook & {:keys [channel n] :or {channel :violence n 20}}]
  (->> outlook
       (filter #(= channel (:channel %)))
       (sort-by #(- (or (:p-cal %) (:p-escalate %))))
       (take n)
       vec))

(defn connections*
  "Strongest influences on node `id`, channel index `c`, from a Holon model:
  rows {:source :kind :scale :channel :alpha :share} sorted by share."
  [lattice id c]
  (let [cfg (:config lattice)
        C (long (or (:channels cfg) 6))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes lattice)
        index (:index lattice)
        i (get index id)
        node (when (some? i) (nth nodes i))]
    (when node
      (let [k (long (:k node))
            alpha ^doubles (:alpha node)
            ybar ^doubles (:ybar node)
            srcs (:sources node)
            kinds (:kinds node)
            ybar-of (fn [source-id]
                      (let [j (get index source-id)]
                        (when (some? j)
                          (:ybar (nth nodes j)))))]
        (->> (for [j (range k)
                   s (range S)
                   c2 (range C)
                   :let [a (aget alpha (+ (* (long c) k sc) (* (long j) sc)
                                          (* (long s) C) c2))
                         sbar (if-let [^doubles yb (ybar-of (nth srcs j))]
                                (aget yb c2)
                                0.0)
                         yv (aget ybar c)]]
               {:source (nth srcs j)
                :kind (nth kinds j)
                :scale (get [:fast :slow] s s)
                :channel (get adapter/channels c2)
                :alpha a
                :share (/ (* a sbar) (Math/max 1e-9 yv))})
             (sort-by (comp - :share)))))))

(defn connections
  [w id channel & {:keys [n] :or {n 10}}]
  (vec (take n (connections* (:lattice w) id (ont/channel-index channel)))))
