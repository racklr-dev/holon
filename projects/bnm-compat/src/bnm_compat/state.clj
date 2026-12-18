(ns bnm-compat.state
  "Wrapper state, daily event/coverage ingestion, weekly bin learning,
  exposure normalization, restructure scheduling and period-eve forecast
  registration over the Holon lattice."
  (:require [bnm-compat.adapter :as adapter]
            [bnm-compat.outlook :as outlook]
            [bnm.events :as ev]
            [bnm.geo :as geo]
            [bnm.series :as series]
            [bnm.structure :as structure]
            [bnm.time :as t]
            [holon.lattice.model :as lat]
            [holon.lattice.track :as htrack]))

(defn- bin-days [w] (get-in w [:config :bin-days]))

(defn- fresh-routing []
  (java.util.HashMap.))

(defn routing-model
  "Lightweight routing/exposure/volume map that bnm.series normalizes
  against. Nodes are the structure nodes, as in a bnm model's index."
  [w]
  {:config (:config w)
   :structure (:structure w)
   :index (:index w)
   :nodes (get-in w [:structure :nodes])
   :bin (:bin w)
   :exposure (:exposure w)
   :volumes (:volumes w)
   :routes (or (:compat/routes w) (fresh-routing))})

(defn create
  ([] (create {}))
  ([config]
   (let [cfg (adapter/merge-config config)
         st (structure/build (structure/volumes) (:structure-opts config {}))
         lattice (-> (lat/create (adapter/annotate-structure st)
                                 (adapter/holon-config cfg))
                     (assoc :bin nil))]
     {:config cfg
      :structure st
      :index (adapter/structure-index st)
      :bin nil
      :pending {}
      :exposure {}
      :volumes nil
      :stats {:bins 0 :sq-log-err 0.0 :sq-log-err-base 0.0 :points 0.0}
      :calibration nil
      :spread nil
      :track nil
      :pool nil
      :lattice lattice
      :saved nil
      :compat/routes (fresh-routing)})))

(defn- restructure*
  [w]
  (let [vols (series/volumes {:config (:config w)
                              :bin (:bin w)
                              :volumes (:volumes w)})
        st (structure/build vols (get-in w [:config :structure-opts] {}))
        lattice (-> (lat/restructure (:lattice w)
                                     (adapter/annotate-structure st))
                    (assoc :bin (:bin w)))]
    (assoc w
           :structure st
           :index (adapter/structure-index st)
           :lattice lattice
           :pool (:pool lattice)
           :compat/routes (fresh-routing))))

(defn restructure
  "Rebuilds the structure from recent volumes, keeping what was learned."
  [w]
  (restructure* w))

(defn- scale-records [recs k]
  (mapv (fn [r] (assoc r 6 (* k (double (nth r 6))))) recs))

(defn- covered
  "A bin's input by-source read through the days each source covered:
  source covering every day as it is, fewer than min-days absent, between
  scaled up by days missed; a source with no coverage is taken to cover
  every day."
  [by-source coverage bin-days min-days]
  (reduce-kv (fn [acc source days]
               (let [n (count days)]
                 (cond (>= n bin-days) acc
                       (< n min-days) (dissoc acc source)
                       (contains? acc source)
                       (update acc source scale-records (/ (double bin-days) n))
                       :else acc)))
             by-source (or coverage {})))

(defn- observe-bin!
  "Normalize one bin's raw records via bnm.series and feed the Holon model.
  Returns [wrapper observations]."
  [w b by-source]
  (let [rm0 (series/with-volumes (routing-model w) b)
        [rm obs] (series/observations rm0 b by-source)
        e (reduce + 0.0 (vals (:exposure rm)))
        scale (double (get-in w [:config :scale]))
        unit (if (pos? e) (/ scale e) 1.0)
        lattice (lat/observe! (:lattice w) b obs {:unit unit})
        C (count adapter/channels)
        n (count (get-in w [:structure :nodes]))]
    [(-> w
         (assoc :bin b
                :exposure (:exposure rm)
                :volumes (:volumes rm)
                :lattice lattice
                :compat/routes (:routes rm))
         (update :stats #(-> %
                             (update :bins inc)
                             (update :points + (* n C)))))
     obs]))

(defn- learn-bin
  [w b]
  (let [raw (get-in w [:pending b] {})
        by-source (covered (dissoc raw :coverage) (:coverage raw) (bin-days w)
                           (get-in w [:config :min-coverage-days] 3))
        [w obs] (observe-bin! w b by-source)
        w (update w :pending dissoc b)
        st (htrack/observe (adapter/eval-state w) b obs)
        w (assoc w
                 :track (:track st)
                 :calibration (:calibration st)
                 :spread (:spread st))
        every (get-in w [:config :restructure-every] 4)]
    (if (and (pos? every)
             (zero? (mod (inc (get-in w [:stats :bins])) every)))
      (restructure* w)
      w)))

(defn- forecast-on-eve
  "On a period's eve, keep the period outlook for live scoring."
  [w]
  (if (outlook/period-eve? w)
    (outlook/register w (outlook/outlook w {:horizon (htrack/period-bins
                                                      (adapter/eval-state w))
                                            :sims (get-in w [:config :register-sims] 100)
                                            :seed (:bin w)
                                            :min-rate 0.0}))
    w))

(defn advance
  "Learns every complete bin before `b`, empty ones included, forecasting
  each period on its eve as it passes it."
  [w b]
  (let [start (if (:bin w)
                (inc (:bin w))
                (or (some-> (:pending w) keys seq (->> (apply min))) b))]
    (reduce (fn [w bin] (forecast-on-eve (learn-bin w bin)))
            w (range start b))))

(defn add-events
  "Adds a batch of normalized events from `source`. Returns the model."
  [w source events]
  (let [bd (bin-days w)
        last-bin (:bin w)
        sector #(when (contains? geo/sectors %) %)
        w (reduce (fn [w {:keys [date a1 s1 a2 s2 adm n] :as e}]
                    (let [b (t/bin-of (t/day date) bd)
                          c (ev/channel e)]
                      (if (or (nil? c) (nil? a1) (and last-bin (<= b last-bin)))
                        w
                        (update-in (cond-> w
                                     (when-let [cov (get-in w [:pending b :coverage source])]
                                       (not (contains? cov date)))
                                     (update-in [:pending b :coverage] dissoc source))
                                   [:pending b source] (fnil conj [])
                                   [a1 (sector s1) a2 (sector s2)
                                    (when (and adm (geo/province? adm)) adm)
                                    c (double (or n 1))]))))
                  w events)
        newest (some->> (keys (:pending w)) seq (apply max))]
    (if newest (advance w newest) w)))

(defn add-coverage
  "Records that `source` covered `days` (yyyymmdd). Returns the model."
  [w source days]
  (let [bd (bin-days w)
        last-bin (:bin w)
        w (reduce (fn [w d]
                    (let [b (t/bin-of (t/day d) bd)
                          legacy? (and (seq (get-in w [:pending b source]))
                                       (nil? (get-in w [:pending b :coverage source])))]
                      (if (or (and last-bin (<= b last-bin)) legacy?)
                        w
                        (update-in w [:pending b :coverage source]
                                   (fnil conj (sorted-set)) d))))
                  w days)
        newest (some->> (keys (:pending w)) seq (apply max))]
    (if newest (advance w newest) w)))

(defn flush-bins
  "Learns from every buffered bin, including the newest, incomplete one."
  [w]
  (if-let [newest (some->> (keys (:pending w)) seq (apply max))]
    (advance w (inc newest))
    w))
