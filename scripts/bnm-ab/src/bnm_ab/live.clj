(ns bnm-ab.live
  "Live ingestion adapter for the bnm.train stream: reads binned weekly source
  records, maintains bnm.structure structures (initial first-year build plus
  yearly structure rebuilds at the same period boundaries as bnm.train),
  normalizes observations with bnm.series exposure EMA (rate 0.08, scale
  1000) and feeds holon.lattice.model (sparse active observe by default),
  issuing holon multi-step forecasts at the same origins as bnm.train."
  (:require [bnm-ab.lattice-adapter :as la]
            [bnm.events :as ev]
            [bnm.geo :as geo]
            [bnm.model :as bnm]
            [bnm.series :as series]
            [bnm.structure :as structure]
            [bnm.time :as t]
            [holon.lattice.model :as lat]
            [clojure.java.io :as io]
            [clojure.string :as str]))

(defn bin-records
  "Lazy seq of [bin records] from a binned TSV reader stream; records are
  [a1 s1 a2 s2 adm channel n]."
  [rdr]
  (letfn [(parse [line]
            (let [[b a1 s1 a2 s2 adm c n] (str/split line #"\t" -1)]
              [(parse-long b) a1 (not-empty s1) (not-empty a2) (not-empty s2)
               (not-empty adm) (parse-long c) (parse-double n)]))
          (step [lines]
            (lazy-seq
             (when-let [s (seq lines)]
               (let [b (first (parse (first s)))
                     [these more] (split-with #(str/starts-with? % (str b "\t")) s)]
                 (cons [b (mapv (comp vec rest parse) these)] (step more))))))]
    (step (line-seq rdr))))

(defn merged
  "Merges sources' [bin records] streams into [bin {source records}], one per
  bin from first to last, empty bins included (bnm.train semantics)."
  [by-source]
  (letfn [(step [b streams]
            (lazy-seq
             (let [live (filter (comp seq val) streams)]
               (when (seq live)
                 (let [here (into {} (for [[s xs] live
                                           :let [[b0 recs] (first xs)]
                                           :when (= b0 b)]
                                       [s recs]))
                       streams (into {} (for [[s xs] live]
                                          [s (if (= b (ffirst xs)) (rest xs) xs)]))]
                   (cons [b here] (step (inc b) streams)))))))]
    (let [start (apply min (keep (comp ffirst val) by-source))]
      (step start by-source))))

(defn open-stream
  "Opens {source reader} for `sources` under `data-dir` (bin files `<source>.tsv`
  or `<source>-<bins>.tsv`), returns [readers stream]."
  [data-dir sources bins]
  (let [readers (into {} (for [s sources]
                           [s (io/reader (str data-dir "/" s (when bins (str "-" bins)) ".tsv"))]))
        stream (->> (merged (into {} (for [[s r] readers] [s (bin-records r)]))))]
    [readers stream]))

(defn bin-year [b bin-days]
  (t/year-of-day (+ (* (long b) (long bin-days)) (quot (long bin-days) 2))))

(defn routing-model
  "Lightweight routing/exposure/volume model map that bnm.series/observations
  can normalize against without constructing a bnm model. `config` overrides
  bnm model defaults for :scale, :forget, :bin-days."
  ([structure] (routing-model structure {}))
  ([structure config]
   (let [cfg (merge bnm/defaults config)]
     {:config {:scale (double (:scale cfg))
               :forget (double (:forget cfg))
               :bin-days (long (:bin-days cfg))}
      :structure structure
      :index (into {} (map-indexed (fn [i n] [(:id n) i]) (:nodes structure)))
      :nodes (:nodes structure)
      :exposure {}
      :bin nil
      :volumes nil
      :routes (java.util.HashMap.)})))

(defn restructure-routing
  "Rebuild routing structure from rm's recency-weighted volumes, preserving
  exposure, volumes, bin and config; resets the route cache."
  [rm structure-opts]
  (let [structure (structure/build (series/volumes rm) structure-opts)]
    (assoc rm
           :structure structure
           :index (into {} (map-indexed (fn [i n] [(:id n) i]) (:nodes structure)))
           :nodes (:nodes structure)
           :routes (java.util.HashMap.))))

(defn observe-bin
  "Normalize raw bin `by-source` exactly as bnm.series/observations and feed
  it to holon model `hm`. Options: :sparse? true uses lat/observe! :active
  keys of observations (fallback dense on empty bins); false (default)
  observes densely with zeros for absent nodes matching bnm.model. Returns
  [hm' rm' obs]."
  [hm rm bin by-source {:keys [sparse?] :or {sparse? false}}]
  (let [rm (-> rm (assoc :bin bin) (series/with-volumes bin))
        [rm obs] (series/observations rm bin by-source)
        e (reduce + 0.0 (vals (:exposure rm)))
        scale (double (get-in rm [:config :scale] 1000.0))
        unit (if (pos? e) (/ scale e) 1.0)
        hm (if (and sparse? (seq obs))
             (lat/observe! hm bin obs {:active (vec (keys obs)) :unit unit})
             (lat/observe! hm bin obs {:unit unit}))]
    [hm rm obs]))

(defn drive
  "Drive holon over a sequence of [bin by-source] with routing model `rm`
  and holon model `hm`. Options: :every (nil for calendar-year periods or N
  bins), :restructure? true, :structure-opts, :sparse? true, :holon-config,
  :eval-from/:eval-to years (inclusive), :sims 64, :forecast? false,
  :store-forecast? false, :capture-ids? false. Dense zero updates by
  default (matching bnm.train); :sparse? true uses :active observe updates
  only. Returns {:model :routing :restructures :origins :bins-observed
  :obs-entries :origin-forecasts}."
  [hm rm stream {:keys [every restructure? structure-opts sparse?
                        eval-from eval-to sims forecast? store-forecast?
                        capture-ids? from]
                 :or {restructure? true sparse? false sims 64}}]
  (let [bin-days (get-in rm [:config :bin-days])
        year-of #(bin-year % bin-days)
        period-of (if every #(quot (long %) (long every)) year-of)
        label-of (fn [b] (if every (str/upper-case (t/date-str (* (long b) (long bin-days))))
                           (str (year-of b))))
        eval-from (if eval-from (long eval-from) -999999)
        eval-to (if eval-to (long eval-to) 999999)]
    (loop [stream (seq stream)
           hm hm rm rm
           period nil start nil
           restructures [] origins [] origin-forecasts []
           nbin 0 nent 0]
      (if-not stream
        {:model hm :routing rm :restructures (vec restructures)
         :origins (vec origins) :origin-forecasts origin-forecasts
         :bins-observed nbin :obs-entries nent}
        (let [[b by-source] (first stream)]
          (if (and from (< (year-of b) (long from)))
            (recur (next stream) hm rm period start restructures origins
                   origin-forecasts nbin nent)
            (let [p (period-of b)]
              (if (and period (not= p period))
                (let [[hm rm restructures origins origin-forecasts]
                      (let [year-changed? (or (not every)
                                              (not= (year-of b) (year-of start)))
                            [hm rm] (if (and restructure? year-changed?)
                                      [(la/restructure-holon hm (structure/build (series/volumes rm) structure-opts))
                                       (restructure-routing rm structure-opts)]
                                      [hm rm])
                            restructures (if (and restructure? year-changed?)
                                           (conj restructures {:bin b :year (year-of b)
                                                               :nodes (count (:nodes hm))})
                                           restructures)
                            horizon (count (take-while #(= p (period-of %)) (iterate inc b)))
                            label (label-of b)
                            live? (<= eval-from (year-of b) eval-to)
                            origin (cond-> {:period label :bin b :horizon horizon
                                            :last-learned-bin (:bin hm)
                                            :nodes (count (:nodes hm))
                                            :live? live?}
                                     capture-ids? (assoc :ids (mapv :id (:nodes hm))))
                            origins (if live? (conj origins origin) origins)
                            origin-forecasts
                            (if (and live? forecast?)
                              (let [fc (lat/forecast hm {:horizon horizon :sims sims
                                                         :seed p})]
                                (if store-forecast?
                                  (conj origin-forecasts {:origin origin :forecast fc})
                                  (conj origin-forecasts
                                        {:origin origin
                                         :nodes (count fc)
                                         :mean-sum (reduce + (for [[_ fm] fc]
                                                               (reduce + (vec (:mean fm)))))})))
                              origin-forecasts)]
                        [hm rm restructures origins origin-forecasts])]
                  ;; boundary processed; keep bin b for the observation branch
                  (recur stream hm rm p b restructures origins origin-forecasts
                         nbin nent))
                (let [[hm rm obs] (observe-bin hm rm b by-source {:sparse? sparse?})]
                  (recur (next stream) hm rm p (or start b) restructures origins
                         origin-forecasts (inc nbin) (+ nent (count obs))))))))))))

(defn first-year-volumes
  "Tally volumes over bins of the first year present in `stream` at or after
  `from-year`, returning [vols year]."
  [stream bin-days from-year]
  (let [year-of #(bin-year % bin-days)
        rows (drop-while #(< (year-of (first %)) (long (or from-year -999999)))
                         stream)]
    (when-let [first-row (first rows)]
      (let [y0 (year-of (first first-row))]
        [(reduce (fn [v [_ by-source]]
                   (reduce (fn [v [a s b t adm _ n]]
                             (structure/tally v a s b t adm n))
                           v (mapcat val by-source)))
                 (structure/volumes)
                 (take-while #(= y0 (year-of (first %))) rows))
         y0]))))

(defn run-train-stream
  "Two-pass bnm.train-like run over files in `data-dir`: reads the first
  year's volumes to build the initial structure, then replays the stream
  from `from` through `to`, restructuring yearly/at period boundaries and
  feeding holon. Options: :data-dir, :sources, :bins, :from year, :to year,
  :eval-from, :eval-to, :every, :sims, :holon-config, :structure-opts,
  :sparse?, :forecast?, :store-forecast?."
  [{:keys [data-dir sources bins from to eval-from eval-to every sims
           holon-config structure-opts sparse? forecast? store-forecast?
           capture-ids? config]
    :or {sources ["gdelt"] sparse? false}}]
  (let [sources (if (string? sources) (str/split sources #",") (vec sources))
        cfg (merge bnm/defaults config)
        structure-opts (or structure-opts (:structure-opts cfg) {})
        bin-days (long (:bin-days cfg))
        [r1 s1] (open-stream data-dir sources bins)
        [vols y0] (first-year-volumes s1 bin-days from)]
    (doseq [r (vals r1)] (.close ^java.io.Reader r))
    (when-not vols
      (throw (ex-info "no bins in stream at or after from" {:from from :data-dir data-dir})))
    (let [structure (structure/build vols structure-opts)
          hm (la/create-holon structure holon-config)
          rm (routing-model structure cfg)
          [r2 s2] (open-stream data-dir sources bins)
          year-of #(bin-year % bin-days)
          stream (->> s2
                      (drop-while #(< (year-of (first %)) (long (or from -999999))))
                      (take-while #(or (nil? to) (<= (year-of (first %)) (long to)))))]
      (try
        (let [res (drive hm rm stream
                         {:every (some-> every parse-long)
                          :restructure? true
                          :structure-opts structure-opts
                          :sparse? sparse?
                          :eval-from eval-from :eval-to eval-to
                          :sims (long (or sims 64))
                          :forecast? forecast?
                          :store-forecast? store-forecast?
                          :capture-ids? capture-ids?})]
          (assoc res :initial-year y0 :initial-nodes (count (:nodes structure))))
        (finally
          (doseq [r (vals r2)] (.close ^java.io.Reader r)))))))

(defn observation-digest
  "Deterministic digest of observation maps keyed by id/channel for checks."
  [obs]
  (reduce (fn [acc [id arr]]
            (+ acc (reduce + (map-indexed (fn [c v] (* (+ 1.0 c) (+ 1.0 (double v))))
                                         (vec arr)))))
          0.0 (sort-by key obs)))
