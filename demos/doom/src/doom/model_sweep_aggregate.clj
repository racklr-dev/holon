(ns doom.model-sweep-aggregate
  "Shard aggregation, diagnostics and artifact emission for the separate
  model-size sweep."
  (:require [doom.hierarchy-aggregate :as hagg]
            [doom.hierarchy-eval-common :as common]
            [doom.learning-aggregate :as lagg]
            [doom.model-sweep-common :as sc]
            [doom.model-sweep-report :as report]
            [doom.rfn-eval :as rfn]
            [doom.shared-util :as shared]
            [holon.telemetry :as telemetry]))

(def ^:private adoption-map
  {:adopted? false :status :evaluation-only
   :note "Informational controlled sweep; no default/adoption change."})

(defn- subset [rows label sid]
  (filterv #(and (= label (:arm %)) (= sid (:scenario %))) rows))

(defn- present-specs [rows]
  (let [labels (set (map :arm rows))]
    (vec (for [variant sc/all-variant-order
               kind sc/arm-kinds
               :let [label (sc/arm-label variant kind)]
               :when (contains? labels label)]
           {:variant variant :kind kind :label label}))))

(defn- summary-for [rows spec sids]
  (let [label (:label spec)]
    [label (into {}
                 (for [sid sids]
                   [sid (rfn/summarize-rows (subset rows label sid))]))]))

(defn- all-summaries [rows specs sids]
  (reduce (fn [m spec]
            (let [[label summary] (summary-for rows spec sids)]
              (assoc m label summary)))
          {} specs))

(defn- frozen-all [summaries specs sids frozen]
  (reduce (fn [m spec]
            (let [label (:label spec)]
              (assoc m label
                     (reduce (fn [sm sid]
                               (assoc sm sid (rfn/compare-frozen
                                              (get-in summaries [label sid])
                                              sid frozen)))
                             {} sids))))
          {} specs))

(defn- paired-delta [{:keys [base new base-key new-key seeds]}]
  (let [base-v (mapv #(double (or (get-in base [:per-seed % :mean-reward]) 0.0))
                     seeds)
        new-v (mapv #(double (or (get-in new [:per-seed % :mean-reward]) 0.0))
                    seeds)
        boot (shared/paired-bootstrap new-v base-v)]
    {:diff (double (:mean boot 0.0))
     :ci-lo (double (:lo boot 0.0))
     :ci-hi (double (:hi boot 0.0))
     :paired-diffs (mapv - new-v base-v)
     base-key (double (:mean-reward base 0.0))
     new-key (double (:mean-reward new 0.0))}))

(defn- variant-baseline [summaries spec sids opts]
  (let [label (:label spec)
        base-variant (:baseline-variant opts :medium)
        base-label (sc/arm-label base-variant (:kind spec))
        base (get-in summaries [base-label])]
    (when base
      (into {}
            (for [sid sids]
              [sid (paired-delta
                    {:base (get-in base [sid])
                     :new (get-in summaries [label sid])
                     :base-key :baseline-mean
                     :new-key :variant-mean
                     :seeds (:seeds opts)})])))))

(defn- baseline-comparisons [summaries specs sids opts]
  (let [base-variant (:baseline-variant opts :medium)]
    (into {}
          (keep (fn [spec]
                  (when-not (= base-variant (:variant spec))
                    (when-let [d (variant-baseline summaries spec sids opts)]
                      [(:label spec) d]))))
          specs)))

(defn- hierarchy-flat-comparisons [summaries specs sids seeds]
  (into {}
        (for [variant (distinct (map :variant specs))
              :let [flat-label (sc/arm-label variant :flat)
                    hier-label (sc/arm-label variant :hierarchy)
                    variant-map (get summaries hier-label)
                    flat-map (get summaries flat-label)]
              :when (and variant-map flat-map)]
          [variant (into {}
                         (for [sid sids]
                           [sid (paired-delta
                                 {:base (get-in flat-map [sid])
                                  :new (get-in variant-map [sid])
                                  :base-key :flat-mean
                                  :new-key :hierarchy-mean
                                  :seeds seeds})]))])))

(defn- scenario-diagnostics [srows spec]
  (let [hier? (= :hierarchy (:kind spec))
        diag {:learning-diagnostics
              (telemetry/learning-diagnostics srows sc/diag-opts)
              :runtime (rfn/aggregate-runtime-diagnostics srows)}
        gb (when hier? (lagg/goal-block-stats srows))
        extra (when hier?
                (cond-> {:hierarchy
                         (hagg/aggregate-hierarchy-diagnostics srows)}
                  gb (assoc :goal-blocks gb)))]
    (merge diag extra)))

(defn- all-diagnostics [rows specs sids]
  (into {}
        (for [spec specs
              :let [label (:label spec)]]
          [label (into {}
                       (for [sid sids]
                         [sid (scenario-diagnostics
                               (subset rows label sid) spec)]))])))

(defn- protocol-map [shards specs opts]
  (cond->
   {:schema-version 1
    :protocol :model-size-sweep
    :phase (:phase opts)
   :variants (into {} (for [v (distinct (map :variant specs))]
                        [v (get sc/variants v)]))
   :arms (mapv :label specs)
   :seeds (:seeds opts)
   :episodes (:episodes opts)
   :block-size sc/block-size
   :frozen-reference sc/frozen-path
   :runtime-mode
   "persistent per scenario/seed; terminal soft reset, sidecar reset on fresh episode"
   :learning-diagnostics-opts sc/diag-opts
    :baseline-variant (:baseline-variant opts :medium)
    :scenario-hashes (into {} (for [s shards]
                                [(:scenario s) (:config-hash s)]))
    :adoption adoption-map}
   (:title opts) (assoc :title (:title opts))))

(defn- provenance-map [commit shard-commit opts]
  {:schema-version 1
   :protocol :model-size-sweep
   :phase (:phase opts)
   :source-commit commit
   :shard-commit shard-commit
   :frozen-v5-path sc/frozen-path
   :seeds (:seeds opts)
   :episodes (:episodes opts)
   :evidence :separate-model-size-sweep
   :note "Run in a clean committed working tree; latency/run timings are informational."})

(defn- summary-map [{:keys [summaries frozen baseline arm-cmp opts specs]}]
  (cond->
   {:schema-version 1
    :protocol :model-size-sweep
    :phase (:phase opts)
   :variants (into {} (for [v (distinct (map :variant specs))]
                        [v (get sc/variants v)]))
   :seeds (:seeds opts)
   :episodes (:episodes opts)
   :block-size sc/block-size
   :arms summaries
   :frozen-v5-path sc/frozen-path
   :frozen-comparisons frozen
    :baseline-comparisons baseline
    :baseline-variant (:baseline-variant opts :medium)
    :arm-comparisons arm-cmp
    :adoption adoption-map}
   (:title opts) (assoc :title (:title opts))))

(defn- build-sweep [{:keys [rows specs sids frozen opts]}]
  (let [seeds (:seeds opts)
        summaries (all-summaries rows specs sids)
        frozen-cmp (frozen-all summaries specs sids frozen)
        baseline (baseline-comparisons summaries specs sids opts)
        arm-cmp (hierarchy-flat-comparisons summaries specs sids seeds)
        diagnostics (all-diagnostics rows specs sids)]
    {:summary (summary-map {:summaries summaries :frozen frozen-cmp
                            :baseline baseline :arm-cmp arm-cmp
                            :opts opts :specs specs})
     :diagnostics diagnostics}))

(defn aggregate-rows [shards opts]
  (let [rows (vec (map rfn/normalize-diagnostic-row (mapcat :rows shards)))
        opts (assoc opts
                    :seeds (vec (or (:seeds opts) sc/screening-seeds))
                    :episodes (long (or (:episodes opts) sc/screening-episodes))
                    :phase (or (:phase opts) :screening)
                    :baseline-variant (keyword
                                       (or (:baseline-variant opts) :medium)))
        specs (present-specs rows)
        sids (vec (sort-by name (distinct (map :scenario rows))))
        {:keys [summary diagnostics]}
        (build-sweep {:rows rows :specs specs :sids sids
                      :frozen (hagg/read-frozen) :opts opts})]
    {:rows rows :summary summary :diagnostics diagnostics
     :protocol (protocol-map shards specs opts)
     :provenance (provenance-map (:commit opts) (:shard-commit opts) opts)}))

(defn aggregate
  [shards-dir out-dir & {:keys [commit shard-commit seeds episodes phase
                                title baseline-variant]}]
  (let [res (aggregate-rows (shared/read-edn-dir shards-dir)
                            {:commit commit :shard-commit shard-commit
                             :seeds seeds :episodes episodes
                             :phase (some-> phase keyword)
                             :title title
                             :baseline-variant (some-> baseline-variant keyword)})
        {:keys [rows summary diagnostics protocol provenance]} res]
    (common/write-eval-artifacts!
     out-dir
     {:summary summary :diagnostics diagnostics :protocol protocol
      :provenance provenance :rows rows
      :report (report/report-md summary diagnostics commit)})
    {:rows (count rows) :summary summary :diagnostics diagnostics}))
