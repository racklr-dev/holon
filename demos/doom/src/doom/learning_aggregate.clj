(ns doom.learning-aggregate
  "Shard aggregation, pooled learning diagnostics, goal-block summaries and
  artifact emission for the separate learning-r2 Doom evaluation."
  (:require [clojure.java.io :as io]
            [doom.hierarchy-aggregate :as hagg]
            [doom.hierarchy-eval-common :refer [write-edn! mean-of]]
            [doom.learning-common :as lc]
            [doom.learning-report :as report]
            [doom.rfn-eval :as rfn]
            [doom.shared-util :as shared]
            [holon.telemetry :as telemetry]))

(defn- rows-for [rows arm sid]
  (filter #(and (= arm (:arm %)) (= sid (:scenario %))) rows))

(defn- arm-summaries [rows sids]
  (into {}
        (map (fn [arm]
               [arm (into {}
                          (for [sid sids]
                            [sid (rfn/summarize-rows
                                  (vec (rows-for rows arm sid)))]))])
             lc/arms)))

(defn- frozen-comparisons [summaries sids frozen]
  (into {}
        (for [arm lc/arms]
          [arm (into {}
                     (for [sid sids]
                       [sid (rfn/compare-frozen
                             (get-in summaries [arm sid]) sid frozen)]))])))

(defn- paired-seed-diffs [flat hier]
  (vec (for [seed lc/seeds
             :let [f (get-in flat [:per-seed seed :mean-reward])
                   h (get-in hier [:per-seed seed :mean-reward])]
             :when (and (some? f) (some? h))]
         (- (double h) (double f)))))

(defn- arm-comparison [summaries sid]
  (let [flat (get-in summaries [lc/flat-arm sid] {})
        hier (get-in summaries [lc/hierarchy-arm sid] {})
        diffs (paired-seed-diffs flat hier)
        boot (shared/paired-bootstrap-diffs diffs)]
    {:flat-mean (double (:mean-reward flat 0.0))
     :hierarchy-mean (double (:mean-reward hier 0.0))
     :diff (double (:mean boot 0.0))
     :ci-lo (:lo boot) :ci-hi (:hi boot)
     :paired-diffs diffs
     :flat-reached (long (:reached flat 0))
     :hierarchy-reached (long (:reached hier 0))
     :flat-n (long (:n flat 0))
     :hierarchy-n (long (:n hier 0))}))

(defn- mean-field [rows path]
  (let [vs (vec (keep #(get-in % path) rows))]
    (when (seq vs)
      (mean-of (reduce + 0.0 (map double vs)) (count vs)))))

(defn- block-entry [rs]
  {:n (count rs)
   :mean-reward (mean-field rs [:reward])
   :reached (count (filter :reached? rs))
   :mean-steps (mean-field rs [:steps])
   :mean-prediction-accuracy
   (mean-field rs [:diagnostics :tm-prediction-accuracy])
   :mean-total-drive (mean-field rs [:diagnostics :mean-total-drive])
   :mean-curiosity-bonus (mean-field rs [:diagnostics :mean-curiosity-bonus])
   :mean-credit-reward (mean-field rs [:diagnostics :mean-credit-reward])})

(defn- block-curves [rows]
  (into (sorted-map)
        (for [[b rs] (sort-by key (group-by :block rows))]
          [b (block-entry rs)])))

(defn- goal-block-entry [gs]
  (let [n (count gs)
        total (fn [k] (reduce + 0 (map #(long (get % k 0)) gs)))
        steps (total :steps)
        gls (total :goal-level-steps)]
    {:episodes n
     :mean-active-ids (mean-of (total :active-ids) n)
     :mean-archived-ids (mean-of (total :archived-ids) n)
     :mean-goal-levels-final (mean-of (total :goal-levels) n)
     :mean-sdr-bits-final (mean-of (total :sdr-bits-total) n)
     :mean-peak-goal-levels (mean-of (total :peak-goal-levels) n)
     :max-peak-goal-levels (long (reduce max 0
                                         (map #(long (:peak-goal-levels % 0)) gs)))
     :mean-goal-levels-step (mean-field gs [:mean-goal-levels-step])
     :mean-sdr-bits-step (mean-field gs [:mean-sdr-bits-step])
     :max-peak-sdr-bits (long (reduce max 0
                                      (map #(long (:peak-sdr-bits % 0)) gs)))
     :goal-level-step-fraction (if (pos? steps) (/ (double gls) (double steps)) 0.0)}))

(defn- goal-block-stats [srows]
  (let [gs (vec (keep #(get-in % [:diagnostics :hierarchy :goal-blocks])
                      srows))]
    (when (seq gs)
      (goal-block-entry gs))))

(defn- scenario-diagnostics [srows]
  (let [base {:learning-diagnostics
              (telemetry/learning-diagnostics srows lc/diag-opts)
              :runtime (rfn/aggregate-runtime-diagnostics srows)
              :block-curves (block-curves srows)}
        hierarchy? (= lc/hierarchy-arm (:arm (first srows)))
        base (if hierarchy?
               (assoc base :hierarchy
                      (hagg/aggregate-hierarchy-diagnostics srows))
               base)
        gb (when hierarchy? (goal-block-stats srows))]
    (cond-> base gb (assoc :goal-blocks gb))))

(defn- build-diagnostics [rows sids]
  (into {}
        (for [arm lc/arms]
          [arm (into {}
                     (for [sid sids]
                       [sid (scenario-diagnostics
                             (vec (rows-for rows arm sid)))]))])))

(def ^:private arm-configs
  {lc/flat-arm {:hierarchy nil :episode-reset? true
                :apical-input-size 0 :goal-blocks false}
   lc/hierarchy-arm {:hierarchy {:enabled? true :min-basin-size 1}
                     :episode-reset? true :apical-input-size 16
                     :goal-blocks true}})

(def ^:private adoption-note
  {:adopted? false :status :evaluation-only
   :note "Informational controlled run; no default/adoption change."})

(defn- protocol-map [shards]
  {:schema-version 1
   :protocol :learning-r2
   :arms lc/arms
   :seeds lc/seeds
   :scenarios lc/scenarios
   :episodes lc/episodes
   :block-size lc/block-size
   :frozen-reference lc/frozen-path
   :runtime-mode
   "persistent per scenario/seed; terminal soft reset, sidecar reset on fresh episode"
   :arm-configs arm-configs
   :learning-diagnostics-opts lc/diag-opts
   :scenario-hashes (into {} (for [s shards]
                               [(:scenario s) (:config-hash s)]))
   :adoption adoption-note})

(defn- provenance-map [commit shard-commit]
  {:schema-version 1
   :protocol :learning-r2
   :source-commit commit
   :shard-commit shard-commit
   :frozen-v5-path lc/frozen-path
   :evidence :separate-learning-r2-evaluation
   :note "Run in a clean committed working tree; latency/run timings are informational."})

(defn- summary-map [summaries comparisons arm-cmp]
  {:schema-version 1
   :protocol :learning-r2
   :seeds lc/seeds
   :episodes lc/episodes
   :block-size lc/block-size
   :arms summaries
   :frozen-v5-path lc/frozen-path
   :frozen-comparisons comparisons
   :arm-comparisons arm-cmp
   :adoption {:adopted? false :status :evaluation-only
              :note "Informational controlled run; no default/adoption change."}})

(defn aggregate-rows
  "Pure aggregation over shard maps; returns artifacts map."
  [shards opts]
  (let [rows (vec (map rfn/normalize-diagnostic-row (mapcat :rows shards)))
        frozen (hagg/read-frozen)
        sids (vec (sort-by name (distinct (map :scenario rows))))
        summaries (arm-summaries rows sids)
        comparisons (frozen-comparisons summaries sids frozen)
        arm-cmp (into {} (for [sid sids]
                           [sid (arm-comparison summaries sid)]))
        diagnostics (build-diagnostics rows sids)
        summary (summary-map summaries comparisons arm-cmp)
        protocol (protocol-map shards)
        provenance (provenance-map (:commit opts) (:shard-commit opts))]
    {:rows rows :summary summary :diagnostics diagnostics
     :protocol protocol :provenance provenance}))

(defn aggregate
  [shards-dir out-dir & {:keys [commit shard-commit]}]
  (let [shards (shared/read-edn-dir shards-dir)
        res (aggregate-rows shards {:commit commit :shard-commit shard-commit})
        {:keys [rows summary diagnostics protocol provenance]} res]
    (write-edn! (str out-dir "/summary.edn") summary)
    (write-edn! (str out-dir "/diagnostics.edn") diagnostics)
    (write-edn! (str out-dir "/protocol.edn") protocol)
    (write-edn! (str out-dir "/provenance.edn") provenance)
    (shared/write-jsonl! (str out-dir "/episodes.jsonl") rows)
    (io/make-parents (str out-dir "/report.md"))
    (spit (str out-dir "/report.md")
          (report/learning-report-md summary diagnostics commit))
    {:rows (count rows) :summary summary :diagnostics diagnostics}))
