(ns doom.hierarchy-aggregate
  "Shard aggregation, hierarchy diagnostics pooling and artifact emission for
  the separate hierarchy Doom evaluation."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [doom.hierarchy :as hier]
            [doom.hierarchy-eval-common :as common :refer [mean-of add-maps
                                                           sum-path
                                                           int-sum-path
                                                           fractions]]
            [doom.hierarchy-report :as report]
            [doom.rfn-eval :as rfn]
            [doom.shared-util :as shared]
            [holon.telemetry :as telemetry]))

(defn- mix-structure [hrows]
  {:steps (int-sum-path hrows [:steps])
   :level-count-sum (int-sum-path hrows [:level-count-sum])
   :relational-steps (int-sum-path hrows [:relational-steps])
   :level2-steps (int-sum-path hrows [:level2-steps])
   :max-level-count (long (reduce max 0 (map #(long (:max-level-count % 0))
                                            hrows)))
   :active-level-counts (reduce #(add-maps %1 (:active-level-counts %2 {}))
                                {} hrows)
   :active-option-kinds (reduce #(add-maps %1 (:active-option-kinds %2 {}))
                                {} hrows)})

(defn- mix-precision [hrows]
  (let [ps (map :precision hrows)
        n (int-sum-path ps [:n])]
    {:n n
     :raw-sum (sum-path ps [:raw-sum])
     :effective-sum (sum-path ps [:effective-sum])
     :gate-sum (sum-path ps [:gate-sum])
     :positive-count (int-sum-path ps [:positive-count])
     :attenuation-sums (reduce #(add-maps %1 (:attenuation-sums %2 {}))
                               {} ps)}))

(defn- mix-confidence [hrows]
  (let [cs (map :confidence hrows)]
    {:n (int-sum-path cs [:n])
     :margin-sum (sum-path cs [:margin-sum])
     :efe-confidence-sum (sum-path cs [:efe-confidence-sum])
     :planning-uncertainty-sum (sum-path cs [:planning-uncertainty-sum])}))

(defn- mix-habitual [hrows]
  (let [hs (map :habitual hrows)]
    {:n (int-sum-path hs [:n])
     :confidence-sum (sum-path hs [:confidence-sum])
     :selectivity-sum (sum-path hs [:selectivity-sum])
     :gap-sum (sum-path hs [:gap-sum])
     :agree-count (int-sum-path hs [:agree-count])}))

(defn- mix-sojourn [hrows]
  (let [ss (map :sojourn hrows)]
    {:n (int-sum-path ss [:n])
     :sum (sum-path ss [:sum])
     :max (long (reduce max 0 (map #(long (:max % 0)) ss)))}))

(defn- event-map-totals [es]
  {:kind-counts (reduce #(add-maps %1 (:kind-counts %2 {})) {} es)
   :selected-option-kinds (reduce #(add-maps %1 (:selected-option-kinds %2 {}))
                                  {} es)
   :interrupt-causes (reduce #(add-maps %1 (:interrupt-causes %2 {})) {} es)})

(defn- event-sum-totals [es]
  {:terminations (int-sum-path es [:terminations])
   :termination-duration-sum (sum-path es [:termination-duration-sum])
   :termination-duration-max
   (reduce max 0.0 (map #(double (:termination-duration-max % 0.0)) es))
   :interrupt-elapsed-sum (sum-path es [:interrupt-elapsed-sum])
   :interrupt-elapsed-n (int-sum-path es [:interrupt-elapsed-n])
   :relabel-events (int-sum-path es [:relabel-events])
   :failure-events (int-sum-path es [:failure-events])})

(defn- mix-events [hrows]
  (let [es (map :events hrows)]
    (merge (event-map-totals es) (event-sum-totals es))))

(defn- mix-consolidations [hrows]
  (reduce (fn [m h]
            (let [c (:consolidations h)]
              (-> m
                  (update :evaluations + (long (:evaluations c 0)))
                  (update :status-counts add-maps (:status-counts c {}))
                  (update :reason-counts add-maps (:reason-counts c {}))
                  (update :candidate-n + (long (:candidate-n c 0)))
                  (update :candidate-sums add-maps (:candidate-sums c {})))))
          {:evaluations 0 :status-counts {} :reason-counts {}
           :candidate-n 0 :candidate-sums {}}
          hrows))

(defn- mix-stats [hrows]
  (reduce (fn [m h]
            (let [f (:failures h {})]
              (-> m
                  (update :stats add-maps (:stats-delta h {}))
                  (update :failure-count + (double (:failure-count f 0.0)))
                  (update :damage-total + (double (:damage-total f 0.0))))))
          {:stats {} :failure-count 0.0 :damage-total 0.0}
          hrows))

(defn- precision-view [p]
  (let [n (long (:n p 0))]
    {:n n
     :raw-mean (mean-of (:raw-sum p 0.0) n)
     :effective-mean (mean-of (:effective-sum p 0.0) n)
     :gate-mean (mean-of (:gate-sum p 0.0) n)
     :positive-fraction (mean-of (:positive-count p 0) n)
     :attenuation-means (fractions (:attenuation-sums p {}) n)}))

(defn- confidence-view [c]
  (let [n (long (:n c 0))]
    {:n n
     :margin-mean (mean-of (:margin-sum c 0.0) n)
     :efe-confidence-mean (mean-of (:efe-confidence-sum c 0.0) n)
     :planning-uncertainty-mean
     (mean-of (:planning-uncertainty-sum c 0.0) n)}))

(defn- habitual-view [h]
  (let [n (long (:n h 0))]
    {:n n
     :confidence-mean (mean-of (:confidence-sum h 0.0) n)
     :selectivity-mean (mean-of (:selectivity-sum h 0.0) n)
     :gap-mean (mean-of (:gap-sum h 0.0) n)
     :agreement-rate (mean-of (:agree-count h 0) n)}))

(defn- sojourn-view [s]
  (let [n (long (:n s 0))]
    {:n n :mean (mean-of (:sum s 0.0) n)
     :max (long (:max s 0))}))

(defn- events-view [e]
  (let [tc (long (:terminations e 0))
        ic (long (:interrupt-elapsed-n e 0))]
    {:kind-counts (:kind-counts e {})
     :selected-option-kinds (:selected-option-kinds e {})
     :terminations tc
     :mean-termination-duration
     (mean-of (:termination-duration-sum e 0.0) tc)
     :max-termination-duration (double (:termination-duration-max e 0.0))
     :interrupt-elapsed-n ic
     :mean-interrupt-elapsed (mean-of (:interrupt-elapsed-sum e 0.0) ic)
     :relabel-events (long (:relabel-events e 0))
     :failure-events (long (:failure-events e 0))}))

(defn- consolidation-view [c]
  (let [n (long (:candidate-n c 0))]
    {:evaluations (long (:evaluations c 0))
     :status-counts (:status-counts c {})
     :reason-counts (:reason-counts c {})
     :candidate-n n
     :candidate-means (fractions (:candidate-sums c {}) n)}))

(defn- final-by-seed [srows]
  (let [rows (reduce (fn [m row]
                       (let [old (get m (:seed row) {})]
                         (if (> (long (:episode row 0))
                                (long (get old :episode -1)))
                           (assoc m (:seed row) row)
                           m)))
                     {} srows)]
    (into (sorted-map)
          (for [[seed row] rows]
            [seed (get-in row [:diagnostics :hierarchy :final])]))))

(defn- final-level-row [lvl ls]
  (let [n (count ls)]
    {:level lvl :kind (:kind (first ls)) :seeds n
     :mean-basins (mean-of (sum-path ls [:basin-count]) n)
     :max-basins (long (reduce max 0 (map #(long (:basin-count % 0)) ls)))
     :mean-options (mean-of (sum-path ls [:option-count]) n)
     :mean-transition-rows (mean-of (sum-path ls [:transition-rows]) n)
     :option-kinds (reduce #(add-maps %1 (:option-kinds %2 {})) {} ls)
     :mean-failure-count (mean-of (sum-path ls [:failure-count]) n)
     :mean-damage-total (mean-of (sum-path ls [:damage-total]) n)}))

(defn- final-levels [finals]
  (let [rs (for [[_ f] finals lvl (:levels f [])] lvl)
        by-level (group-by :level rs)]
    (vec (for [[lvl ls] (sort-by key by-level)]
           (final-level-row lvl ls)))))

(defn- final-durations [finals]
  (let [ds (vec (keep :durations (vals finals)))
        n (count ds)]
    (if (pos? n)
      {:seeds n
       :mean-nodes (mean-of (sum-path ds [:nodes]) n)
       :mean-observations (mean-of (sum-path ds [:observations]) n)
       :mean-predictive-mean (mean-of (sum-path ds [:mean]) n)
       :max-predictive-mean (reduce max 0.0
                                    (map #(double (:max-mean % 0.0)) ds))
       :max-upper-bound (long (reduce max 0
                                      (map #(long (:max-upper % 0)) ds)))}
      {})))

(defn- final-view [finals]
  {:per-seed-level-counts
   (into {} (for [[seed f] finals] [seed (long (:level-count f 0))]))
   :max-level-count (long (reduce max 0
                                  (map #(long (:level-count % 0))
                                       (vals finals))))
   :levels (final-levels finals)
   :durations (final-durations finals)})

(defn- agg-structure [srows hrows]
  (let [st (mix-structure hrows)
        steps (long (:steps st 0))
        finals (final-by-seed srows)]
    {:steps steps
     :levels {:max-level-count (:max-level-count st)
              :mean-level-count (mean-of (:level-count-sum st 0) steps)
              :relational-step-fraction (mean-of (:relational-steps st 0) steps)
              :level2-step-fraction (mean-of (:level2-steps st 0) steps)
              :active-level-fractions (fractions (:active-level-counts st {})
                                                 steps)
              :final (final-view finals)}
     :options {:active-option-kind-fractions
               (fractions (:active-option-kinds st {}) steps)}}))

(defn- agg-events [hrows]
  (let [ev (mix-events hrows)
        cons (mix-consolidations hrows)
        st (mix-stats hrows)]
    {:options {:selected-option-kinds (:selected-option-kinds ev {})}
     :spawn (consolidation-view cons)
     :interrupts {:count (long (get-in st [:stats :interrupts] 0))
                  :causes (:interrupt-causes ev {})
                  :mean-elapsed
                  (mean-of (:interrupt-elapsed-sum ev 0.0)
                           (long (:interrupt-elapsed-n ev 0)))}
     :relabels {:count (long (get-in st [:stats :relabels] 0))
                :events (long (:relabel-events ev 0))}
     :failures {:failure-count (double (:failure-count st 0.0))
                :damage-total (double (:damage-total st 0.0))}
     :events (events-view ev)
     :stats (:stats st)}))

(defn- agg-cognition [hrows]
  {:sojourn (sojourn-view (mix-sojourn hrows))
   :precision (precision-view (mix-precision hrows))
   :confidence (confidence-view (mix-confidence hrows))
   :habitual (habitual-view (mix-habitual hrows))})

(defn- merge-views [a b]
  (let [opts (merge-with merge (:options a) (:options b))]
    (-> (merge a b)
        (assoc :options opts))))

(defn aggregate-hierarchy-diagnostics
  "Pool per-episode hierarchy diagnostics across rows for one scenario."
  [srows]
  (let [hrows (mapv #(get-in % [:diagnostics :hierarchy] {}) srows)]
    (-> (agg-structure srows hrows)
        (merge-views (agg-events hrows))
        (merge-views (agg-cognition hrows)))))

(defn- normalize-diagnostic-row [row]
  (let [d (:diagnostics row {})]
    (merge (select-keys d [:indicators :tm-used-cells :tm-unused-cells
                           :tm-live-cells :tm-burst-rate
                           :tm-prediction-accuracy :sp-used-columns])
           row)))

(defn- read-frozen []
  (let [path (or (let [f (io/file common/frozen-path)]
                   (when (.exists f) f))
                 (io/file "demos/doom/results/effectiveness-v5/summary.edn"))]
    (when (and path (.exists path))
      (edn/read-string (slurp path)))))

(defn- scenario-summary [rows scenario-id]
  (rfn/summarize-rows (filter #(= scenario-id (:scenario %)) rows)))

(defn- scenario-compare [summary scenario-id frozen]
  (rfn/compare-frozen summary scenario-id frozen))

(defn- scenario-diagnostics [srows]
  {:learning-diagnostics
   (telemetry/learning-diagnostics
    srows {:block-size common/block-size
           :window (* 2 common/block-size)
           :min-episodes common/block-size
           :patience 1
           :capacity-window common/block-size
           :min-capacity-observations 2})
   :runtime (rfn/aggregate-runtime-diagnostics srows)
   :hierarchy (aggregate-hierarchy-diagnostics srows)})

(defn- base-config []
  {:runtime "holon.sensorimotor.runtime + holon.agent.hierarchy opt-in stage"
   :sensory-frame "4x4 salience/needs frame + visual adapter grid [2 2] buckets 4 active-bits 2"
   :feature-space "3 visual blocks x 16 bits (48) + goal/level-* blocks"
   :action-space "scenario groups, 12 bits/action"
   :spatial-pooler "16 columns, activation 0.25"
   :temporal-memory "16 columns x 1 cell, action-conditioned, apical-input-size 16"
   :decision "EFE horizon 2 + habitual Q(lambda) + arbiter + skill proposal, planning threshold 0.35"
   :credit "w-drive 1.0 w-env 1.0 w-feedback 1.0 w-curiosity 0.25"
   :curiosity "beta 0.5 max 1.0 critical-drive 0.75"
   :agenda "max-entries 16, floor 0.01, ttl 500, hysteresis 0.1"
   :grounding "4 active states, outcome bins + event categories, threshold 0.05"
   :skill "width 16, actions = joint action count, event horizon 1"})

(defn- protocol-map [shards]
  {:schema-version 1
   :arm common/arm
   :seeds common/seeds
   :scenarios common/scenarios
   :episodes common/episodes
   :block-size common/block-size
   :frozen-reference common/frozen-path
   :runtime-mode "persistent per scenario/seed; terminal soft reset, sidecar reset on fresh episode"
   :hierarchy-config hier/config
   :apical-input-size hier/apical-input-size
   :config (base-config)
   :scenario-hashes
   (into {} (for [s shards]
              [(:scenario s) (:config-hash s)]))})

(defn- provenance-map [commit shard-commit]
  {:schema-version 1
   :arm common/arm
   :source-commit commit
   :shard-commit shard-commit
   :frozen-v5-path common/frozen-path
   :evidence :separate-hierarchy-evaluation
   :note "Run in a clean committed working tree; latency/run timings are informational."})

(defn- arms-summary [rows sids]
  (into {} (for [sid sids] [sid (scenario-summary rows sid)])))

(defn- frozen-comparisons [arms-summaries sids frozen]
  (into {} (for [sid sids]
             [sid (scenario-compare (get arms-summaries sid) sid frozen)])))

(defn- build-diagnostics [rows sids]
  (into {} (for [sid sids]
             [sid (scenario-diagnostics
                   (filter #(= sid (:scenario %)) rows))])))

(defn- summary-map [arms-summaries comparisons]
  {:schema-version 1
   :arm common/arm
   :seeds common/seeds
   :episodes common/episodes
   :block-size common/block-size
   :arms {common/arm arms-summaries}
   :frozen-v5-path common/frozen-path
   :frozen-comparisons comparisons
   :hierarchy-config hier/config
   :adoption {:adopted? false :status :evaluation-only
              :note "Informational controlled run; no default/adoption change."}})

(defn- emit-artifacts [out-dir {:keys [summary diagnostics protocol provenance
                                      rows]}]
  (common/write-edn! (str out-dir "/summary.edn") summary)
  (common/write-edn! (str out-dir "/diagnostics.edn") diagnostics)
  (common/write-edn! (str out-dir "/protocol.edn") protocol)
  (common/write-edn! (str out-dir "/provenance.edn") provenance)
  (shared/write-jsonl! (str out-dir "/episodes.jsonl") rows)
  (io/make-parents (str out-dir "/report.md"))
  (spit (str out-dir "/report.md")
        (report/report-md summary diagnostics (:source-commit provenance))))

(defn aggregate
  [shards-dir out-dir & {:keys [commit shard-commit]}]
  (let [shards (shared/read-edn-dir shards-dir)
        rows (vec (map normalize-diagnostic-row (mapcat :rows shards)))
        frozen (read-frozen)
        sids (vec (sort-by name (distinct (map :scenario rows))))
        arms-summaries (arms-summary rows sids)
        comparisons (frozen-comparisons arms-summaries sids frozen)
        diagnostics (build-diagnostics rows sids)
        summary (summary-map arms-summaries comparisons)
        protocol (protocol-map shards)
        provenance (provenance-map commit shard-commit)]
    (emit-artifacts out-dir {:summary summary :diagnostics diagnostics
                             :protocol protocol :provenance provenance
                             :rows rows})
    {:rows (count rows) :summary summary :diagnostics diagnostics}))
