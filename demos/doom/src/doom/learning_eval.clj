(ns doom.learning-eval
  "Separate pre-registered post-review-6 Doom learning evaluation
  (LEARNING-R2-PREREGISTRATION.md). Commands:
    jolt -M:learning shard --arm sensorimotor-flat --scenario basic --seed 1 --episodes 60 --out shard.edn
    jolt -M:learning aggregate --shards-dir results/learning-r2/shards --out-dir results/learning-r2
    jolt -M:learning latency --scenario defend_the_center --seed 1 --decisions 200
  Frozen reference comparisons read committed results/effectiveness-v5 and
  never modify accepted artifacts or defaults."
  (:require [doom.hierarchy-eval :as heval]
            [doom.hierarchy-eval-common :refer [write-edn!]]
            [doom.learning-aggregate :as agg]
            [doom.learning-common :as lc]
            [doom.shared-util :refer [parse-args]]))

(defn arm-opts
  "Runtime options for one learning-r2 arm. Both arms persist one runtime
  across all episodes; only the hierarchy stage/goal layout differs."
  [arm]
  (case arm
    "sensorimotor-flat"
    {:arm lc/flat-arm :policy :sensorimotor-flat
     :hierarchy false :episode-reset? true :include-hierarchy? false
     :track-activity? true}
    "sensorimotor-hierarchy"
    {:arm lc/hierarchy-arm :policy :sensorimotor-hierarchy
     :hierarchy true :episode-reset? true :include-hierarchy? true
     :goal-blocks? true :track-activity? true}
    (throw (ex-info "unknown learning-r2 arm" {:arm arm}))))

(defn run-shard
  "Run one arm/scenario/seed persistent-runtime shard."
  [scenario-id seed episodes-n arm]
  (heval/run-shard scenario-id seed episodes-n (arm-opts arm)))

(defn- shard-cmd [opts]
  (let [arm (or (:arm opts) lc/hierarchy-arm)
        sid (keyword (or (:scenario opts) "basic"))
        seed (long (parse-long (str (or (:seed opts) 1))))
        eps (long (parse-long (str (or (:episodes opts) lc/episodes))))
        out (or (:out opts)
                (str lc/out-dir "/shards/" arm "-" (name sid)
                     "-seed" seed ".edn"))
        shard (run-shard sid seed eps arm)]
    (write-edn! out shard)
    (println "wrote shard" out "arm" arm "rows" (count (:rows shard)))))

(defn- print-arm-summaries [res]
  (doseq [[arm arm-map] (sort-by key (get-in res [:summary :arms]))]
    (doseq [sid lc/scenarios]
      (when-let [s (get arm-map sid)]
        (println (format "%-22s %-18s mean %.3f reached %d/%d"
                         (name arm) (name sid) (double (:mean-reward s))
                         (long (:reached s)) (long (:n s))))))))

(defn- aggregate-cmd [opts]
  (let [dir (or (:shards-dir opts) (str lc/out-dir "/shards"))
        out (or (:out-dir opts) lc/out-dir)
        res (agg/aggregate dir out
                           :commit (or (:commit opts)
                                       (System/getenv "LEARNING_R2_COMMIT"))
                           :shard-commit (or (:shard-commit opts)
                                             (System/getenv "LEARNING_R2_SHARD_COMMIT")))]
    (println "aggregated" (:rows res) "rows to" out)
    (print-arm-summaries res)))

(defn- latency-cmd [opts]
  (let [sid (or (:scenario opts) "defend_the_center")
        seed (long (parse-long (str (or (:seed opts) 1))))
        n (long (parse-long (str (or (:decisions opts) 200))))
        out (or (:out opts) (str lc/out-dir "/latency.edn"))
        res {:schema-version 1
             :protocol :learning-r2
             :scenario (keyword sid)
             :seed seed
             :decisions n
             :arms (into {}
                         (for [arm lc/arms]
                           [arm (heval/measure-latency sid seed n
                                                       (arm-opts arm))]))}]
    (write-edn! out res)
    (println "wrote latency" out)))

(defn- run-cli [args]
  (let [opts (parse-args (rest args))]
    (case (first args)
      "shard" (shard-cmd opts)
      "aggregate" (aggregate-cmd opts)
      "latency" (latency-cmd opts)
      (do (println "usage: jolt -M:learning {shard|aggregate|latency} [options]")
          (System/exit 2)))))

(defn -main [& args]
  (run-cli args))
