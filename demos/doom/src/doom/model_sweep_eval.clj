(ns doom.model-sweep-eval
  "Pre-registered Doom model-size sweep runner (MODEL-SIZE-SWEEP-PREREGISTRATION.md).
  Commands:
    jolt -M:sweep shard --variant medium --arm hierarchy --scenario basic --seed 1 --episodes 24 --out shard.edn
    jolt -M:sweep aggregate --shards-dir results/model-size-sweep/shards --out-dir results/model-size-sweep
    jolt -M:sweep latency --scenario defend_the_center --seed 1 --decisions 200"
  (:require [clojure.string :as str]
            [doom.hierarchy-eval :as heval]
            [doom.hierarchy-eval-common :refer [write-edn!]]
            [doom.model-sweep-aggregate :as agg]
            [doom.model-sweep-common :as sc]
            [doom.shared-util :refer [parse-args]]))

(defn run-shard [{:keys [variant kind scenario-id seed episodes]}]
  (heval/run-shard scenario-id seed episodes (sc/eval-opts variant kind)))

(defn- parse-choice [{:keys [raw allowed fallback label]}]
  (let [v (keyword (or raw fallback))]
    (when-not (contains? (set allowed) v)
      (throw (ex-info (str "unknown " label) {label v})))
    v))

(defn- shard-cmd [opts]
  (let [variant (parse-choice {:raw (:variant opts)
                               :allowed (keys sc/variants)
                               :fallback "medium" :label "variant"})
        kind (parse-choice {:raw (:arm opts)
                            :allowed sc/arm-kinds
                            :fallback "hierarchy" :label "arm"})
        sid (keyword (or (:scenario opts) "basic"))
        seed (long (parse-long (str (or (:seed opts) 1))))
        eps (long (parse-long (str (or (:episodes opts) sc/screening-episodes))))
        label (sc/arm-label variant kind)
        out (or (:out opts)
                (str sc/out-dir "/shards/" label "-" (name sid)
                     "-seed" seed ".edn"))
        shard (run-shard {:variant variant :kind kind :scenario-id sid
                          :seed seed :episodes eps})]
    (write-edn! out shard)
    (println "wrote shard" out "arm" label "rows" (count (:rows shard)))))

(defn- summary-lines [res]
  (sort (for [[label arm-map] (get-in res [:summary :arms])
              [sid s] arm-map]
          [label (name sid) (:mean-reward s) (:reached s) (:n s)])))

(defn- print-summary [res]
  (doseq [[label sid mean reached n] (summary-lines res)]
    (println label sid "mean" mean "reached" reached "/" n)))

(defn- aggregate-cmd [opts]
  (let [dir (or (:shards-dir opts) (str sc/out-dir "/shards"))
        out (or (:out-dir opts) sc/out-dir)
        seeds (when-let [s (:seeds opts)]
                (mapv #(parse-long (str %)) (str/split s #",")))
        res (agg/aggregate dir out
                           :commit (or (:commit opts)
                                       (System/getenv "MODEL_SWEEP_COMMIT"))
                           :shard-commit (or (:shard-commit opts)
                                             (System/getenv "MODEL_SWEEP_SHARD_COMMIT"))
                           :seeds seeds
                           :episodes (some-> (:episodes opts) parse-long)
                           :phase (:phase opts)
                           :title (:title opts)
                           :baseline-variant (:baseline opts))]
    (println "aggregated" (:rows res) "rows to" out)
    (print-summary res)))

(defn- latency-specs [opts]
  (if-let [vs (:variants opts)]
    (let [kinds (if-let [ks (:arms opts)]
                  (mapv keyword (str/split ks #","))
                  [:flat])]
      (vec (for [v (mapv keyword (str/split vs #",")) k kinds]
             {:variant v :kind k :label (sc/arm-label v k)})))
    (sc/arm-specs)))

(defn- latency-result [{:keys [scenario seed decisions]} specs]
  {:schema-version 1 :protocol :model-size-sweep
   :scenario scenario :seed seed :decisions decisions
   :arms (into {}
               (map (fn [{:keys [variant kind label]}]
                      [label (heval/measure-latency scenario seed decisions
                                                    (sc/eval-opts variant kind))])
                    specs))})

(defn- latency-cmd [opts]
  (let [args {:scenario (keyword (or (:scenario opts) "defend_the_center"))
              :seed (long (parse-long (str (or (:seed opts) 1))))
              :decisions (long (parse-long (str (or (:decisions opts) 200))))}
        target (or (:out opts) (str sc/out-dir "/latency.edn"))]
    (write-edn! target (latency-result args (latency-specs opts)))
    (println "wrote latency" target)))

(defn- dispatch [cmd opts]
  (cond
    (= "shard" cmd) (shard-cmd opts)
    (= "aggregate" cmd) (aggregate-cmd opts)
    (= "latency" cmd) (latency-cmd opts)
    :else (do (println "usage: jolt -M:sweep {shard|aggregate|latency} [options]")
              (System/exit 2))))

(defn -main [& args]
  (dispatch (first args) (parse-args (rest args))))
