(ns doom.reward-robustness
  "Bounded diagnostic runner for the reward-robustness round (R1/R2).
  Runs Doom basic with raw+shaping learning reward (basic scenario with
  :reward-mode cleared), health_gathering and defend_the_center with the
  mechanism options ON, seeds 1-5 x 12 episodes, and writes diagnostic
  episodes/summary under results/diagnostic-reward-robustness. No official
  scenario files or defaults are changed."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.run :as run]
            [doom.scenarios :as sc]))

(def seeds [1 2 3 4 5])
(def episodes 12)

(def arms
  [{:name "r1-previous-history"
    :label "R1 (previous-history median)"
    :advantage-baseline {:window 101}}
   {:name "r2-reward-centering"
    :label "R2 (clipped warm-start centering)"
    :reward-centering {:clip 3.0}}])

(defn- mean [xs]
  (if (seq xs)
    (/ (reduce + 0.0 (map double xs)) (double (count xs)))
    0.0))

(defn- sd [xs]
  (if (> (count xs) 1)
    (let [m (mean xs)
          v (/ (reduce + 0.0 (map #(let [d (- (double %) m)] (* d d)) xs))
               (double (dec (count xs))))]
      (Math/sqrt v))
    0.0))

(defn- fire-on-fraction [episodes]
  (let [on (reduce + 0 (for [e episodes]
                         (long (get (:action-counts e) [1 1] 0))))
        off (reduce + 0 (for [e episodes]
                          (long (get (:action-counts e) [1 0] 0))))
        total (+ on off)]
    (if (pos? total) (/ (double on) (double total)) 0.0)))

(defn- summarize [episodes]
  (let [rewards (map :reward episodes)
        steps (map :steps episodes)]
    {:n (count episodes)
     :mean-reward (mean rewards)
     :sd-reward (sd rewards)
     :mean-steps (mean steps)
     :reached (count (filter :reached? episodes))
     :fire-on (fire-on-fraction episodes)}))

(defn- run-scenario [scenario arm opts]
  (vec
   (for [seed seeds]
     (let [r (run/run-agent scenario
                            (merge {:seed seed :episodes episodes
                                    :max-steps (long (:max-steps scenario))
                                    :attention? true :tm? true}
                                   opts))
           eps (:episodes r)]
       {:seed seed
        :summary (:summary r)
        :episodes eps}))))

(defn- write-jsonl! [path rows]
  (io/make-parents path)
  (spit path (str (str/join "\n" (map json/write-str rows)) "\n")))

(defn run-diagnostics
  [{:keys [out-dir] :or {out-dir "results/diagnostic-reward-robustness"}}]
  (let [basic-raw (-> (sc/load-scenario :basic)
                      (dissoc :reward-mode)
                      (assoc :config-hash "fnv1a32-527f6b86"))
        health (sc/load-scenario :health_gathering)
        defend (sc/load-scenario :defend_the_center)
        results
        (vec
         (for [arm arms
               :let [opts (select-keys arm [:advantage-baseline :reward-centering])
                     arm-name (:name arm)
                     basic-res (run-scenario basic-raw arm opts)
                     health-res (run-scenario health arm opts)
                     defend-res (run-scenario defend arm opts)
                     basic-eps (vec (mapcat (fn [r]
                                              (map #(assoc % :arm arm-name
                                                           :diagnostic-scenario :basic-raw+shaping
                                                           :config-hash (:config-hash basic-raw))
                                                   (:episodes r)))
                                            basic-res))
                     health-eps (vec (mapcat (fn [r]
                                               (map #(assoc % :arm arm-name)
                                                    (:episodes r)))
                                             health-res))
                     defend-eps (vec (mapcat (fn [r]
                                               (map #(assoc % :arm arm-name)
                                                    (:episodes r)))
                                             defend-res))]
                 :let [_ (write-jsonl! (str out-dir "/" arm-name "-basic-raw+shaping.jsonl") basic-eps)
                       _ (write-jsonl! (str out-dir "/" arm-name "-health_gathering.jsonl") health-eps)
                       _ (write-jsonl! (str out-dir "/" arm-name "-defend_the_center.jsonl") defend-eps)]]
           {:arm arm-name
            :label (:label arm)
            :options opts
            :basic-raw+shaping (summarize basic-eps)
            :health_gathering (summarize health-eps)
            :defend_the_center (summarize defend-eps)
            :basic-config-hash (:config-hash basic-raw)}))]
    (io/make-parents (str out-dir "/summary.edn"))
    (spit (str out-dir "/summary.edn") (pr-str results))
    results))

(defn- fmt3 [x] (format "%.2f" (double x)))
(defn- fmt4 [x] (format "%.4f" (double x)))

(defn -main [& _]
  (let [out-dir (or (System/getenv "DOOM_ROBUSTNESS_OUT")
                    "results/diagnostic-reward-robustness")
        results (run-diagnostics {:out-dir out-dir})
        lines
        (with-out-str
          (println "=== Reward-robustness diagnostics (seeds 1-5 x 12 episodes) ===")
          (println "basic raw+shaping learning reward; health/defend official scenarios")
          (doseq [r results
                  :let [b (:basic-raw+shaping r)
                        h (:health_gathering r)
                        d (:defend_the_center r)]]
            (println (format "%-32s basic mean %s reached %d/60 steps %s fire-on %s | health mean %s reached %d/60 | defend mean %s reached %d/60"
                             (:label r)
                             (fmt3 (:mean-reward b)) (long (:reached b))
                             (fmt3 (:mean-steps b)) (fmt4 (:fire-on b))
                             (fmt3 (:mean-reward h)) (long (:reached h))
                             (fmt3 (:mean-reward d)) (long (:reached d))))))]
    (spit (str out-dir "/report.txt") lines)
    (print lines)
    (flush)
    (System/exit 0)))
