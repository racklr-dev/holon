(ns bnm-compat.slice
  "Newsroom-like slice evaluation: replays the deterministic daily event
  slice through the compat facade, captures the forecast samples at each
  quarterly origin, scores them when the period closes and reports
  calibration / PIT / coverage / Brier metrics overall and on post-regime
  and quiet-week periods."
  (:require [augur.score :as sc]
            [bnm-compat.adapter :as adapter]
            [bnm-compat.outlook :as outlook]
            [bnm-compat.state :as state]
            [bnm-scenario.slice :as gen]
            [clojure.string :as str]
            [holon.lattice.eval :as heval]
            [holon.lattice.track :as htrack]))

(defn- mean [xs]
  (when (seq xs)
    (/ (reduce + 0.0 (map double xs)) (double (count xs)))))

(defn- log-err [x a]
  (Math/abs (- (Math/log1p (max 0.0 (double x))) (Math/log1p (double a)))))

(defn- origin-week [id]
  (when-let [m (re-find #"outlook-week(\d+)" (str id))]
    (parse-long (nth m 1))))

(defn- origin-tags [meta week]
  (let [span (set (range week (+ week 13)))
        regime (get meta :regime-weeks #{})
        quiet (get meta :quiet-weeks #{})]
    {:regime? (boolean (some span regime))
     :quiet? (boolean (some span quiet))}))

(defn- capture-origin [w op meta]
  (let [opts (:opts op)
        horizon (long (or (:horizon opts) 13))
        sims (long (or (:sims opts) 50))
        seed (long (or (:seed opts) 1))
        bin (:bin w)
        p (htrack/period-of (adapter/eval-state w) (inc bin))
        fc (outlook/run-forecast w {:horizon horizon :sims sims :seed seed
                                    :samples? true})
        prep (heval/prepare-forecast (:lattice w) fc
                                     {:period p
                                      :horizon horizon
                                      :sims sims
                                      :calibration (:calibration w)
                                      :spread (:spread w)
                                      :spread-mode (get-in w [:config :spread-mode] :coverage)
                                      :eval-options adapter/eval-options})
        week (origin-week (:id op))]
    {:id (:id op)
     :week week
     :period p
     :tags (origin-tags meta week)
     :prepared prep
     :hist (or (get-in w [:track :hist]) {})
     :clim (or (get-in w [:track :clim]) {})}))

(defn- actual-from-track [w]
  (into {}
        (for [[id v] (get-in w [:track :hist])]
          [id (peek v)])))

(defn- score-origin [capture actual]
  (heval/rows (:prepared capture)
              {:actual actual
               :hist (:hist capture)
               :clim (:clim capture)}))

(defn- score-metrics [rows]
  (let [escalation-ch (set (:escalation-channels adapter/eval-options))
        scored-rows (filterv #(and (contains? (:scored-kinds adapter/eval-options) (:level %))
                                   (escalation-ch (:channel %))
                                   (some? (:escalated %)))
                             rows)
        esc (when (seq scored-rows)
              (heval/escalation-scores scored-rows adapter/eval-options))
        pit (when (seq rows)
              (vec (sc/pit-histogram (map :pit rows) 10)))
        n (count rows)]
    (cond-> {:n n}
      (pos? n)
      (assoc
       :err-model (mean (map #(log-err (:mean %) (:actual %)) rows))
       :err-median (mean (map #(log-err (:q50 %) (:actual %)) rows))
       :err-persist (mean (map #(log-err (:last %) (:actual %)) rows))
       :err-clim (mean (map #(log-err (:clim3 %) (:actual %)) rows))
       :crps-model (mean (map :crps rows))
       :crps-hist (mean (map :crps-hist rows))
       :coverage80 (mean (map #(if (<= (double (:q10 %))
                                       (double (:actual %))
                                       (double (:q90 %)))
                                1.0 0.0)
                              rows))
       :pit pit
       :calibration
       {:n (count scored-rows)
        :positives (count (filter :escalated scored-rows))
        :brier-model (when (seq scored-rows)
                       (mean (for [r scored-rows
                                   :let [d (- (double (:p-escalate r))
                                              (if (:escalated r) 1.0 0.0))]]
                               (* d d))))
        :brier-cal (when (seq scored-rows)
                     (mean (for [r scored-rows
                                 :let [d (- (double (:p-cal r))
                                            (if (:escalated r) 1.0 0.0))]]
                             (* d d))))
        :brier-hist (when (seq scored-rows)
                      (mean (for [r scored-rows
                                  :let [d (- (double (:p-hist r))
                                             (if (:escalated r) 1.0 0.0))]]
                              (* d d))))
        :brier-clim (when (seq scored-rows)
                      (mean (for [r scored-rows
                                  :let [d (- (double (:p-clim r))
                                             (if (:escalated r) 1.0 0.0))]]
                              (* d d))))
        :auc-model (:auc-model esc)
        :auc-hist (:auc-hist esc)}))))

(defn- merge-segment-rows [m k rows]
  (update m k (fnil into []) rows))

(defn- replay [scenario]
  (let [meta (:meta scenario)]
    (loop [ops (seq (:ops scenario))
           w nil
           captures {}
           rows-by-period {}
           done []]
      (if-not ops
        {:captures captures :rows-by-period rows-by-period :done done}
        (let [op (first ops)]
          (case (:op op)
            :create (recur (next ops) (state/create (:config op)) captures rows-by-period done)
            :add-events (recur (next ops)
                               (state/add-events w (:source op) (:events op))
                               captures rows-by-period done)
            :add-coverage (recur (next ops)
                                 (state/add-coverage w (:source op) (:days op))
                                 captures rows-by-period done)
            :outlook (let [cap (capture-origin w op meta)]
                       (recur (next ops) w
                              (assoc captures (:period cap) cap)
                              rows-by-period done))
            :record (let [closed (some-> (get-in w [:track :record]) peek :period)
                          cap (when (some? closed) (get captures closed))
                          rows (when cap (score-origin cap (actual-from-track w)))]
                      (recur (next ops) w captures
                             (if cap (assoc rows-by-period closed rows) rows-by-period)
                             (if cap
                               (conj done {:period closed
                                           :origin (:id cap)
                                           :week (:week cap)
                                           :tags (:tags cap)
                                           :rows (count rows)})
                               done)))
            (recur (next ops) w captures rows-by-period done)))))))

(defn report
  "Run the slice through the compat facade and return the metrics report."
  ([] (report (gen/scenario)))
  ([scenario]
   (let [{:keys [captures rows-by-period done]} (replay scenario)
         periods (vec (sort (keys rows-by-period)))
         all-rows (vec (mapcat #(get rows-by-period %) periods))
         origin-tags-by-period (into {} (for [[p cap] captures] [p (:tags cap)]))
         segment-rows (fn [pred]
                        (vec (mapcat (fn [p]
                                       (let [rows (get rows-by-period p)]
                                         (if (pred p) rows [])))
                                     periods)))
         regime? (fn [p] (:regime? (origin-tags-by-period p)))
         quiet? (fn [p] (:quiet? (origin-tags-by-period p)))
         calm? (fn [p] (and (not (regime? p)) (not (quiet? p))))
         origins (vec (for [p periods
                            :let [rows (get rows-by-period p)]]
                        {:period p
                         :week (get-in captures [p :week])
                         :tags (get origin-tags-by-period p {})
                         :n (count rows)
                         :coverage80 (when (seq rows)
                                       (mean (map #(if (<= (double (:q10 %))
                                                           (double (:actual %))
                                                           (double (:q90 %)))
                                                     1.0 0.0)
                                                  rows)))
                         :brier-model (when (seq rows)
                                        (mean (map #(* (- (double (:p-escalate %))
                                                          (if (:escalated %) 1.0 0.0))
                                                       (- (double (:p-escalate %))
                                                          (if (:escalated %) 1.0 0.0)))
                                                   rows)))
                         :brier-cal (when (seq rows)
                                      (mean (map #(* (- (double (:p-cal %))
                                                        (if (:escalated %) 1.0 0.0))
                                                     (- (double (:p-cal %))
                                                        (if (:escalated %) 1.0 0.0)))
                                                 rows)))}))]
     {:scenario (:name scenario)
      :description (:description scenario)
      :meta (:meta scenario)
      :quarters (count periods)
      :periods periods
      :origins origins
      :done done
      :metrics {:all (score-metrics all-rows)
                :regime (score-metrics (segment-rows regime?))
                :quiet (score-metrics (segment-rows quiet?))
                :calm (score-metrics (segment-rows calm?))}})))

(defn format-report [r]
  (let [fmt-num (fn [x] (if (nil? x) "  -  " (format "%.5f" (double x))))
        line (fn [label m]
               (let [cal (:calibration m)
                     pit (:pit m)]
                 (str label " rows " (:n m)
                      " n " (or (:n cal) 0)
                      " pos " (or (:positives cal) 0)
                      " | err " (fmt-num (:err-model m))
                      " (persist " (fmt-num (:err-persist m)) ", clim " (fmt-num (:err-clim m)) ")"
                      " | CRPS " (fmt-num (:crps-model m)) " (hist " (fmt-num (:crps-hist m)) ")"
                      " | cov80 " (fmt-num (:coverage80 m))
                      " | PIT " (pr-str (mapv #(Math/round (* 100.0 (double %))) pit))
                      " | Brier model/cal/hist/clim "
                      (fmt-num (:brier-model cal)) "/" (fmt-num (:brier-cal cal))
                      "/" (fmt-num (:brier-hist cal)) "/" (fmt-num (:brier-clim cal))))) ]
    (str/join "\n"
              (concat
               [(str "newsroom-like slice: " (:quarters r) " closed quarters, periods " (pr-str (:periods r)))
                "parity: compat facade vs bnm.core oracle checked by the slice test"
                (line "all    " (get-in r [:metrics :all]))
                (line "regime " (get-in r [:metrics :regime]))
                (line "quiet  " (get-in r [:metrics :quiet]))
                (line "calm   " (get-in r [:metrics :calm]))]))))
