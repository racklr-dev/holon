(ns bnm-ab.b1
  "Phase 7 B1: blend lattice escalation probability with an online sequence
  expert over quantized period-total symbols, following scripts/bnm-ab/challenge.md.

  One blend pool (holon.experts.blend) and one prequential calibration table
  (augur.calibrate) are maintained per slice. Bucket edges come only from
  pre-eval history and are recorded in the output."
  (:require [augur.calibrate :as pcal]
            [bnm-ab.lattice-adapter :as la]
            [bnm-ab.metrics :as mt]
            [bnm-ab.newsroom-stream :as news]
            [bnm-ab.sequence-expert :as se]
            [bnm-ab.stage3-real :as s3]
            [bnm-ab.world :as w]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.lattice.calibrate :as hcal]
            [holon.lattice.eval :as heval]
            [holon.lattice.model :as lat]
            [holon.model.hybrid :as hybrid]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def H 13)
(def C 6)
(def SIMS 64)
(def BOOT_SEED 20261217)
(def BOOT_REPS 1000)
(def EXPECTED_SLICE_SHA
  "26093e77b65f7ae0e187db5d0d2da469650ca4729bbfd0f9c9a195eddc6e6499")
(def dcls (Class/forName "[D"))

(defn- to-doubles ^doubles [x]
  (if (instance? dcls x) x (double-array (vec x))))

(defn mean ^double [xs]
  (if (seq xs)
    (/ (reduce + 0.0 (map double xs)) (double (count xs)))
    0.0))

(defn- channel-names []
  (:channels la/eval-options))

(defn escalation-cidx []
  (mapv (fn [ch]
          (first (keep-indexed (fn [i c] (when (= c ch) i)) (channel-names))))
        (:escalation-channels la/eval-options)))

(defn- annotated-nodes [structure]
  (:nodes (la/annotate-structure structure)))

(defn- node-kinds [structure]
  (into {} (for [n (annotated-nodes structure)] [(:id n) (:kind n)])))

(defn- scored-kind? [kind]
  (contains? (:scored-kinds la/eval-options) kind))

(defn- period-series
  "Map [id channel-index] -> vector of complete 13-bin period totals."
  [bins ids period-bins]
  (let [nper (quot (count bins) (long period-bins))]
    (into {}
          (for [id ids
                c (range C)
                :let [vals
                      (vec
                       (for [k (range nper)]
                         (loop [j 0 s 0.0]
                           (if (< j (long period-bins))
                             (let [b (nth bins (+ (* (long k) (long period-bins)) j))
                                   ^doubles arr (get b id)]
                               (recur (inc j) (+ s (aget arr c))))
                             s))))]]
            [[id c] vals]))))

(defn- pre-eval-climate
  "Per-channel Laplace-smoothed escalation transition rate over scored series
  and transitions among pre-eval periods (j-1 -> j, 1 <= j < edge-hist-end)."
  [totals scored-ids cidx edge-hist-end horizon]
  (into {}
        (for [c cidx
              :let [ch (nth (channel-names) c)
                    trans (for [id scored-ids
                                j (range 1 (long edge-hist-end))
                                :let [tot (get totals [id c])]]
                            (se/escalated? (nth tot j) (nth tot (dec j)) horizon))
                    n (count trans)
                    pos (count (filter true? trans))]]
          [ch (/ (+ 1.0 (double pos)) (+ 2.0 (double n)))])))

(defn- run-sequence-expert
  "Run a fresh online hybrid sequence expert over `symbols`; returns
  {index -> P(escalation)} for indices in `eval-set` (issued before outcome),
  mapping the next-symbol distribution with the exact eval/escalated?
  predicate and `totals[index-1]` as the last observed total."
  [symbols totals edges eval-set horizon]
  (let [n (count symbols)]
    (loop [h (se/make-sequence-expert)
           prev nil
           ctx []
           k 0
           out {}]
      (if (< k n)
        (let [x (long (nth symbols k))
              [h2 info] (hybrid/step-token h prev ctx x true)
              eval? (contains? eval-set k)
              out' (if eval?
                     (let [last-total (double (nth totals (dec k)))]
                       (assoc out k
                              (se/expert-escalation-prob
                               ^doubles (:mix info) edges last-total horizon)))
                     out)]
          (recur h2 x (conj ctx x) (inc k) out'))
        out))))

(defn- distribution-row
  "CRPS and 80% coverage of a lattice period-total sample array at `actual`."
  [^doubles arr actual]
  (let [a (double actual)
        [lo hi] (mt/interval-bounds arr)]
    {:crps (mt/crps-samples arr a)
     :covered80 (mt/coverage lo hi a)}))

(defn period-rows-for-slice
  "Build escalation rows, sequence-expert probabilities, and recorded bucket
  edges for a period-aggregated slice. Lattice forecasts are issued at each
  eval period start before observing that period's bins."
  [{:keys [slice structure bins ids eval-start-period edge-hist-end sims
           scored-only? model-cfg world]}]
  (let [period-bins H
        nper (quot (count bins) (long period-bins))
        totals (period-series bins ids period-bins)
        levels (node-kinds structure)
        scored-ids (if scored-only?
                     (filterv #(scored-kind? (get levels %)) ids)
                     (vec ids))
        cidx (escalation-cidx)
        chs (channel-names)
        clim (pre-eval-climate totals scored-ids cidx edge-hist-end H)
        edges-by-series
        (into {}
              (for [id scored-ids
                    c cidx
                    :let [ch (nth chs c)]]
                [[id ch] (se/pre-eval-edges (get totals [id c])
                                            edge-hist-end)]))
        ;; sequence-expert probabilities issued before each eval outcome
        seq-probs
        (into {}
              (for [id scored-ids
                    c cidx
                    :let [ch (nth chs c)
                          tail (get totals [id c])
                          edges (get edges-by-series [id ch])
                          symbols (mapv #(se/symbolize edges %) tail)
                          psp (run-sequence-expert symbols tail edges
                                                   (set (range (long eval-start-period)
                                                               nper))
                                                   H)]]
                [[id ch] psp]))
        model0 (la/create-holon structure (or model-cfg {}))
        rows
        (loop [t 0
               model model0
               acc []]
          (if (< t (count bins))
            (let [k (quot t (long period-bins))
                  period-start? (zero? (mod t (long period-bins)))
                  eval? (and period-start?
                             (>= k (long eval-start-period))
                             (< k nper))
                  acc' (if eval?
                         (let [fc (lat/forecast model
                                                {:horizon H :sims (long sims)
                                                 :seed (inc (long k))
                                                 :samples? true})
                               new-rows
                               (vec
                                (for [id scored-ids
                                      c cidx
                                      :let [ch (nth chs c)
                                            series (get totals [id c])
                                            last-total (double (nth series (dec k)))
                                            actual (double (nth series k))
                                            samples (get-in fc [id :samples])
                                            ^doubles arr (to-doubles (nth samples c))
                                            p-lat (heval/escalation-p
                                                   arr last-total H
                                                   se/expert-eval-options)
                                            peak (reduce max 0.0
                                                         (take-last 6 (subvec series 0 k)))
                                            stratum (heval/stratum peak H
                                                                   se/expert-eval-options)
                                            dist (distribution-row arr actual)]]
                                  (cond-> {:slice slice
                                           :id id
                                           :level (get levels id)
                                           :channel ch
                                           :period k
                                           :last last-total
                                           :actual actual
                                           :horizon H
                                           :stratum stratum
                                           :p-lattice p-lat
                                           :p-seq (double (get-in seq-probs [[id ch] k]))
                                           :p-clim (double (get clim ch))
                                           :escalated (se/escalated? actual last-total H)
                                           :crps (:crps dist)
                                           :covered80 (:covered80 dist)}
                                    world (assoc :world world))))]
                         (into acc new-rows))
                       acc)]
              (recur (inc t)
                     (lat/observe! model t (nth bins t))
                     acc'))
            acc))]
    {:slice slice
     :rows rows
     :edges (if world
              {:worlds [{:world world
                         :edges (into {} (for [[[id ch] e] edges-by-series]
                                           [[id ch] (vec e)]))}]}
              (into {} (for [[[id ch] e] edges-by-series]
                         [[id ch] (vec e)])))
     :edge-history {:kind (if world :pre-eval-complete-periods
                              :pre-eval-complete-periods)
                    :periods (long edge-hist-end)
                    :rule "nearest-rank p50,p75,p90,p97 of complete pre-eval period totals per scored series"}
     :periods nper
     :eval-start-period (long eval-start-period)
     :scored-ids (count scored-ids)}))

;; --- Stage 3 baseline scored rows ----------------------------------------------------------

(defn- read-scored-rows [paths]
  (vec (mapcat #(heval/read-scored %) paths)))

(defn read-stage3-baseline
  "Read and verify the archived Stage 3 baseline arm summary and escalation
  rows. Returns {:summary ... :rows [scored escalation rows]}."
  [baseline-dir]
  (let [summary-path (str baseline-dir "/summary.edn")
        f (io/file summary-path)]
    (when-not (.exists f)
      (throw (ex-info "Stage 3 baseline summary missing; run baseline arm first"
                      {:path summary-path})))
    (let [summary (edn/read-string (slurp f))
          sha (:slice-sha256 summary)
          _ (when (and sha (not= sha EXPECTED_SLICE_SHA))
              (throw (ex-info "Stage 3 baseline slice sha256 mismatch"
                              {:got sha :expected EXPECTED_SLICE_SHA})))
          dev-path (str baseline-dir "/scored-dev.edn")
          conf-path (str baseline-dir "/scored-confirm.edn")
          raw-rows (read-scored-rows
                    (filterv #(.exists (io/file %)) [dev-path conf-path]))
          _ (when (empty? raw-rows)
              (throw (ex-info "Stage 3 baseline scored rows missing"
                              {:baseline-dir baseline-dir})))
          rows0 (vec (for [r raw-rows
                           :when (and (contains? (:scored-kinds la/eval-options)
                                                 (:level r))
                                      (heval/escalation-row? r la/eval-options))]
                       r))]
      {:summary summary :rows rows0})))

(defn stage3-slice
  "Build B1 rows from the archived Stage 3 baseline arm scored rows."
  [baseline-dir]
  (let [{:keys [summary] rows0 :rows} (read-stage3-baseline baseline-dir)]
    (let [sha (:slice-sha256 summary)
          by-series (group-by (juxt :level :id :channel) rows0)
          sorted-series (into {}
                              (for [[k rs] by-series]
                                [k (vec (sort-by :period rs))]))
          min-period (first (sort (map :period rows0)))
          ;; edges per channel from the first eval period's pre-eval :last
          ;; values across series present at that first period
          edges-by-ch
          (into {}
                (for [ch (:escalation-channels la/eval-options)
                      :let [vals (vec (for [[[lvl id c] rs] sorted-series
                                            :when (and (= ch c)
                                                       (= min-period (:period (first rs))))]
                                        (double (:last (first rs)))))]]
                  [ch (vec (se/quantile-edges vals))]))
          ;; exact predicate check against baseline scored labels
          mismatches (count
                      (for [r rows0
                            :let [h (long (or (:horizon r) H))
                                  lab (se/escalated? (double (:actual r))
                                                     (double (:last r)) h)]
                            :when (not= (boolean lab) (boolean (:escalated r)))]
                        r))
          seq-probs
          (into {}
                (for [[[lvl id ch] sorted] sorted-series
                      :let [edges (get edges-by-ch ch)
                            s0 (se/symbolize edges (:last (first sorted)))
                            [h1 _] (hybrid/step-token (se/make-sequence-expert)
                                                      nil [] s0 true)
                            probs
                            (loop [h h1
                                   prev s0
                                   ctx [s0]
                                   rs sorted
                                   acc {}]
                              (if (seq rs)
                                (let [r (first rs)
                                      x (se/symbolize edges (:actual r))
                                      [h2 info] (hybrid/step-token h prev ctx x true)
                                      p (se/expert-escalation-prob
                                         ^doubles (:mix info) edges
                                         (double (:last r)) H)]
                                  (recur h2 x (conj ctx x) (rest rs)
                                         (assoc acc (:period r) p)))
                                acc))]]
                  [[lvl id ch] probs]))
          rows
          (vec
           (for [[[lvl id ch] sorted] sorted-series
                 r sorted
                 :let [h (long (or (:horizon r) H))
                       actual (double (:actual r))
                       last-total (double (:last r))
                       p-lat (double (:p-escalate r))
                       p-seq (double (get-in seq-probs [[lvl id ch] (:period r)]))]]
             {:slice :stage3-gdelt
              :world nil
              :id id
              :level lvl
              :channel ch
              :period (:period r)
              :stratum (:stratum r)
              :last last-total
              :actual actual
              :horizon h
              :p-lattice p-lat
              :p-seq p-seq
              :p-clim (double (:p-clim r))
              :escalated (se/escalated? actual last-total h)}))]
      {:slice :stage3-gdelt
       :rows rows
       :edges edges-by-ch
       :edge-history {:kind :first-eval-period-last
                      :period min-period
                      :rule "nearest-rank p50,p75,p90,p97 pooled across series of the pre-eval :last value per channel"}
       :label-mismatches mismatches
       :slice-sha256 sha
       :baseline-summary summary
       :distribution {:crps-model (get-in summary [:all :crps-model])
                      :coverage80 (get-in summary [:all :coverage80])
                      :n (get-in summary [:all :rows])
                      :source "Stage 3 baseline arm summary :all"}})))

;; --- metrics and paired period bootstrap ----------------------------------------------------

(defn- period-key [r group-mode]
  (if (= group-mode :world-period)
    [(:world r) (:period r)]
    (:period r)))

(defn- top-k [rows pkey group-mode k]
  (let [groups (group-by #(period-key % group-mode) rows)
        hits (reduce + 0
                     (for [[_ rs] groups]
                       (let [top (take k (sort-by #(- (double (get % pkey))) rs))]
                         (count (filter :escalated top)))))
        slots (reduce + 0 (for [[_ rs] groups] (min k (count rs))))
        pos (count (filter :escalated rows))]
    {:precision (if (pos? slots) (/ (double hits) (double slots)) 0.0)
     :recall (if (pos? pos) (/ (double hits) (double pos)) 0.0)}))

(defn- metric-block [rows pkey pcal-key group-mode]
  (let [n (count rows)
        ys (mapv #(if (:escalated %) 1.0 0.0) rows)
        ps (mapv #(double (get % pkey)) rows)
        pcs (mapv #(double (get % pcal-key)) rows)
        clim (mapv #(double (:p-clim % 0.5)) rows)
        brier (fn [xs]
                (if (pos? n)
                  (/ (reduce + 0.0
                             (map (fn [p y] (let [d (- p y)] (* d d))) xs ys))
                     (double n))
                  0.0))
        br (brier ps)
        brc (brier pcs)
        brclim (brier clim)
        bss (fn [x] (if (pos? brclim) (* 100.0 (- 1.0 (/ x brclim))) 0.0))
        scored (mapv (fn [r p] {:label (boolean (:escalated r)) :score p}) rows ps)
        top10 (top-k rows pkey group-mode 10)]
    {:n n
     :positives (long (reduce + (map #(if (:escalated %) 1 0) rows)))
     :rate (if (pos? n) (/ (double (reduce + (map #(if (:escalated %) 1 0) rows)))
                           (double n)) 0.0)
     :brier-raw br
     :brier-cal brc
     :brier-clim brclim
     :bss-raw (bss br)
     :bss-cal (bss brc)
     :auc (mt/auroc scored)
     :ap (mt/average-precision scored)
     :p10 (:precision top10)
     :r10 (:recall top10)
     :ece (:ece (mt/reliability (mapv (fn [p y] [p y]) ps ys)))}))

(defn- period-sums
  "Per-cluster sums of squared errors for `pkey`, `pbase`, and climatology."
  [rows pbase ptest group-mode]
  (let [g (group-by #(period-key % group-mode) rows)]
    (into {}
          (for [[k rs] g]
            (let [n (count rs)
                  y (fn [r] (if (:escalated r) 1.0 0.0))
                  se (fn [pkey]
                       (reduce + 0.0
                               (for [r rs
                                     :let [d (- (double (get r pkey))
                                                (y r))]]
                                 (* d d))))]
              [k {:n n
                  :base (se pbase)
                  :test (se ptest)
                  :clim (se :p-clim)}])))))

(defn- quantile-of ^double [^doubles arr ^double p]
  (let [s (java.util.Arrays/copyOf arr (alength arr))
        _ (java.util.Arrays/sort s)
        n (alength s)
        i (max 0 (min (dec n) (long (Math/floor (* p (dec n))))))]
    (aget s i)))

(defn paired-bootstrap
  "Paired cluster bootstrap over period keys resampling clusters with
  replacement. Reports Brier delta (test - base; negative better) and
  BSS-raw delta (test - base; positive better) with 95% percentile CI and
  win fractions."
  [rows pbase ptest group-mode nboot seed]
  (let [ks (vec (sort-by str (keys (period-sums rows pbase ptest group-mode))))
        m (count ks)
        sums (period-sums rows pbase ptest group-mode)
        g (rng/make-rng seed)
        brier-d (double-array nboot)
        bss-d (double-array nboot)
        brier-wins (long-array 1)
        bss-wins (long-array 1)]
    (if (zero? m)
      {:brier-delta {:mean 0.0 :lo 0.0 :hi 0.0 :win 0.0}
       :bss-raw-delta {:mean 0.0 :lo 0.0 :hi 0.0 :win 0.0}}
      (do
        (dotimes [i nboot]
          (let [picks (vec (repeatedly m #(nth ks (rng/next-int! g m))))
                nsum (reduce + 0.0 (for [k picks] (double (get-in sums [k :n]))))
                base-s (reduce + 0.0 (for [k picks] (double (get-in sums [k :base]))))
                test-s (reduce + 0.0 (for [k picks] (double (get-in sums [k :test]))))
                clim-s (reduce + 0.0 (for [k picks] (double (get-in sums [k :clim]))))
                bd (if (pos? nsum) (/ (- test-s base-s) nsum) 0.0)
                sd (if (pos? clim-s)
                     (* 100.0 (/ (- base-s test-s) clim-s))
                     0.0)]
            (aset brier-d i bd)
            (aset bss-d i sd)
            (when (< bd 0.0) (aset ^longs brier-wins 0 (inc (aget ^longs brier-wins 0))))
            (when (> sd 0.0) (aset ^longs bss-wins 0 (inc (aget ^longs bss-wins 0))))))
        {:brier-delta
         {:mean (mean (vec brier-d))
          :lo (quantile-of brier-d 0.025)
          :hi (quantile-of brier-d 0.975)
          :win (/ (double (aget brier-wins 0)) (double nboot))}
         :bss-raw-delta
         {:mean (mean (vec bss-d))
          :lo (quantile-of bss-d 0.025)
          :hi (quantile-of bss-d 0.975)
          :win (/ (double (aget bss-wins 0)) (double nboot))}}))))

;; --- blend and calibrate ---------------------------------------------------------------

(defn- row-sort-key [r]
  [(:period r)
   (str (or (:world r) ""))
   (str (:level r))
   (str (:id r))
   (str (:channel r))])

(defn- blend-rows
  "One blend pool per slice, rows processed chronologically; returns rows with
  the pre-update mixture probability :p-blend."
  [rows]
  (let [sorted (vec (sort-by row-sort-key rows))
        pool (se/make-blend-pool)]
    (loop [xs sorted acc []]
      (if (seq xs)
        (let [r (first xs)
              p-blend (se/blend-observe! pool
                                         (double (:p-lattice r))
                                         (double (:p-seq r))
                                         (:escalated r))]
          (recur (rest xs) (conj acc (assoc r :p-blend p-blend))))
        acc))))

(defn- calibrate-rows
  "Prequential online calibration keyed [channel stratum] via
  augur.calibrate/learn with cal/probability options, updated after each
  period group (rows arrive sorted by period)."
  [rows]
  (let [groups (partition-by :period rows)]
    (loop [gs groups
           cal-lat {}
           cal-bl {}
           acc []]
      (if (seq gs)
        (let [grp (vec (first gs))
              grp' (mapv
                    (fn [r]
                      (let [k [(:channel r) (:stratum r)]
                            p-lat (double (:p-lattice r))
                            p-bl (double (:p-blend r))]
                        (assoc r
                               :p-cal-lattice (pcal/calibrate cal-lat k p-lat hcal/probability)
                               :p-cal-blend (pcal/calibrate cal-bl k p-bl hcal/probability))))
                    grp)
              outcomes-lat (mapv (fn [r]
                                   {:key [(:channel r) (:stratum r)]
                                    :p (double (:p-lattice r))
                                    :outcome (boolean (:escalated r))})
                                 grp')
              outcomes-bl (mapv (fn [r]
                                  {:key [(:channel r) (:stratum r)]
                                   :p (double (:p-blend r))
                                   :outcome (boolean (:escalated r))})
                                grp')
              cal-lat' (if (seq outcomes-lat)
                         (pcal/learn cal-lat outcomes-lat hcal/probability)
                         cal-lat)
              cal-bl' (if (seq outcomes-bl)
                        (pcal/learn cal-bl outcomes-bl hcal/probability)
                        cal-bl)]
          (recur (rest gs) cal-lat' cal-bl' (into acc grp')))
        acc))))

(defn eval-blend-slice
  [{:keys [slice rows edges edge-history slice-sha256 distribution
           label-mismatches extra]}]
  (let [group-mode (if (some :world rows) :world-period :period)
        blended (blend-rows rows)
        calibrated (calibrate-rows blended)
        det-row? (some #(some? (:crps %)) calibrated)
        dist (or distribution
                 (when det-row?
                   {:crps-model (mean (map :crps calibrated))
                    :coverage80 (mean (map :covered80 calibrated))
                    :n (count calibrated)}))
        lat-m (metric-block calibrated :p-lattice :p-cal-lattice group-mode)
        bl-m (metric-block calibrated :p-blend :p-cal-blend group-mode)
        paired-raw (paired-bootstrap calibrated :p-lattice :p-blend
                                     group-mode BOOT_REPS BOOT_SEED)
        paired-cal0 (paired-bootstrap calibrated :p-cal-lattice :p-cal-blend
                                      group-mode BOOT_REPS BOOT_SEED)
        paired-cal {:brier-cal-delta (:brier-delta paired-cal0)
                    :bss-cal-delta (:bss-raw-delta paired-cal0)}]
    (cond-> {:slice slice
             :slice-sha256 slice-sha256
             :rows (count calibrated)
             :positives (:positives lat-m)
             :periods (count (distinct (map :period calibrated)))
             :groups (if (= group-mode :world-period)
                       (count (distinct (map #(period-key % group-mode) calibrated)))
                       (count (distinct (map :period calibrated))))
             :lattice lat-m
             :blend bl-m
             :paired-raw paired-raw
             :paired-cal paired-cal
             :distribution dist
             :edges edges
             :edge-history edge-history
             :blend-params (merge se/blend-params
                                  {:initial-log-weights
                                   (vec (:initial-log-weights se/blend-params))})
             :sequence-expert-params se/sequence-expert-params}
      label-mismatches (assoc :label-mismatches label-mismatches)
      extra (merge extra))))

;; --- slice builders -------------------------------------------------------------------------

(defn- stage1a-slice [worlds sims]
  (let [full (w/make-structure)
        ids (mapv :id (:nodes full))
        parts (vec
               (for [ws worlds
                     :let [obs (w/generate-observations :seed ws :bins 700)
                           r (period-rows-for-slice
                              {:slice :stage1a
                               :world ws
                               :structure full
                               :bins (:bins obs)
                               :ids ids
                               :eval-start-period 39
                               :edge-hist-end 39
                               :sims sims
                               :scored-only? false
                               :model-cfg {}})]]
                 r))]
    {:slice :stage1a
     :rows (vec (mapcat :rows parts))
     :edges {:worlds (vec (mapcat #(get-in % [:edges :worlds]) parts))}
     :edge-history {:kind :pre-eval-complete-periods
                    :periods 39
                    :rule "nearest-rank p50,p75,p90,p97 of complete pre-eval period totals per scored series; periods 0..38, first forecast at bin 507"}
     :extra {:worlds (vec worlds) :sims sims
             :note "synthetic Stage 1a nodes are all :region under bnm geo; all 14 nodes x 4 escalation channels evaluated"}}))

(defn load-stage1b-bins [base structure units]
  (let [ids (mapv :id (:nodes structure))
        nb 300
        path (str base (if (= units "normalized")
                         "/subset.norm.tsv"
                         "/subset.raw.tsv"))
        bins (vec (repeatedly nb
                              (fn []
                                (into {}
                                      (for [id ids]
                                        [id (double-array C)])))))]
    (when-not (.exists (io/file path))
      (throw (ex-info "Stage 1b subset data missing" {:path path})))
    (with-open [r (io/reader path)]
      (doseq [line (line-seq r)]
        (let [[b id c v] (str/split line #"\t" -1)
              idx (- (parse-long b) 469)]
          (when (and (>= idx 0) (< idx nb))
            (aset ^doubles (get (nth bins idx) id)
                  (parse-long c)
                  (parse-double v))))))
    bins))

(defn- stage1b-slice [base units sims]
  (let [structure (:structure
                   (edn/read-string
                    (slurp (str base "/subset-structure.edn"))))
        bins (load-stage1b-bins base structure units)
        ids (mapv :id (:nodes structure))
        r (period-rows-for-slice
           {:slice (keyword (str "stage1b-" units))
            :structure structure
            :bins bins
            :ids ids
            :eval-start-period 16
            :edge-hist-end 16
            :sims sims
            :scored-only? true
            :model-cfg {}})]
    (assoc r :extra {:units units
                     :structure-nodes (count ids)
                     :bin-range [469 768]
                     :eval-periods [16 22]
                     :note "period k = 13 bins starting at abs bin 469+13k; 23 complete periods; eval abs bins 677..767"})))

(defn- newsroom-slice [sims]
  (let [g (news/generate)
        structure news/structure
        ids (mapv :id (:nodes structure))
        r (period-rows-for-slice
           {:slice :newsroom-like
            :structure structure
            :bins (:bins g)
            :ids ids
            :eval-start-period news/eval-period-start
            :edge-hist-end news/eval-period-start
            :sims sims
            :scored-only? true
            :model-cfg {}})]
    (assoc r :extra {:generator-seed news/seed
                     :bins news/n-bins
                     :eval-period-start news/eval-period-start
                     :channels (mapv name news/channels)
                     :sources news/source-names
                     :note "synthetic newsroom-like generator; scored kinds countries+actors only"})))

(defn- parse-mode [] (or (System/getenv "BNM_AB_PHASE7_MODE") "all"))

(defn- stage1b-work-dir []
  (or (System/getenv "BNM_AB_STAGE1B_WORK")
      (let [cd (System/getenv "BNM_AB_CHALLENGE_DIR")]
        (when cd (str cd "/stage1b-subset")))
      "/tmp/stage1b-subset"))

(defn- stage3-baseline-dir []
  (or (System/getenv "BNM_AB_STAGE3_BASELINE_DIR")
      (let [cd (System/getenv "BNM_AB_CHALLENGE_DIR")]
        (when cd (str cd "/arms/baseline")))
      "/tmp/stage3-challenge/arms/baseline"))

(defn run [& {:keys [mode] :or {mode (parse-mode)}}]
  (let [want? (fn [m] (or (= mode "all") (.contains ^String (str mode) ^String m)))
        slices (cond-> []
                 (want? "stage1a")
                 (conj (stage1a-slice (vec (range 1 13)) SIMS))
                 (want? "stage1b-raw")
                 (conj (stage1b-slice (stage1b-work-dir) "raw" SIMS))
                 (want? "stage1b-normalized")
                 (conj (stage1b-slice (stage1b-work-dir) "normalized" SIMS))
                 (want? "stage3")
                 (conj (stage3-slice (stage3-baseline-dir)))
                 (want? "newsroom")
                 (conj (newsroom-slice SIMS)))
        results (mapv eval-blend-slice slices)]
    (doseq [r results]
      (println "B1" (:slice r)
               "rows" (:rows r) "pos" (:positives r)
               "lat BSS" (format "%+.2f%%" (double (get-in r [:lattice :bss-raw])))
               "blend BSS" (format "%+.2f%%" (double (get-in r [:blend :bss-raw])))
               "dSS" (format "%+.2f [%+.2f,%+.2f] win %.3f"
                             (double (get-in r [:paired-raw :bss-raw-delta :mean]))
                             (double (get-in r [:paired-raw :bss-raw-delta :lo]))
                             (double (get-in r [:paired-raw :bss-raw-delta :hi]))
                             (double (get-in r [:paired-raw :bss-raw-delta :win])))
               "dBrier" (format "%+.5f [%+.5f,%+.5f]"
                                (double (get-in r [:paired-raw :brier-delta :mean]))
                                (double (get-in r [:paired-raw :brier-delta :lo]))
                                (double (get-in r [:paired-raw :brier-delta :hi]))))
      (flush))
    {:mode "b1"
     :blend-params (merge se/blend-params
                          {:initial-log-weights
                           (vec (:initial-log-weights se/blend-params))})
     :sequence-expert-params se/sequence-expert-params
     :slices results}))
