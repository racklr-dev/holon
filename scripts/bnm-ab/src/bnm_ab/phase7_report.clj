(ns bnm-ab.phase7-report
  "Phase 7 Stage 3 bounded challenge report: compares all eight arms against
  the baseline arm on the bounded GDELT slice with the pre-registered adoption
  rule and paired period bootstrap, and verifies the slice sha256 in each
  arm's meta, run log, summary and contract."
  (:require [bnm-ab.lattice-adapter :as la]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.lattice.eval :as heval]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def EXPECTED-SHA
  "26093e77b65f7ae0e187db5d0d2da469650ca4729bbfd0f9c9a195eddc6e6499")

(def ARMS
  ["baseline" "cusum-on" "disp-adaptive" "alpha-l1-0.1"
   "alpha-l1-1.0" "prior-kind" "per-channel-cal" "per-channel-raw"])

(def BOOT-REPS 1000)
(def BOOT-SEED 20261217)

(defn- mean ^double [xs]
  (if (seq xs)
    (/ (reduce + 0.0 (map double xs)) (double (count xs)))
    0.0))

(defn- quantile-of ^double [^doubles arr ^double p]
  (let [s (java.util.Arrays/copyOf arr (alength arr))
        _ (java.util.Arrays/sort s)
        n (alength s)
        i (max 0 (min (dec n) (long (Math/floor (* p (dec n))))))]
    (aget s i)))

(defn- bss [x ref]
  (if (and x ref (pos? (double ref)))
    (* 100.0 (- 1.0 (/ (double x) (double ref))))
    0.0))

(defn- fmt [x] (if (nil? x) "  -  " (format "%.5f" (double x))))
(defn- fmt4 [x] (if (nil? x) "  -  " (format "%.4f" (double x))))
(defn- fmtp [x] (if (nil? x) "   -  " (format "%+7.2f%%" (double x))))

(defn pit-ece
  "PIT-ECE = (1/10) * sum_i |pit_i - 0.1| on the 10 pooled PIT bin
  proportions."
  [pit]
  (when (seq pit)
    (/ (reduce + 0.0 (map #(Math/abs (- (double %) 0.1)) pit)) 10.0)))

(defn- parse-meta [path]
  (when (.exists (io/file path))
    (into {}
          (for [line (str/split-lines (slurp path))]
            (let [i (.indexOf ^String line " ")]
              (if (pos? i)
                [(keyword (subs line 0 i)) (str/trim (subs line (inc i)))]
                [(keyword line) true]))))))

(defn- log-has-sha? [path sha]
  (when (.exists (io/file path))
    (boolean
     (some #(str/includes? % (str "slice sha256 " sha))
           (str/split-lines (slurp path))))))

(defn- period-sums [rows]
  (reduce
   (fn [acc r]
     (let [p (:period r)
           y (if (:escalated r) 1.0 0.0)
           dm (- (double (:p-escalate r)) y)
           dc (- (double (:p-clim r 0.5)) y)
           prev (get acc p {:n 0 :se 0.0 :clim-se 0.0})]
       (assoc acc p
              {:n (inc (long (:n prev)))
               :se (+ (double (:se prev)) (* dm dm))
               :clim-se (+ (double (:clim-se prev)) (* dc dc))})))
   {}
   rows))

(defn- split-escalation-metrics
  "Escalation metrics for rows; nil when no rows."
  [rows]
  (when (seq rows)
    (let [e (heval/escalation-scores rows la/eval-options)
          bmodel (:brier-model e)
          bcal (:brier-cal e)
          bhist (:brier-hist e)
          bclim (:brier-clim e)]
      {:n (:n e)
       :positives (:positives e)
       :rate (:rate e)
       :brier-model bmodel
       :brier-cal bcal
       :brier-hist bhist
       :brier-clim bclim
       :bss-raw (bss bmodel bclim)
       :bss-cal (bss bcal bclim)
       :bss-hist (bss bhist bclim)
       :auc-model (:auc-model e)
       :auc-hist (:auc-hist e)
       :ap-model (:ap-model e)
       :ap-hist (:ap-hist e)
       :p10-model (get-in e [:top-model :precision])
       :p10-hist (get-in e [:top-hist :precision])
       :r10-model (get-in e [:top-model :recall])
       :r10-hist (get-in e [:top-hist :recall])
       :mc-se (:mc-se e)
       :brier-mc (:brier-mc e)})))

(defn- split-totals-metrics [summary split]
  (let [m (get summary split)]
    (cond-> {:periods (:periods m)
             :rows (:rows m)
             :err-model (:err-model m)
             :err-median (:err-median m)
             :err-persist (:err-persist m)
             :err-clim (:err-clim m)
             :crps-model (:crps-model m)
             :crps-hist (:crps-hist m)
             :coverage80 (:coverage80 m)
             :pit (:pit m)
             :pit-ece (pit-ece (:pit m))}
      (:escalation m) (assoc :summary-escalation (:escalation m)))))

(defn- read-arm-rows
  "Read archived scored dev/confirm rows; returns nil entries if missing."
  [dir]
  (let [dev-path (str dir "/scored-dev.edn")
        conf-path (str dir "/scored-confirm.edn")]
    {:dev (when (.exists (io/file dev-path)) (heval/read-scored dev-path))
     :confirm (when (.exists (io/file conf-path)) (heval/read-scored conf-path))
     :dev-path dev-path
     :confirm-path conf-path}))

(defn- gather-arm
  "Process one arm directory. Returns arm summary data including period sums
  and checks. Rows are released after metrics/sums are computed."
  [dir arm]
  (let [meta-path (str dir "/meta.txt")
        log-path (str dir "/run.log")
        summary-path (str dir "/summary.edn")
        meta (parse-meta meta-path)
        summary (when (.exists (io/file summary-path))
                  (edn/read-string (slurp summary-path)))
        summary-sha (when summary (:slice-sha256 summary))
        contract-sha (when summary (get-in summary [:contract :slice-sha256]))
        meta-sha (:slice-sha256 meta)
        log-sha? (log-has-sha? log-path EXPECTED-SHA)
        sha-ok? (and (= EXPECTED-SHA meta-sha)
                     (true? log-sha?)
                     (= EXPECTED-SHA summary-sha)
                     (= EXPECTED-SHA contract-sha))
        rows (when summary (read-arm-rows dir))
        dev-rows (vec (:dev rows))
        conf-rows (vec (:confirm rows))
        all-rows (into dev-rows conf-rows)
        ps (period-sums all-rows)
        dev-m (split-escalation-metrics dev-rows)
        conf-m (split-escalation-metrics conf-rows)
        all-m (split-escalation-metrics all-rows)]
    {:arm arm
     :dir dir
     :meta meta
     :override (:override meta)
     :workers (:workers meta)
     :summary-present? (boolean summary)
     :slice-sha256 summary-sha
     :checks {:expected-slice-sha EXPECTED-SHA
              :meta-slice-sha meta-sha
              :summary-slice-sha summary-sha
              :contract-slice-sha contract-sha
              :log-has-expected-sha (boolean log-sha?)
              :all-ok (boolean sha-ok?)
              :dev-rows (count dev-rows)
              :confirm-rows (count conf-rows)
              :all-rows (count all-rows)}
     :period-sums ps
     :escalation {:dev dev-m :confirm conf-m :all all-m}
     :totals {:dev (when summary (split-totals-metrics summary :dev))
              :confirm (when summary (split-totals-metrics summary :confirm))
              :all (when summary (split-totals-metrics summary :all))}
     ;; keep raw split summary metrics stripped of bulky totals-map
     :summary-metrics
     (when summary
       {:tag (:tag summary)
        :contract (dissoc (:contract summary) :reference-config :holon-config)
        :period-count (count (:periods summary))
        :period-splits (into {} (for [p (:periods summary)]
                                  [(:period p) (:split p)]))})}))

(defn- paired-bootstrap
  "Paired period bootstrap resampling period labels over pooled escalation
  BSS raw (arm - baseline; positive better) and Brier (arm - baseline;
  negative better)."
  [base-sums arm-sums nboot seed]
  (let [periods (vec (sort (distinct (concat (keys base-sums)
                                             (keys arm-sums)))))
        m (count periods)
        g (rng/make-rng seed)
        brier-d (double-array nboot)
        bss-d (double-array nboot)
        brier-wins (long-array 1)
        bss-wins (long-array 1)]
    (if (zero? m)
      {:periods []
       :brier-delta {:mean 0.0 :lo 0.0 :hi 0.0 :win 0.0}
       :bss-raw-delta {:mean 0.0 :lo 0.0 :hi 0.0 :win 0.0}}
      (do
        (dotimes [i nboot]
          (let [picks (vec (repeatedly m #(nth periods (rng/next-int! g m))))
                nsum (reduce + 0.0
                             (for [p picks :let [b (get base-sums p {:n 0})]]
                               (double (:n b))))
                base-se (reduce + 0.0
                                (for [p picks :let [b (get base-sums p {})]]
                                  (double (:se b 0.0))))
                base-clim (reduce + 0.0
                                  (for [p picks :let [b (get base-sums p {})]]
                                    (double (:clim-se b 0.0))))
                arm-se (reduce + 0.0
                               (for [p picks :let [a (get arm-sums p {})]]
                                 (double (:se a 0.0))))
                arm-clim (reduce + 0.0
                                 (for [p picks :let [a (get arm-sums p {})]]
                                   (double (:clim-se a 0.0))))
                base-bss (if (pos? base-clim)
                           (* 100.0 (- 1.0 (/ base-se base-clim)))
                           0.0)
                arm-bss (if (pos? arm-clim)
                          (* 100.0 (- 1.0 (/ arm-se arm-clim)))
                          0.0)
                sd (- arm-bss base-bss)
                bd (if (pos? nsum)
                     (/ (- arm-se base-se) nsum)
                     0.0)]
            (aset bss-d i sd)
            (aset brier-d i bd)
            (when (> sd 0.0) (aset ^longs bss-wins 0 (inc (aget ^longs bss-wins 0))))
            (when (< bd 0.0) (aset ^longs brier-wins 0 (inc (aget ^longs brier-wins 0))))))
        {:periods periods
         :brier-delta
         {:mean (mean (vec brier-d))
          :lo (quantile-of brier-d 0.025)
          :hi (quantile-of brier-d 0.975)
          :win (/ (double (aget brier-wins 0)) (double nboot))}
         :bss-raw-delta
         {:mean (mean (vec bss-d))
          :lo (quantile-of bss-d 0.025)
          :hi (quantile-of bss-d 0.975)
          :win (/ (double (aget bss-wins 0)) (double nboot))}}))))

(defn- metric-at [arm-data path]
  (get-in arm-data path))

(defn- compare-to-baseline [base arm]
  (let [getv (fn [d split k]
               (get-in d [(if (= k :esc) :escalation :totals) split]))
        b-esc (fn [split] (get-in base [:escalation split]))
        a-esc (fn [split] (get-in arm [:escalation split]))
        b-tot (fn [split] (get-in base [:totals split]))
        a-tot (fn [split] (get-in arm [:totals split]))
        diff (fn [af bf] (when (and (some? af) (some? bf))
                           (- (double af) (double bf))))
        boot (paired-bootstrap (:period-sums base) (:period-sums arm)
                               BOOT-REPS BOOT-SEED)
        dev-bss-b (get-in base [:escalation :dev :bss-raw])
        dev-bss-a (get-in arm [:escalation :dev :bss-raw])
        conf-bss-b (get-in base [:escalation :confirm :bss-raw])
        conf-bss-a (get-in arm [:escalation :confirm :bss-raw])
        all-bss-b (get-in base [:escalation :all :bss-raw])
        all-bss-a (get-in arm [:escalation :all :bss-raw])
        cov-a (get-in arm [:totals :all :coverage80])
        pit-a (get-in arm [:totals :all :pit-ece])
        pit-b (get-in base [:totals :all :pit-ece])
        crps-all-a (get-in arm [:totals :all :crps-model])
        crps-all-b (get-in base [:totals :all :crps-model])
        err-all-a (get-in arm [:totals :all :err-model])
        err-all-b (get-in base [:totals :all :err-model])
        crps-conf-a (get-in arm [:totals :confirm :crps-model])
        crps-conf-b (get-in base [:totals :confirm :crps-model])
        err-conf-a (get-in arm [:totals :confirm :err-model])
        err-conf-b (get-in base [:totals :confirm :err-model])
        tol 1e-12
        criteria
        {:dev-primary-improves?
         (boolean (and dev-bss-a dev-bss-b (> (double dev-bss-a) (double dev-bss-b))))
         :confirm-primary-improves?
         (boolean (and conf-bss-a conf-bss-b (> (double conf-bss-a) (double conf-bss-b))))
         :pooled-bootstrap-ci-excludes-zero?
         (boolean (> (double (get-in boot [:bss-raw-delta :lo])) 0.0))
         :coverage80-in-range?
         (boolean (and cov-a (>= (double cov-a) 0.77) (<= (double cov-a) 0.83)))
         :pit-ece-not-worse?
         (boolean (and pit-a pit-b
                       (<= (double pit-a) (+ (double pit-b) 0.005))))
         :crps-all-not-worse?
         (boolean (and crps-all-a crps-all-b
                       (<= (double crps-all-a) (+ (double crps-all-b) tol))))
         :err-model-all-not-worse?
         (boolean (and err-all-a err-all-b
                       (<= (double err-all-a) (+ (double err-all-b) tol))))
         :crps-confirm-not-worse?
         (boolean (and crps-conf-a crps-conf-b
                       (<= (double crps-conf-a) (+ (double crps-conf-b) tol))))
         :err-model-confirm-not-worse?
         (boolean (and err-conf-a err-conf-b
                       (<= (double err-conf-a) (+ (double err-conf-b) tol))))}
        criteria (assoc criteria :all-pass?
                        (boolean (every? true? (vals criteria))))]
    {:arm (:arm arm)
     :slice-checks (:checks arm)
     :deltas
     {:dev-bss-raw (diff dev-bss-a dev-bss-b)
      :confirm-bss-raw (diff conf-bss-a conf-bss-b)
      :all-bss-raw (diff all-bss-a all-bss-b)
      :coverage80-all (diff cov-a (get-in base [:totals :all :coverage80]))
      :pit-ece-all (diff pit-a pit-b)
      :crps-model-all (diff crps-all-a crps-all-b)
      :err-model-all (diff err-all-a err-all-b)
      :crps-model-confirm (diff crps-conf-a crps-conf-b)
      :err-model-confirm (diff err-conf-a err-conf-b)}
     :paired-bootstrap boot
     :criteria criteria
     :adopt? (and (not= (:arm arm) "baseline")
                  (true? (:all-pass? criteria)))
     :metrics
     {:escalation (:escalation arm)
      :totals (:totals arm)
      :summary-metrics (:summary-metrics arm)}}))

(defn- print-esc-split [label e]
  (println "  escalation" label
           "n" (:n e) "pos" (:positives e) "rate" (fmt4 (:rate e))
           "| BSS raw" (fmtp (:bss-raw e))
           "cal" (fmtp (:bss-cal e))
           "hist" (fmtp (:bss-hist e))
           "| Brier raw" (fmt (:brier-model e))
           "cal" (fmt (:brier-cal e))
           "hist" (fmt (:brier-hist e))
           "clim" (fmt (:brier-clim e))
           "| AUC" (fmt (:auc-model e)) "/" (fmt (:auc-hist e))
           "AP" (fmt (:ap-model e)) "/" (fmt (:ap-hist e))
           "P@10" (fmt (:p10-model e)) "/" (fmt (:p10-hist e))
           "R@10" (fmt (:r10-model e)) "/" (fmt (:r10-hist e))
           "mc-se" (fmt (:mc-se e)) "brier-mc" (fmt (:brier-mc e))))

(defn- print-totals-split [label t]
  (println "  totals" label
           "periods" (:periods t) "rows" (:rows t)
           "| crps" (fmt (:crps-model t)) "hist" (fmt (:crps-hist t))
           "| err" (fmt (:err-model t))
           "median" (fmt (:err-median t))
           "persist" (fmt (:err-persist t))
           "clim" (fmt (:err-clim t))
           "| cov80" (fmt4 (:coverage80 t))
           "PIT-ECE" (fmt (:pit-ece t))
           "PIT" (pr-str (:pit t))))

(defn- print-arm [arm-data cmp]
  (let [e (:escalation arm-data)
        t (:totals arm-data)
        boot (:paired-bootstrap cmp)
        crit (:criteria cmp)]
    (println "ARM" (:arm arm-data) "override" (pr-str (:override arm-data))
             "workers" (:workers arm-data))
    (println "  slice sha:" (:slice-sha256 arm-data)
             "checks-ok" (get-in arm-data [:checks :all-ok])
             "meta-sha" (get-in arm-data [:checks :meta-slice-sha])
             "summary-sha" (get-in arm-data [:checks :summary-slice-sha])
             "contract-sha" (get-in arm-data [:checks :contract-slice-sha])
             "log-sha" (get-in arm-data [:checks :log-has-expected-sha])
             "rows dev/confirm/all"
             (get-in arm-data [:checks :dev-rows])
             (get-in arm-data [:checks :confirm-rows])
             (get-in arm-data [:checks :all-rows]))
    (print-esc-split "dev" (:dev e))
    (print-esc-split "confirm" (:confirm e))
    (print-esc-split "all" (:all e))
    (print-totals-split "dev" (:dev t))
    (print-totals-split "confirm" (:confirm t))
    (print-totals-split "all" (:all t))
    (println "  paired bootstrap BSS raw delta"
             (format "%+.3f [%+.3f,%+.3f] win %.3f"
                     (double (get-in boot [:bss-raw-delta :mean]))
                     (double (get-in boot [:bss-raw-delta :lo]))
                     (double (get-in boot [:bss-raw-delta :hi]))
                     (double (get-in boot [:bss-raw-delta :win])))
             "Brier delta"
             (format "%+.6f [%+.6f,%+.6f] win %.3f"
                     (double (get-in boot [:brier-delta :mean]))
                     (double (get-in boot [:brier-delta :lo]))
                     (double (get-in boot [:brier-delta :hi]))
                     (double (get-in boot [:brier-delta :win]))))
    (println "  deltas" (pr-str (:deltas cmp)))
    (println "  criteria" (pr-str crit) "=> adopt?" (:adopt? cmp))))

(defn build-report [challenge-dir]
  (let [dirs (into {} (for [arm ARMS] [arm (str challenge-dir "/arms/" arm)]))
        gathered (vec (for [arm ARMS] (gather-arm (get dirs arm) arm)))
        base (first gathered)
        comparisons (vec (for [a gathered] (compare-to-baseline base a)))]
    {:expected-slice-sha EXPECTED-SHA
     :challenge-dir challenge-dir
     :arms gathered
     :comparisons comparisons
     :adoption-rule
     {:dev-confirm-primary-improves true
      :pooled-bootstrap-ci-excludes-zero true
      :coverage80-range [0.77 0.83]
      :pit-ece-slack 0.005
      :crps-err-non-degradation true
      :bootstrap {:reps BOOT-REPS :seed BOOT-SEED}
      :pit-ece-definition "(1/10)*sum_i|pit_i-0.1|"}}))

(defn run [& {:keys [challenge-dir out-edn out-txt]
              :or {challenge-dir (or (System/getenv "BNM_AB_CHALLENGE_DIR")
                                     "/tmp/stage3-challenge")}}]
  (let [report (build-report challenge-dir)
        lines (with-out-str
                (println "=== Phase 7 Stage 3 bounded challenge report ===")
                (println "challenge-dir" challenge-dir)
                (println "expected slice sha256" EXPECTED-SHA)
                (println "bootstrap reps" BOOT-REPS "seed" BOOT-SEED)
                (println "adoption rule" (pr-str (:adoption-rule report)))
                (println)
                (doseq [[a cmp] (map vector (:arms report) (:comparisons report))]
                  (print-arm a cmp)
                  (println))
                (println "slice check summary:")
                (doseq [a (:arms report)
                        :let [c (:checks a)]]
                  (println " " (:arm a)
                           "meta" (:meta-slice-sha c)
                           "summary" (:summary-slice-sha c)
                           "contract" (:contract-slice-sha c)
                           "log" (:log-has-expected-sha c)
                           "ok" (:all-ok c))))
        txt (str lines)]
    (when out-edn
      (io/make-parents out-edn)
      (spit out-edn (pr-str report)))
    (when out-txt
      (io/make-parents out-txt)
      (spit out-txt txt))
    (print txt)
    (flush)
    report))
