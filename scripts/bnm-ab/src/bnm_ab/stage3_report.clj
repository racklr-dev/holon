(ns bnm-ab.stage3-report
  "Stage 3 comparison report for the bounded/full real-data backtest:
  compares holon.lattice.eval scored rows against a bnm.train run's
  scored.edn and report.txt over the same period labels/splits, with paired
  period-bootstrap intervals for escalation Brier skill and top-k metrics,
  plus pooled totals (err/CRPS/coverage/PIT) from the bnm report and the
  holon summary."
  (:require [clojure.edn :as edn]
            [clojure.set :as cset]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.lattice.eval :as heval]
            [holon.rng :as rng]))

(defn- read-holon-scored [path]
  (with-open [r (io/reader path)]
    (vec (for [line (line-seq r)
               :when (str/starts-with? (str/trim line) "{")]
           (edn/read-string line)))))

(defn- read-bnm-scored [path labels]
  (let [pats (mapv #(str ":period \"" % "\"") labels)]
    (with-open [r (io/reader path)]
      (vec (for [line (line-seq r)
                 :when (and (str/starts-with? line "{")
                            (some #(str/includes? line %) pats))]
             (edn/read-string line))))))

(defn- mean [xs]
  (when (seq xs) (/ (reduce + (map double xs)) (double (count xs)))))

(defn- bss [x ref]
  (when (and x ref (pos? (double ref)))
    (* 100.0 (- 1.0 (/ (double x) (double ref))))))

(defn- fmt [x] (if (nil? x) "  -  " (format "%.5f" (double x))))
(defn- fmt4 [x] (if (nil? x) "  -  " (format "%.4f" (double x))))
(defn- fmtp [x] (if (nil? x) "   -  " (format "%+7.1f%%" (double x))))

(defn- print-esc [label e]
  (println label
           "n" (:n e) "pos" (:positives e) "rate" (fmt4 (:rate e))
           "| BSS raw" (fmtp (bss (:brier-model e) (:brier-clim e)))
           "cal" (fmtp (bss (:brier-cal e) (:brier-clim e)))
           "hist" (fmtp (bss (:brier-hist e) (:brier-clim e)))
           "| AUC" (fmt (:auc-model e)) "/" (fmt (:auc-hist e))
           "AP" (fmt (:ap-model e)) "/" (fmt (:ap-hist e))
           "P@10" (fmt (get-in e [:top-model :precision])) "/" (fmt (get-in e [:top-hist :precision]))
           "R@10" (fmt (get-in e [:top-model :recall])) "/" (fmt (get-in e [:top-hist :recall]))
           "| brier" (fmt (:brier-model e)) "/" (fmt (:brier-cal e))
           "/" (fmt (:brier-hist e)) "/" (fmt (:brier-clim e))
           "mc" (fmt (:mc-se e))))

;; --- paired period bootstrap ----------------------------------------------------------------

(defn- period-stats [rows]
  (let [by-p (group-by :period rows)]
    (into {}
          (for [[p rs] by-p]
            (let [n (count rs)
                  y #(if (:escalated %) 1.0 0.0)
                  bsum (fn [k] (reduce + (map (fn [r]
                                                (let [d (- (double (get r k)) (y r))]
                                                  (* d d))) rs)))
                  top (fn [k] (count (filter :escalated (take 10 (sort-by (comp - k) rs)))))]
              [p {:n n
                  :pos (count (filter :escalated rs))
                  :raw (bsum :p-escalate)
                  :cal (bsum :p-cal)
                  :hist (bsum :p-hist)
                  :clim (bsum :p-clim)
                  :hits-raw (top :p-escalate)
                  :hits-hist (top :p-hist)
                  :slots (min 10 n)}])))))

(defn- aggregate-stats [stats picks]
  (let [ss (mapv stats picks)
        sum (fn [k] (reduce + (map #(double (get % k 0.0)) ss)))
        n (long (reduce + (map :n ss)))
        pos (long (reduce + (map :pos ss)))]
    {:n n :pos pos
     :raw (sum :raw) :cal (sum :cal) :hist (sum :hist) :clim (sum :clim)
     :hits-raw (long (sum :hits-raw)) :hits-hist (long (sum :hits-hist))
     :slots (long (sum :slots))}))

(defn- metric-diffs [h b]
  (let [bh (fn [x] (if (pos? (:clim x)) (* 100.0 (- 1.0 (/ (:raw x) (:clim x)))) 0.0))
        bc (fn [x] (if (pos? (:clim x)) (* 100.0 (- 1.0 (/ (:cal x) (:clim x)))) 0.0))
        bhist (fn [x] (if (pos? (:clim x)) (* 100.0 (- 1.0 (/ (:hist x) (:clim x)))) 0.0))
        p10h (if (pos? (:slots h)) (/ (:hits-raw h) (double (:slots h))) 0.0)
        p10b (if (pos? (:slots b)) (/ (:hits-raw b) (double (:slots b))) 0.0)
        r10h (if (pos? (:pos h)) (/ (:hits-raw h) (double (:pos h))) 0.0)
        r10b (if (pos? (:pos b)) (/ (:hits-raw b) (double (:pos b))) 0.0)
        ph10h (if (pos? (:slots h)) (/ (:hits-hist h) (double (:slots h))) 0.0)
        ph10b (if (pos? (:slots b)) (/ (:hits-hist b) (double (:slots b))) 0.0)
        rh10h (if (pos? (:pos h)) (/ (:hits-hist h) (double (:pos h))) 0.0)
        rh10b (if (pos? (:pos b)) (/ (:hits-hist b) (double (:pos b))) 0.0)]
    {:bss-raw-diff (- (bh h) (bh b))
     :bss-cal-diff (- (bc h) (bc b))
     :bss-hist-diff (- (bhist h) (bhist b))
     :brier-raw-diff (- (/ (:raw h) (double (max 1 (:n h))))
                        (/ (:raw b) (double (max 1 (:n b)))))
     :brier-cal-diff (- (/ (:cal h) (double (max 1 (:n h))))
                        (/ (:cal b) (double (max 1 (:n b)))))
     :p10-diff (- p10h p10b)
     :r10-diff (- r10h r10b)
     :p10-hist-diff (- ph10h ph10b)
     :r10-hist-diff (- rh10h rh10b)}))

(defn- quantile [^doubles a p]
  (let [s (java.util.Arrays/copyOf a (alength a))]
    (java.util.Arrays/sort s)
    (aget s (max 0 (min (dec (alength s)) (int (Math/floor (* p (dec (alength s))))))))))

(def ^:private higher-is-better
  "Metrics where a larger holon - bnm difference favors holon; Brier error
  differences are the opposite (lower is better)."
  #{:bss-raw-diff :bss-cal-diff :bss-hist-diff
    :p10-diff :r10-diff :p10-hist-diff :r10-hist-diff})

(defn- holon-better? [k ^double v]
  (if (higher-is-better k) (pos? v) (neg? v)))

(defn- paired-bootstrap [h-stats b-stats periods nboot seed]
  (let [periods (vec periods)
        m (count periods)
        g (rng/make-rng seed)
        ks [:bss-raw-diff :bss-cal-diff :bss-hist-diff
            :brier-raw-diff :brier-cal-diff :p10-diff :r10-diff
            :p10-hist-diff :r10-hist-diff]
        arrs (into {} (for [k ks] [k (double-array nboot)]))
        wins (into {} (for [k ks] [k (long-array 1)]))]
    (dotimes [i nboot]
      (let [picks (vec (repeatedly m #(nth periods (rng/next-int! g m))))
            d (metric-diffs (aggregate-stats h-stats picks)
                            (aggregate-stats b-stats picks))]
        (doseq [k ks]
          (let [v (double (get d k))]
            (aset ^doubles (get arrs k) i v)
            (when (holon-better? k v)
              (aset ^longs (get wins k) 0 (inc (aget ^longs (get wins k) 0))))))))
    (into {}
          (for [k ks]
            [k {:mean (mean (vec (get arrs k)))
                :lo (quantile (get arrs k) 0.025)
                :hi (quantile (get arrs k) 0.975)
                :win (/ (double (aget ^longs (get wins k) 0)) (double nboot))}]))))

;; --- bnm report totals ----------------------------------------------------------------------

(defn- parse-bnm-report [path]
  (when (.exists (io/file path))
    (let [lines (with-open [r (io/reader path)] (vec (line-seq r)))
          total-re #"^\s*(\w+)\s+(\S+)\s+n=\s*(\d+)\s+err\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+skill\s+([+-]?[\d.]+)%\s+median\s+([-\d.]+)\s+([+-]?[\d.]+)%\s+crps\s+([-\d.]+)\s+([-\d.]+)\s+cover80\s+([-\d.]+)"
          pit-re #"^\s*pit\s+(.*)$"]
      (loop [i 0 acc {}]
        (if (< i (count lines))
          (let [line (nth lines i)]
            (if-let [[_ lvl ch n em ep ec sk emed skm crps chist cov] (re-find total-re line)]
              (let [pit-line (when (< (inc i) (count lines)) (nth lines (inc i)))
                    pit (when-let [[_ vals] (and pit-line (re-find pit-re pit-line))]
                          ;; bnm report prints PIT in tenths scaled by ten
                          ;; (values sum to 10); normalize to proportions
                          (mapv #(/ (parse-double %) 10.0)
                                (str/split (str/trim vals) #"\s+")))]
                (recur (inc i)
                       (assoc acc [(keyword lvl) (keyword ch)]
                              {:n (parse-long n) :err-model (parse-double em)
                               :err-persist (parse-double ep) :err-clim (parse-double ec)
                               :err-median (parse-double emed)
                               :crps-model (parse-double crps)
                               :crps-hist (parse-double chist)
                               :coverage80 (parse-double cov)
                               :pit pit})))
              (recur (inc i) acc)))
          acc)))))

(defn- pooled-totals-from-map [tm]
  (let [ts (vals tm)
        nsum (reduce + (keep :n ts))
        wmean (fn [f] (when (pos? nsum)
                        (/ (reduce + (for [t ts :when (f t)]
                                       (* (double (:n t)) (double (f t)))))
                           (double nsum))))
        pit (when (pos? nsum)
              (vec (for [i (range 10)]
                     (/ (reduce + (for [t ts :when (:pit t)]
                                    (* (double (:n t)) (double (nth (:pit t) i)))))
                        (double nsum)))))]
    {:n nsum
     :err-model (wmean :err-model)
     :err-persist (wmean :err-persist)
     :err-clim (wmean :err-clim)
     :median (wmean :err-median)
     :crps-model (wmean :crps-model)
     :crps-hist (wmean :crps-hist)
     :coverage80 (wmean :coverage80)
     :pit pit}))

(defn- print-totals [label m]
  (println label "n" (:n m)
           "| err" (fmt (:err-model m)) "persist" (fmt (:err-persist m))
           "clim" (fmt (:err-clim m)) "median" (fmt (:median m))
           "| crps" (fmt (:crps-model m)) "(hist" (fmt (:crps-hist m)) ")"
           "| cover80" (fmt4 (:coverage80 m))
           "PIT" (pr-str (mapv #(Math/round (* 100.0 (double %))) (:pit m)))))

(defn run
  [{:keys [summary-path bnm-run-dir nboot seed out-path]
    :or {summary-path "/tmp/stage3-holon.edn"
         bnm-run-dir nil nboot 1000 seed 20261217}
    :as opts}]
  (let [summary (edn/read-string (slurp summary-path))
        labels (vec (:period-labels (:contract summary)))
        bnm-row-files (when bnm-run-dir
                        (let [d (io/file bnm-run-dir "rows")]
                          (when (.isDirectory d)
                            (sort (map #(str/replace (.getName ^java.io.File %)
                                                     #"\.tsv$" "")
                                       (.listFiles d))))))
        bnm-scored-path (when bnm-run-dir (str bnm-run-dir "/scored.edn"))
        bnm-rows (if bnm-scored-path
                   (read-bnm-scored bnm-scored-path labels)
                   [])
        holon-scored-paths (select-keys (:contract summary)
                                        [:dev-scored-path :confirm-scored-path])
        holon-rows-all (into []
                             (mapcat read-holon-scored)
                             (vals holon-scored-paths))
        split-of-label (into {} (for [r (:periods summary)]
                                  [(:period r) (:split r)]))
        rows-h (group-by #(get split-of-label (:period %)) holon-rows-all)
        rows-b (group-by :period bnm-rows)
        b-label-set (set (map :period bnm-rows))
        period-match (if (seq bnm-row-files)
                       (= (set labels) (set bnm-row-files))
                       (>= (count (set labels)) (count b-label-set)))]
    (println "=== stage3 report" (:tag summary)
             "periods" (count labels) "bnm rows" (count bnm-rows)
             "holon rows" (count holon-rows-all)
             "period-labels-match" period-match)
    (when (seq bnm-row-files)
      (println "bnm rows labels" (count bnm-row-files) "holon labels" (count labels)
               "exact" (= (set labels) (set bnm-row-files))))
    (when-not period-match
      (println "missing bnm periods"
               (cset/difference (set labels) (if (seq bnm-row-files) (set bnm-row-files) b-label-set))
               "extra"
               (cset/difference (if (seq bnm-row-files) (set bnm-row-files) b-label-set) (set labels))))
    ;; per-period row alignment, including the first scored period
    (let [bnm-row-dir (when bnm-run-dir (io/file bnm-run-dir "rows"))
          split-labels (into {} (for [r (:periods summary)]
                                  [(str (:period r)) (name (:split r))]))
          h-all (into {} (for [r (:periods summary)]
                           [(str (:period r))
                            (long (reduce + (keep :n (vals (:totals r))))) ]))
          h-sc (frequencies (map #(str (:period %)) holon-rows-all))
          b-sc (frequencies (map #(str (:period %)) bnm-rows))
          b-all (when (and bnm-row-dir (.isDirectory bnm-row-dir))
                  (into {}
                        (for [lbl labels
                              :let [f (io/file bnm-row-dir (str lbl ".tsv"))]
                              :when (.exists f)]
                          [(str lbl)
                           (with-open [r (io/reader f)] (long (count (line-seq r))))])))]
      (println "-- per-period rows: all rows (holon / bnm) | scored escalation rows (holon / bnm)")
      (doseq [lbl labels :let [k (str lbl)]]
        (println (format "  %-10s %-7s all %6d / %-6s scored %5d / %-5s"
                         k (get split-labels k "?")
                         (long (get h-all k 0))
                         (if (contains? b-all k) (str (get b-all k)) "-")
                         (long (get h-sc k 0))
                         (if (contains? b-sc k) (str (get b-sc k)) "-")))))
    (let [results
          (into {}
                (for [split [:dev :confirm :all]]
                  (let [splits (if (= split :all) [:dev :confirm] [split])
                        hrows (vec (mapcat #(or (get rows-h %) []) splits))
                        brows (when (seq bnm-rows)
                                (vec (for [r bnm-rows
                                           :when (some #{(get split-of-label (:period r))} splits)]
                                       r)))
                        he (when (seq hrows) (heval/escalation-scores hrows))
                        be (when (seq brows) (heval/escalation-scores brows))
                        h-stats (when (seq hrows) (period-stats hrows))
                        b-stats (when (seq brows) (period-stats brows))
                        periods (when (and h-stats b-stats)
                                  (vec (filter #(and (contains? h-stats %) (contains? b-stats %))
                                               (sort (keys h-stats)))))
                        boot (when (seq periods)
                               (paired-bootstrap h-stats b-stats periods nboot seed))]
                    [split {:rows-h (count hrows) :rows-b (count brows)
                            :escalation-h he :escalation-b be
                            :bootstrap boot}])))]
      (doseq [split [:dev :confirm :all]]
        (let [{:keys [escalation-h escalation-b bootstrap rows-h rows-b]} (get results split)]
          (println "--" (name split) "holon rows" rows-h "bnm rows" rows-b)
          (when escalation-h (print-esc "holon" escalation-h))
          (when escalation-b (print-esc "bnm  " escalation-b))
          (when bootstrap
            (println "paired period-bootstrap (holon - bnm, 1000 reps seed" seed
                     "; win = P(holon better)):")
            (doseq [k [:bss-raw-diff :bss-cal-diff :bss-hist-diff
                       :brier-raw-diff :brier-cal-diff
                       :p10-diff :r10-diff :p10-hist-diff :r10-hist-diff]]
              (when-let [v (get bootstrap k)]
                (println (format "  %-18s mean %+9.5f  CI95 [%+9.5f, %+9.5f]  win %.3f"
                                 (name k) (double (:mean v)) (double (:lo v))
                                 (double (:hi v)) (double (:win v)))))))))
      ;; totals: holon from summary, bnm from its report.txt
      (let [bm (when bnm-run-dir (parse-bnm-report (str bnm-run-dir "/report.txt")))
            hm-all (:totals-map (:all summary))
            hm-dev (:totals-map (:dev summary))
            hm-conf (:totals-map (:confirm summary))]
        (println "-- totals")
        (print-totals "holon all    " (pooled-totals-from-map hm-all))
        (when hm-dev (print-totals "holon dev    " (pooled-totals-from-map hm-dev)))
        (when hm-conf (print-totals "holon confirm" (pooled-totals-from-map hm-conf)))
        (when bm (print-totals "bnm   report " (pooled-totals-from-map bm)))
        (when out-path
          (spit out-path (pr-str {:tag (:tag summary)
                                  :period-labels labels
                                  :period-labels-match period-match
                                  :results results
                                  :bmn-report-present (boolean bm)
                                  :contract (:contract summary)}))))
      results)))

(defn -main [& _]
  (let [summary (or (System/getenv "BNM_AB_STAGE3_SUMMARY") "/tmp/stage3-holon.edn")
        bnm-dir (System/getenv "BNM_AB_STAGE3_BNM_RUN")
        out (System/getenv "BNM_AB_STAGE3_REPORT_OUT")]
    (run {:summary-path summary :bnm-run-dir bnm-dir :out-path out})))
