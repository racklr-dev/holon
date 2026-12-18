(ns bnm-ab.stage3-diag
  "Median/volume diagnostic for the Stage 3 backtest: fraction of scored
  escalation rows whose forecast q50 is zero, and mean forecast mean/q50/q90
  vs actual by volume stratum and kind. Holon numbers come from the
  :diagnostics section of stage3-real summaries; bnm numbers are computed
  from the bnm run's rows/*.tsv files."
  (:require [bnm-ab.lattice-adapter :as la]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.lattice.eval :as heval]))

(defn- env [k default] (or (System/getenv k) default))

(defn- blank []
  {:n 0 :q50-zero 0 :actual-zero 0
   :sum-mean 0.0 :sum-q10 0.0 :sum-q50 0.0 :sum-q90 0.0
   :sum-actual 0.0 :sum-last 0.0})

(defn- add-row [m k {:keys [mean q10 q50 q90 actual last]}]
  (let [prev (get m k (blank))
        q50 (double q50) act (double actual)]
    (assoc m k
           (-> prev
               (update :n inc)
               (update :q50-zero + (if (< (Math/abs q50) 1e-12) 1 0))
               (update :actual-zero + (if (< (Math/abs act) 1e-12) 1 0))
               (update :sum-mean + (double mean))
               (update :sum-q10 + (double q10))
               (update :sum-q50 + q50)
               (update :sum-q90 + (double q90))
               (update :sum-actual + act)
               (update :sum-last + (double last))))))

(defn- add-scored [acc r]
  (let [lvl (:level r) st (:stratum r) ch (:channel r)]
    (if (and (contains? (:scored-kinds la/eval-options) lvl)
             (heval/escalation-row? r la/eval-options))
      (-> acc
          (add-row [:overall] r)
          (add-row [:kind-stratum lvl st] r)
          (add-row [:kind-stratum-channel lvl st ch] r))
      acc)))

(defn- finalize [acc]
  (into {}
        (for [[k s] acc :let [n (long (:n s))]]
          [k (cond-> s
               (pos? n)
               (assoc :frac-q50-zero (/ (double (:q50-zero s)) (double n))
                      :frac-actual-zero (/ (double (:actual-zero s)) (double n))
                      :mean-forecast (/ (double (:sum-mean s)) (double n))
                      :mean-q10 (/ (double (:sum-q10 s)) (double n))
                      :mean-q50 (/ (double (:sum-q50 s)) (double n))
                      :mean-q90 (/ (double (:sum-q90 s)) (double n))
                      :mean-actual (/ (double (:sum-actual s)) (double n))
                      :mean-last (/ (double (:sum-last s)) (double n))))])))

(defn- parse-row [line]
  (let [[id lvl ch st last actual mean q10 q50 q90]
        (str/split line #"\t")]
    {:id id :level (keyword (subs lvl 1)) :channel (keyword ch)
     :stratum (keyword st)
     :last (parse-double last) :actual (parse-double actual)
     :mean (parse-double mean) :q10 (parse-double q10)
     :q50 (parse-double q50) :q90 (parse-double q90)}))

(defn bnm-diagnostics [run-dir]
  (let [dir (io/file run-dir "rows")
        files (sort (filter #(str/ends-with? (.getName ^java.io.File %) ".tsv")
                            (.listFiles dir)))]
    (-> (reduce (fn [acc f]
                  (with-open [r (io/reader f)]
                    (reduce (fn [acc line]
                              (if (str/blank? line)
                                acc
                                (add-scored acc (parse-row line))))
                            acc (line-seq r))))
                {} files)
        finalize)))

(defn holon-diagnostics [summary-path]
  (let [s (edn/read-string (slurp summary-path))]
    (or (get-in s [:diagnostics :all])
        (throw (ex-info "summary has no :diagnostics" {:path summary-path})))))

(defn- fmt [x] (if (nil? x) "  -  " (format "%.5f" (double x))))

(defn- print-overall [label d]
  (let [o (get d [:overall])]
    (println (format "%-18s n=%6d q50=0 %.4f actual=0 %.4f | mean %s q10 %s q50 %s q90 %s actual %s last %s"
                     label (:n o) (double (:frac-q50-zero o 0.0))
                     (double (:frac-actual-zero o 0.0))
                     (fmt (:mean-forecast o)) (fmt (:mean-q10 o))
                     (fmt (:mean-q50 o)) (fmt (:mean-q90 o))
                     (fmt (:mean-actual o)) (fmt (:mean-last o))))))

(defn- print-kind-stratum [label d]
  (println "-- by kind and stratum (averaged over escalation channels)")
  (println "model              kind       stratum  n     q50=0  forecast mean / q50 / q90   actual")
  (doseq [[k s] (sort-by key (filter #(= :kind-stratum (first (key %))) d))]
    (let [[_ lvl st] k]
      (println (format "%-18s %-10s %-8s %5d %.4f  %s / %s / %s  %s"
                       label (name lvl) (name st) (:n s)
                       (double (:frac-q50-zero s 0.0))
                       (fmt (:mean-forecast s)) (fmt (:mean-q50 s))
                       (fmt (:mean-q90 s)) (fmt (:mean-actual s)))))))

(defn run
  [{:keys [holon-diags bnm-run-dir out-path]
    :or {out-path "/tmp/stage3-diag.edn"}}]
  (let [hn (into (sorted-map)
                 (for [spec (str/split (or holon-diags "") #",")
                       :when (not (str/blank? spec))
                       :let [[label path] (str/split spec #"=" 2)]]
                   [(keyword label) {:path path
                                     :diagnostics (holon-diagnostics path)}]))
        bnm (when bnm-run-dir (bnm-diagnostics bnm-run-dir))
        out (cond-> {:holon (into {} (for [[k v] hn]
                                       [k (:diagnostics v)]))}
              bnm (assoc :bnm bnm))]
    (spit out-path (pr-str out))
    (println "=== stage3 diagnostics (scored escalation rows) ===")
    (println "-- overall")
    (doseq [[k {:keys [diagnostics]}] hn]
      (print-overall (name k) diagnostics))
    (when bnm (print-overall "bnm" bnm))
    (doseq [[k {:keys [diagnostics]}] hn]
      (print-kind-stratum (name k) diagnostics))
    (when bnm (print-kind-stratum "bnm" bnm))
    (println "out" out-path)
    out))

(defn -main [& _]
  (run {:holon-diags (env "BNM_AB_STAGE3_HOLON_DIAGS"
                          "baseline=/tmp/stage3-holon-subset.edn")
        :bnm-run-dir (env "BNM_AB_STAGE3_BNM_RUN"
                          "/tmp/stage3-bnm-run/data/runs/q-subset")
        :out-path (env "BNM_AB_STAGE3_DIAG_OUT" "/tmp/stage3-diag.edn")}))
