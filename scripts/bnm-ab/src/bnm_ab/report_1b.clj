(ns bnm-ab.report-1b
  (:require [clojure.edn :as edn]))

(defn fmt [x & [d]]
  (let [d (or d 5)
        scale (Math/pow 10.0 d)
        v (double x)]
    (format (str "%." (int d) "f") (/ (Math/round (* v scale)) scale))))

(defn -main [& _]
  (let [path (or (System/getenv "BNM_AB_STAGE1B") "stage1b_result.edn")
        r (edn/read-string (slurp path))
        methods [:persistence :three-bin-mean :climatology :bnm :holon]]
    (println "contract" (:contract r))
    (println "method | log | macro-log | brier | crps | cover80 | ece")
    (doseq [m methods]
      (let [v (get-in r [:methods m])]
        (println (format "%-14s %s %s %s %s %s %s" (name m)
                         (fmt (:log-score v) 5)
                         (fmt (get-in v [:macro :log-score]) 5)
                         (fmt (:brier v) 5)
                         (fmt (:crps v) 5)
                         (fmt (:coverage v) 4)
                         (fmt (get-in v [:reliability :ece]) 4)))))
    (println "volume strata (low / mid / high burn-in volume terciles):")
    (doseq [m methods]
      (let [st (get-in r [:methods m :strata])]
        (println (format "%-14s low[log %s brier %s crps %s cov %s] mid[log %s brier %s crps %s cov %s] high[log %s brier %s crps %s cov %s]"
                         (name m)
                         (fmt (get-in st [:low :log-score]) 4)
                         (fmt (get-in st [:low :brier]) 4)
                         (fmt (get-in st [:low :crps]) 4)
                         (fmt (get-in st [:low :coverage]) 4)
                         (fmt (get-in st [:mid :log-score]) 4)
                         (fmt (get-in st [:mid :brier]) 4)
                         (fmt (get-in st [:mid :crps]) 4)
                         (fmt (get-in st [:mid :coverage]) 4)
                         (fmt (get-in st [:high :log-score]) 4)
                         (fmt (get-in st [:high :brier]) 4)
                         (fmt (get-in st [:high :crps]) 4)
                         (fmt (get-in st [:high :coverage]) 4)))))
    (println "paired holon - bnm:" (pr-str (:paired-holon-minus-bnm r)))))
