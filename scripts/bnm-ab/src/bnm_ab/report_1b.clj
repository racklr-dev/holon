(ns bnm-ab.report-1b
  (:require [clojure.edn :as edn]
            [clojure.string :as str]))

(defn mean [xs] (if (seq xs) (/ (reduce + (map double xs)) (double (count xs))) 0.0))
(defn fmt [x & [d]]
  (let [d (or d 5)
        scale (Math/pow 10.0 d)
        v (double x)]
    (format (str "%." (int d) "f") (/ (Math/round (* v scale)) scale))))

(defn -main [& _]
  (let [path (or (System/getenv "BNM_AB_STAGE1B") "stage1b_result.edn")
        r (edn/read-string (slurp path))]
    (println "contract" (:contract r))
    (println "method | log | brier | crps | cover80 | ece")
    (doseq [m [:persistence :three-bin-mean :climatology :bnm :holon]]
      (let [v (get-in r [:methods m])]
        (println (format "%-14s %s %s %s %s %s" (name m)
                         (fmt (:log-score v) 5) (fmt (:brier v) 5)
                         (fmt (:crps v) 5) (fmt (:coverage v) 4)
                         (fmt (get-in v [:reliability :ece]) 4)))))
    (let [p (:paired-holon-minus-bnm r)]
      (println "paired holon - bnm (n" (:n p) "rows):"
               (pr-str p)))))
