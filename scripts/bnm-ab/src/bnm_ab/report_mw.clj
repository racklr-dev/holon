(ns bnm-ab.report-mw
  (:require [clojure.edn :as edn]
            [clojure.string :as str]))

(defn mean [xs] (if (seq xs) (/ (reduce + (map double xs)) (double (count xs))) 0.0))
(defn sd [xs]
  (let [n (count xs)]
    (if (< n 2) 0.0
      (let [m (mean xs)
            v (/ (reduce + (map #(let [d (- (double %) m)] (* d d)) xs)) (double (dec n)))]
        (Math/sqrt v)))))
(defn fmt [x & [digits]]
  (let [d (or digits 4)
        scale (Math/pow 10.0 d)
        v (double x)]
    (format (str "%." (int d) "f") (/ (Math/round (* v scale)) scale))))

(defn load-result [path]
  (let [lines (str/split-lines (slurp path))
        [before after] (split-with #(not= "===RESULT===" %) lines)
        line (if (seq after) (second after) (first (remove str/blank? lines)))]
    (edn/read-string line)))

(def all-tags [:base-full-holon :base-full-bnm :base-flat-holon :base-flat-bnm
               :base-clean-holon :base-clean-bnm :legacy-default-holon
               :changepoint-holon :changepoint-bnm :changepoint-nocusum-holon])

(defn run-of [world tag] (get-in world [:runs tag]))

(defn values-across [worlds tag f]
  (mapv #(f (run-of % tag)) worlds))

(defn print-dist [label xs & [digits]]
  (println (format "%-30s mean %s sd %s [%s..%s]"
                   label (apply fmt (cons (mean xs) (if digits [digits] [])))
                   (apply fmt (cons (sd xs) (if digits [digits] [])))
                   (apply fmt (cons (apply min xs) (if digits [digits] [])))
                   (apply fmt (cons (apply max xs) (if digits [digits] []))))))

(defn paired-diff [worlds ta tb f]
  (mapv (fn [w] (- (double (f (run-of w ta))) (double (f (run-of w tb))))) worlds))

(defn print-paired [worlds label ta tb f better-low? digits]
  (let [ds (paired-diff worlds ta tb f)
        wins (if better-low?
               (count (filter neg? ds))
               (count (filter pos? ds)))]
    (println (format "%-30s diff mean %s sd %s wins %d/%d [%s..%s]"
                     label
                     (fmt (mean ds) digits) (fmt (sd ds) digits)
                     wins (count worlds)
                     (fmt (apply min ds) digits) (fmt (apply max ds) digits)))))

(defn print-worlds-paired [worlds label ta tb keyf better-low? digits]
  (print-paired worlds label ta tb (fn [r] (double (keyf r))) better-low? digits))

(defn report-block [label worlds]
  (println "================================================================")
  (println label "worlds" (count worlds) "seeds" (mapv :world-seed worlds))
  (println "-- per-run distributions across worlds --")
  (doseq [tag all-tags]
    (println (str tag))
    (doseq [[m f d] [[:log :log-score 5] [:brier :brier 5] [:crps :crps 5]
                     [:coverage :coverage 4] [:ece :ece 4]]]
      (print-dist (format "  %s" (name m)) (values-across worlds tag f) d))
    (when (= tag :base-full-holon) nil))
  (println "-- link recovery across worlds --")
  (doseq [tag [:base-full-holon :base-full-bnm :legacy-default-holon]]
    (println (str tag))
    (doseq [[k d] [[:auroc 4] [:auprc 4] [:precision-at-top-k 4]
                   [:zeroed-fraction-below-0.02 4] [:true-mean 5]
                   [:decoy-mean 5] [:decoy-max 5]]]
      (print-dist (str "  " (name k))
                  (values-across worlds tag #(get-in % [:links k])) d)))
  (println "-- paired holon - bnm --")
  (doseq [[label ta tb] [["base-full" :base-full-holon :base-full-bnm]
                         ["base-flat" :base-flat-holon :base-flat-bnm]
                         ["base-clean" :base-clean-holon :base-clean-bnm]
                         ["legacy-default vs bnm" :legacy-default-holon :base-full-bnm]]]
    (print-paired worlds (str label " log") ta tb :log-score true 5)
    (print-paired worlds (str label " brier") ta tb :brier true 5)
    (print-paired worlds (str label " crps") ta tb :crps true 5)
    (print-paired worlds (str label " coverage") ta tb :coverage true 4)
    (print-paired worlds (str label " ece") ta tb :ece true 4))
  (println "-- link paired (holon - bnm; positive = holon higher) --")
  (doseq [[label ta tb] [["base-full" :base-full-holon :base-full-bnm]
                         ["legacy-default vs bnm" :legacy-default-holon :base-full-bnm]]]
    (doseq [[k d] [[:auroc 4] [:auprc 4] [:precision-at-top-k 4]
                   [:zeroed-fraction-below-0.02 4] [:true-mean 5] [:decoy-mean 5]]]
      (print-paired worlds (str label " " (name k)) ta tb #(get-in % [:links k]) false d)))
  (println "-- hierarchy benefit (flat - full; positive = full helps) --")
  (doseq [[label full flat] [["holon" :base-full-holon :base-flat-holon]
                             ["bnm" :base-full-bnm :base-flat-bnm]]]
    (print-paired worlds (str label " log benefit") flat full :log-score false 5)
    (print-paired worlds (str label " brier benefit") flat full :brier false 5)
    (print-paired worlds (str label " crps benefit") flat full :crps false 5))
  (println "-- decoy cost (full - clean; positive = decoys hurt) --")
  (doseq [[label full clean] [["holon" :base-full-holon :base-clean-holon]
                              ["bnm" :base-full-bnm :base-clean-bnm]]]
    (print-paired worlds (str label " log cost") full clean :log-score false 5)
    (print-paired worlds (str label " brier cost") full clean :brier false 5)
    (print-paired worlds (str label " crps cost") full clean :crps false 5))
  (println "-- changepoint tracked r/leaf3 ch1 --")
  (doseq [tag [:changepoint-holon :changepoint-bnm :changepoint-nocusum-holon]]
    (println (str tag))
    (doseq [[label f d] [["recovery" #(get-in % [:tracked :recovery-time]) 2]
                         ["log" #(get-in % [:tracked :log-score]) 5]
                         ["brier" #(get-in % [:tracked :brier]) 5]
                         ["crps" #(get-in % [:tracked :crps]) 5]
                         ["coverage" #(get-in % [:tracked :coverage]) 4]]]
      (print-dist (str "  " label) (values-across worlds tag f) d)))
  (println "-- changepoint paired holon - bnm --")
  (doseq [[label f better-low? d] [["recovery" #(get-in % [:tracked :recovery-time]) true 2]
                                   ["tracked log" #(get-in % [:tracked :log-score]) true 5]
                                   ["tracked brier" #(get-in % [:tracked :brier]) true 5]
                                   ["tracked crps" #(get-in % [:tracked :crps]) true 5]
                                   ["tracked coverage" #(get-in % [:tracked :coverage]) true 4]]]
    (print-paired worlds (str "holon vs bnm " label) :changepoint-holon :changepoint-bnm f better-low? d))
  (doseq [[label f better-low? d] [["recovery" #(get-in % [:tracked :recovery-time]) true 2]
                                   ["tracked log" #(get-in % [:tracked :log-score]) true 5]
                                   ["tracked brier" #(get-in % [:tracked :brier]) true 5]
                                   ["tracked crps" #(get-in % [:tracked :crps]) true 5]]]
    (print-paired worlds (str "nocusum vs default " label) :changepoint-nocusum-holon :changepoint-holon f better-low? d)))

(defn -main [& _]
  (let [r (load-result (or (System/getenv "BNM_AB_MW") "mw.out"))
        worlds (:worlds r)
        ref (:reference r)]
    (println "contract" (:contract r))
    (report-block "MULTI-WORLD" worlds)
    (when ref (report-block "REFERENCE seed 12345" [ref]))))
