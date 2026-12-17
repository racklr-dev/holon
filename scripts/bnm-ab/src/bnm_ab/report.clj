(ns bnm-ab.report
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
        line (if (seq after)
               (second after)
               (first (remove str/blank? lines)))]
    (edn/read-string line)))

(defn run-by-label [res label]
  (first (filter #(= label (:label %)) (:runs res))))

(defn diff-vec [a b] (mapv - a b))

(defn summarize-paired [label a b]
  (let [d-log (- (double (:log-score a)) (double (:log-score b)))
        d-brier (diff-vec (:brier a) (:brier b))
        d-cov (diff-vec (:coverage a) (:coverage b))
        d-covabs (mapv (fn [x] (- (Math/abs (- (double x) 0.8))
                                  (Math/abs (- (double (+ x 0.0)) 0.8)))) [])
        wins-brier (count (filter neg? d-brier))
        wins-log (if (neg? d-log) 1 0)]
    (println (format "%-12s log(a) %.5f log(b) %.5f diff %+.5f | brier a %.5f b %.5f diff %+.5f ±%.5f wins(a<b) %d/%d | cov a %.4f b %.4f diff %+.4f"
                     label (double (:log-score a)) (double (:log-score b)) d-log
                     (mean (:brier a)) (mean (:brier b)) (mean d-brier) (sd d-brier)
                     wins-brier (count (:brier a))
                     (mean (:coverage a)) (mean (:coverage b)) (mean d-cov)))))

(defn main [& _]
  (let [res (load-result (or (System/getenv "BNM_AB_STAGE1A") "stage1a.out"))
        c (:contract res)
        g #(run-by-label res %)]
    (println "=== contract ===")
    (println "metrics-self-test" (:metrics-self-test c)
             "sims" (:sims c) "seeds" (:seeds c)
             "burn" (:burn-in c) "total" (:total-bins c))
    (println "structures" (:structures c))
    (println "obs meta" (:obs c))
    (println "holon config" (:holon-config c))
    (println "bnm config" (:bnm-config c))
    (println "=== link recovery (full structure) ===")
    (doseq [l ["base-full-holon" "base-full-bnm" "base-full-holon-share-ablation"]]
      (let [r (g l)]
        (println l (pr-str (dissoc (:links r) :selected-at-0.05)))))
    (println "=== overall run metrics ===")
    (doseq [r (:runs res)]
      (println (format "%-24s log %.5f brier %.5f±%.5f cov %.4f±%.4f ece %.4f ms %d"
                       (:label r) (double (:log-score r))
                       (mean (:brier r)) (sd (:brier r))
                       (mean (:coverage r)) (sd (:coverage r))
                       (double (:ece (:reliability r))) (long (:ms r)))))
    (println "=== paired holon - bnm ===")
    (doseq [[l1 l2 tag] [["base-full-holon" "base-full-bnm" "base-full"]
                         ["base-flat-holon" "base-flat-bnm" "base-flat"]
                         ["base-clean-holon" "base-clean-bnm" "base-clean"]
                         ["base-full-holon-share-ablation" "base-full-bnm" "share-ablation-vs-bnm"]]]
      (summarize-paired tag (g l1) (g l2)))
    (println "=== hierarchy benefit: flat - full (positive log/brier = hierarchy helps) ===")
    (doseq [[full flat tag] [["base-full-holon" "base-flat-holon" "holon"]
                             ["base-full-bnm" "base-flat-bnm" "bnm"]]]
      (let [f (g full) fl (g flat)
            d-log (- (double (:log-score fl)) (double (:log-score f)))
            d-brier (diff-vec (:brier fl) (:brier f))]
        (println (format "%-5s log flat %.5f full %.5f benefit %+.5f | brier benefit %+.5f ±%.5f (flat<full? %d/%d)"
                         tag (double (:log-score fl)) (double (:log-score f)) d-log
                         (mean d-brier) (sd d-brier) (count (filter neg? d-brier)) (count d-brier)))))
    (println "=== decoy cost: full - clean (positive = decoys hurt) ===")
    (doseq [[full clean tag] [["base-full-holon" "base-clean-holon" "holon"]
                              ["base-full-bnm" "base-clean-bnm" "bnm"]]]
      (let [f (g full) cl (g clean)
            d-log (- (double (:log-score f)) (double (:log-score cl)))
            d-brier (diff-vec (:brier f) (:brier cl))]
        (println (format "%-5s log full %.5f clean %.5f cost %+.5f | brier cost %+.6f ±%.6f"
                         tag (double (:log-score f)) (double (:log-score cl)) d-log
                         (mean d-brier) (sd d-brier)))))
    (println "=== changepoint tracked r/leaf3 ch1 (post-shift 200 bins) ===")
    (doseq [l ["changepoint-holon" "changepoint-bnm" "changepoint-cusum-holon"]]
      (let [r (g l) tr (:tracked r)]
        (println (format "%-26s recovery %s log %.5f brier %.5f±%.5f cov %.4f | overall log %.5f brier %.5f cov %.4f"
                         l (:recovery-time tr)
                         (double (:log-score tr))
                         (mean (:brier tr)) (sd (:brier tr)) (mean (:coverage tr))
                         (double (:log-score r)) (mean (:brier r)) (mean (:coverage r))))))
    (println "=== reliability bins (pooled) ===")
    (doseq [l ["base-full-holon" "base-full-bnm" "base-full-holon-share-ablation"]]
      (let [r (g l)]
        (println l "ece" (:ece (:reliability r)))
        (doseq [b (:bins (:reliability r)) :when (pos? (:n b))]
          (println (format "  [%.1f,%.1f) n=%d p=%.3f emp=%.3f"
                           (:lo b) (:hi b) (:n b) (:mean-p b) (:empirical b))))))))

(main)
