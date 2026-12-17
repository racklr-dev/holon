(ns bnm-ab.stage1b
  "Bounded GDELT early subset one-step next-week A/B: holon vs bnm vs
  persistence, 3-bin mean and running climatology, in raw event counts per
  weekly bin per node/channel (simplified direct observe! contract)."
  (:require [bnm-ab.metrics :as mt]
            [bnm-ab.adapter :as a]
            [bnm.model :as bnm]
            [holon.lattice.model :as lat]
            [augur.math :as m]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]))

(def base (or (System/getenv "BNM_AB_WORK") "stage1b"))
(def C 6)
(def bin-start 469)
(def bin-end 768)
(def burn-bins 200)
(def eval-bins 100)
(def sims 64)

(defn load-structure []
  (:structure (edn/read-string (slurp (str base "/subset-structure.edn")))))

(defn load-bins [structure]
  (let [ids (mapv :id (:nodes structure))
        n (count ids)
        by-id (into {} (map (fn [id] [id (double-array C)]) ids))
        bins (vec (repeatedly (- (inc bin-end) bin-start)
                               (fn [] (into {} (map (fn [id] [id (double-array C)]) ids)))))]
    (with-open [r (io/reader (str base "/subset.raw.tsv"))]
      (doseq [line (line-seq r)]
        (let [[b id c v] (str/split line #"\t" -1)
              idx (- (parse-long b) bin-start)]
          (aset ^doubles (get (nth bins idx) id) (parse-long c) (parse-double v)))))
    bins))

(defn max-em-disagreement [info]
  (if-let [d (:disagreement (:emergent info))]
    (let [^doubles d d]
      (loop [c 0 m 0.0] (if (< c (alength d)) (recur (inc c) (max m (aget d c))) m)))
    0.0))

(defn- method-index [m] (case m :persistence 0 :three-bin-mean 1 :climatology 2 :bnm 3 :holon 4))

(defn run []
  (mt/self-test)
  (let [structure (load-structure)
        ids (mapv :id (:nodes structure))
        n (count ids)
        idx (into {} (map-indexed (fn [i id] [id i]) ids))
        bins (load-bins structure)
        nb (count bins)
        hm0 (lat/create structure {:channels 6})
        bm0 (bnm/create structure {})
        bg (m/rng 424242)
        log-sum (double-array 5)
        brier-sum (double-array 5)
        crps-sum (double-array 5)
        cov-sum (double-array 5)
        rel-c (double-array 50)
        rel-p (double-array 50)
        rel-o (double-array 50)
        nrows (volatile! 0)
        d-log-sum (volatile! 0.0)
        d-brier-sum (volatile! 0.0)
        d-crps-sum (volatile! 0.0)
        d-brier-sq (volatile! 0.0)
        d-crps-sq (volatile! 0.0)
        win-brier (volatile! 0)
        win-crps (volatile! 0)
        win-log (volatile! 0)
        ysum (double-array (* n C)) ; running sum for climatology
        observed (volatile! 0)
        ntotal (* nb n C)
        ;; We run one online pass; eval predictions are issued before observe.
        result
        (loop [t 0 hm hm0 bm bm0]
          (if (< t nb)
            (let [bin (nth bins t)
                  eval? (and (>= t burn-bins) (< t (+ burn-bins eval-bins)))
                  hpoints (when eval? (a/holon-points hm))
                  h-sum (when eval? (a/forecast-summary :holon hm 1 sims))
                  b-sum (when eval? (a/forecast-summary :bnm bm 1 sims))
                  hm2 (a/observe-model! :holon hm t bin)
                  bm2 (a/observe-model! :bnm bm t bin)
                  bpoints (when eval? (a/bnm-points bm2 ids))]
              (when eval?
                (let [prev1 (nth bins (dec t))
                      prev2 (nth bins (- t 2))
                      prev3 (nth bins (- t 3))]
                  (doseq [id ids]
                    (let [i (idx id)
                          ^doubles yarr (get bin id)
                          ^doubles p1 (get prev1 id)
                          ^doubles p2 (get prev2 id)
                          ^doubles p3 (get prev3 id)
                          ^doubles hpt (get hpoints id)
                          ^doubles bpt (get bpoints id)
                          hmap (get h-sum id)
                          bmap (get b-sum id)
                          ^doubles hpany (:p-any hmap)
                          ^doubles hlo (:lo hmap)
                          ^doubles hhi (:hi hmap)
                          hsamps (:samples hmap)
                          ^doubles bpany (:p-any bmap)
                          ^doubles blo (:lo bmap)
                          ^doubles bhi (:hi bmap)
                          bsamps (:samples bmap)]
                      (dotimes [c C]
                        (let [y (aget yarr c)
                              pp1 (aget p1 c)
                              pp2 (aget p2 c)
                              pp3 (aget p3 c)
                              m3 (/ (+ (double pp1) (double pp2) (double pp3)) 3.0)
                              clim (/ (aget ysum (+ (* i C) c)) (double t))
                              pts [pp1 m3 clim (aget bpt c) (aget hpt c)]
                              panyi (double-array 5)
                              lo (double-array 5)
                              hi (double-array 5)
                              crpsi (double-array 5)
                              logi (double-array 5)
                              ;; baseline empirical Poisson draws
                              base-samps (object-array 3)]
                          ;; draw baseline samples for methods 0..2
                          (dotimes [mi 3]
                            (let [arr (double-array sims)]
                              (dotimes [k sims]
                                (aset arr k (double (m/poisson! bg (Math/max 0.0 (double (nth pts mi)))))))
                              (aset base-samps mi arr)))
                          (dotimes [mi 5]
                            (let [arr (if (< mi 3)
                                        (aget base-samps mi)
                                        (let [samps (if (= mi 3) bsamps hsamps)]
                                          (nth samps c)))
                                  lam (double (nth pts mi))]
                              (aset logi mi (mt/poisson-log-score (double y) lam))
                              (aset panyi mi (mt/p-any-samples arr))
                              (aset crpsi mi (mt/crps-samples arr (double y)))
                              (let [[l h] (mt/interval-bounds arr)]
                                (aset lo mi l) (aset hi mi h))))
                          (dotimes [mi 5]
                            (let [y_d (double y)
                                  br (mt/brier-exceedance (aget panyi mi) y_d)
                                  cv (mt/coverage (aget lo mi) (aget hi mi) y_d)
                                  cp (aget crpsi mi)
                                  pp (aget panyi mi)
                                  b (max 0 (min 9 (int (* 10.0 pp))))]
                              (aset log-sum mi (+ (aget log-sum mi) (aget logi mi)))
                              (aset brier-sum mi (+ (aget brier-sum mi) br))
                              (aset crps-sum mi (+ (aget crps-sum mi) cp))
                              (aset cov-sum mi (+ (aget cov-sum mi) cv))
                              (let [k (+ (* mi 10) b)]
                                (aset rel-c k (+ (aget rel-c k) 1.0))
                                (aset rel-p k (+ (aget rel-p k) pp))
                                (aset rel-o k (+ (aget rel-o k) (if (> y_d 0.0) 1.0 0.0))))))
                          ;; paired holon(4) - bnm(3), once per row
                          (let [y_d (double y)
                                dlog (- (aget logi 4) (aget logi 3))
                                dbr (- (mt/brier-exceedance (aget panyi 4) y_d)
                                       (mt/brier-exceedance (aget panyi 3) y_d))
                                dcr (- (aget crpsi 4) (aget crpsi 3))]
                            (vswap! d-log-sum + dlog)
                            (vswap! d-brier-sum + dbr)
                            (vswap! d-crps-sum + dcr)
                            (vswap! d-brier-sq + (* dbr dbr))
                            (vswap! d-crps-sq + (* dcr dcr))
                            (when (< dbr 0.0) (vswap! win-brier inc))
                            (when (< dcr 0.0) (vswap! win-crps inc))
                            (when (< dlog 0.0) (vswap! win-log inc)))
                          (vswap! nrows inc)))))))
              ;; running climatology sums include burn-in and eval bins
              (doseq [id ids]
                (let [i (idx id)
                      ^doubles yarr (get bin id)]
                  (dotimes [c C]
                    (aset ysum (+ (* i C) c)
                          (+ (aget ysum (+ (* i C) c)) (aget yarr c))))))
              (recur (inc t) hm2 bm2))
            {:hm hm :bm bm}))
        rows (long @nrows)
        total-pairs (* rows 65)
        mean (fn [^double s] (if (pos? rows) (/ s (double rows)) 0.0))
        sd (fn [^double sumsq ^double sum]
             (if (> rows 1)
               (let [m (/ sum (double rows))
                     v (/ (- sumsq (* (double rows) m m)) (double (dec rows)))]
                 (Math/sqrt (Math/max 0.0 v)))
               0.0))
        rel-stats (fn [mi]
                    (let [bins (mapv (fn [b]
                                       (let [k (+ (* mi 10) b)
                                             cnt (aget rel-c k)]
                                         {:lo (* 0.1 b) :hi (* 0.1 (inc b)) :n (long cnt)
                                          :mean-p (if (pos? cnt) (/ (aget rel-p k) cnt) 0.0)
                                          :empirical (if (pos? cnt) (/ (aget rel-o k) cnt) 0.0)}))
                                     (range 10))
                          tot (reduce + (map :n bins))]
                      {:n (long tot)
                       :ece (if (pos? tot)
                              (reduce + (map (fn [b]
                                               (* (/ (double (:n b)) (double tot))
                                                  (Math/abs (- (double (:mean-p b)) (double (:empirical b))))))
                                             bins))
                              0.0)
                       :bins bins}))
        methods [:persistence :three-bin-mean :climatology :bnm :holon]
        models
        (into {} (for [mi (range 5)
                       :let [m (nth methods mi)]]
                   [m {:log-score (mean (aget log-sum mi))
                       :brier (mean (aget brier-sum mi))
                       :crps (mean (aget crps-sum mi))
                       :coverage (mean (aget cov-sum mi))
                       :reliability (rel-stats mi)}]))]
    {:contract {:structure-nodes n
                :bin-range [bin-start bin-end]
                :burn-bins burn-bins :eval-bins eval-bins
                :eval-bin-range [(+ bin-start burn-bins) bin-end]
                :sims sims
                :units "raw events per weekly bin per node/channel" :normalization "raw counts fed directly to both models; bnm :exposure empty => unit 1.0"
                :rows rows}
     :methods models
     :paired-holon-minus-bnm {:n rows
                              :log-mean (mean @d-log-sum)
                              :brier-mean (mean @d-brier-sum)
                              :brier-sd (sd @d-brier-sq @d-brier-sum)
                              :crps-mean (mean @d-crps-sum)
                              :crps-sd (sd @d-crps-sq @d-crps-sum)
                              :brier-wins (long @win-brier)
                              :crps-wins (long @win-crps)
                              :log-wins (long @win-log)}}))

(defn -main [& _]
  (let [r (run)]
    (println "===RESULT===")
    (prn r)))
