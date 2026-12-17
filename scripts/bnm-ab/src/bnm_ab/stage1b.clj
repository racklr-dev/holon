(ns bnm-ab.stage1b
  "Bounded GDELT early subset one-step next-week A/B: holon vs bnm vs
  persistence, 3-bin mean and running climatology. Units are selectable:
  :raw counts (bnm :exposure empty, unit=1) or :normalized (bnm.series
  exposure EMA, scale 1000; bnm :exposure {\"gdelt\" e_t} so its production
  unit=scale/e_t matches). Micro, macro and volume-stratum metrics are
  reported."
  (:require [bnm-ab.metrics :as mt]
            [bnm-ab.adapter :as a]
            [bnm-ab.lattice-adapter :as la]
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

(defn parse-int-list [s]
  (mapv parse-long (str/split s #",")))

(defn load-structure []
  (:structure (edn/read-string (slurp (str base "/subset-structure.edn")))))

(defn load-manifest []
  (edn/read-string (slurp (str base "/subset-manifest.edn"))))

(defn load-bins [structure units]
  (let [ids (mapv :id (:nodes structure))
        path (str base (if (= units "normalized") "/subset.norm.tsv" "/subset.raw.tsv"))
        bins (vec (repeatedly (- (inc bin-end) bin-start)
                              (fn [] (into {} (map (fn [id] [id (double-array C)]) ids)))))]
    (with-open [r (io/reader path)]
      (doseq [line (line-seq r)]
        (let [[b id c v] (str/split line #"\t" -1)
              idx (- (parse-long b) bin-start)]
          (aset ^doubles (get (nth bins idx) id) (parse-long c) (parse-double v)))))
    bins))

(defn- mean [xs] (if (seq xs) (/ (reduce + (map double xs)) (double (count xs))) 0.0))

(defn run []
  (mt/self-test)
  (let [units (or (System/getenv "BNM_AB_UNITS") "raw")
        raw? (= units "raw")
        norm? (= units "normalized")
        _ (when-not (or raw? norm?)
            (throw (ex-info "BNM_AB_UNITS must be raw or normalized" {:units units})))
        mc-seeds (if-let [s (System/getenv "BNM_AB_MC_SEEDS")]
                   (parse-int-list s)
                   [1])
        nseeds (count mc-seeds)
        structure (load-structure)
        manifest (load-manifest)
        exposures (mapv :exposure (:bins manifest))
        ids (mapv :id (:nodes structure))
        n (count ids)
        nseries (* n C)
        idx (into {} (map-indexed (fn [i id] [id i]) ids))
        bins (load-bins structure units)
        nb (count bins)
        hm0 (la/create-holon structure {:channels 6})
        bm0 (bnm/create structure {})
        base-rngs (mapv (fn [s] (m/rng (+ 424242 (long s)))) mc-seeds)
        log-sum (double-array 5)
        brier-sum (double-array 5)
        crps-sum (double-array 5)
        cov-sum (double-array 5)
        rel-c (double-array 50)
        rel-p (double-array 50)
        rel-o (double-array 50)
        s-log (double-array (* 5 nseries))
        s-brier (double-array (* 5 nseries))
        s-crps (double-array (* 5 nseries))
        s-cov (double-array (* 5 nseries))
        nrows-log (volatile! 0)
        nrows-dist (volatile! 0)
        d-log-sum (volatile! 0.0)
        d-brier-sum (volatile! 0.0)
        d-brier-sq (volatile! 0.0)
        d-crps-sum (volatile! 0.0)
        d-crps-sq (volatile! 0.0)
        win-brier (volatile! 0)
        win-crps (volatile! 0)
        win-log (volatile! 0)
        ysum (double-array nseries)
        ;; series burn-in volume for volume strata
        series-volume (double-array nseries)
        _ (doseq [t (range burn-bins)
                  id ids
                  :let [i (idx id)
                        ^doubles yarr (get (nth bins t) id)]]
            (dotimes [c C]
              (aset series-volume (+ (* i C) c)
                    (+ (aget series-volume (+ (* i C) c)) (aget yarr c)))))
        result
        (loop [t 0 hm hm0 bm bm0]
          (if (< t nb)
            (let [bin (nth bins t)
                  eval? (and (>= t burn-bins) (< t (+ burn-bins eval-bins)))
                  e-t (when norm? (double (nth exposures t)))
                  hpoints (when eval? (a/holon-points hm))
                  hsums (when eval?
                          (mapv (fn [s] (a/forecast-summary :holon hm s sims)) mc-seeds))
                  bsums (when eval?
                          (mapv (fn [s] (a/forecast-summary :bnm bm s sims)) mc-seeds))
                  bm-in (if norm? (assoc bm :exposure {"gdelt" e-t}) bm)
                  hm2 (if eval?
                        (a/observe-model! :holon hm t bin)
                        (a/observe-model! :holon hm t bin))
                  bm2 (a/observe-model! :bnm bm-in t bin)
                  bpoints (when eval? (a/bnm-points bm2 ids))]
              (when eval?
                (let [prev1 (nth bins (dec t))
                      prev2 (nth bins (- t 2))
                      prev3 (nth bins (- t 3))]
                  ;; point log scores once per row
                  (doseq [id ids]
                    (let [i (idx id)
                          ^doubles yarr (get bin id)
                          ^doubles p1 (get prev1 id)
                          ^doubles p2 (get prev2 id)
                          ^doubles p3 (get prev3 id)
                          ^doubles hpt (get hpoints id)
                          ^doubles bpt (get bpoints id)]
                      (dotimes [c C]
                        (let [y (aget yarr c)
                              m3 (/ (+ (double (aget p1 c)) (double (aget p2 c))
                                       (double (aget p3 c))) 3.0)
                              clim (/ (aget ysum (+ (* i C) c)) (double t))
                              pts [(aget p1 c) m3 clim (aget bpt c) (aget hpt c)]
                              sidx (+ (* i C) c)
                              logi (double-array 5)]
                          (dotimes [mi 5]
                            (aset logi mi (mt/poisson-log-score (double y) (double (nth pts mi))))
                            (aset log-sum mi (+ (aget log-sum mi) (aget logi mi)))
                            (aset s-log (+ (* mi nseries) sidx)
                                  (+ (aget s-log (+ (* mi nseries) sidx)) (aget logi mi))))
                          (vswap! nrows-log inc)
                          (let [dlog (- (aget logi 4) (aget logi 3))]
                            (vswap! d-log-sum + dlog)
                            (when (< dlog 0.0) (vswap! win-log inc)))))))
                  ;; distributional metrics per forecast MC seed
                  (loop [si 0]
                    (when (< si nseeds)
                      (let [bg (nth base-rngs si)
                            hsum (nth hsums si)
                            bsum (nth bsums si)]
                        (doseq [id ids]
                          (let [i (idx id)
                                ^doubles yarr (get bin id)
                                ^doubles p1 (get prev1 id)
                                ^doubles p2 (get prev2 id)
                                ^doubles p3 (get prev3 id)
                                hmap (get hsum id)
                                bmap (get bsum id)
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
                                    y_d (double y)
                                    m3 (/ (+ (double (aget p1 c)) (double (aget p2 c))
                                             (double (aget p3 c))) 3.0)
                                    clim (/ (aget ysum (+ (* i C) c)) (double t))
                                    base-pts [(aget p1 c) m3 clim]
                                    panyi (double-array 5)
                                    crpsi (double-array 5)
                                    bri (double-array 5)
                                    covi (double-array 5)
                                    base-samps (object-array 3)]
                                (dotimes [mi 3]
                                  (let [arr (double-array sims)
                                        lam (Math/max 0.0 (double (nth base-pts mi)))]
                                    (dotimes [k sims]
                                      (aset arr k (double (m/poisson! bg lam))))
                                    (aset base-samps mi arr)))
                                (dotimes [mi 3]
                                  (let [^doubles arr (aget base-samps mi)]
                                    (aset panyi mi (mt/p-any-samples arr))
                                    (let [[l h] (mt/interval-bounds arr)]
                                      (aset covi mi (mt/coverage l h y_d)))
                                    (aset crpsi mi (mt/crps-samples arr y_d))))
                                (aset panyi 3 (mt/p-any-samples (nth bsamps c)))
                                (aset panyi 4 (mt/p-any-samples (nth hsamps c)))
                                (aset covi 3 (mt/coverage (aget blo c) (aget bhi c) y_d))
                                (aset covi 4 (mt/coverage (aget hlo c) (aget hhi c) y_d))
                                (aset crpsi 3 (mt/crps-samples (nth bsamps c) y_d))
                                (aset crpsi 4 (mt/crps-samples (nth hsamps c) y_d))
                                (let [sidx (+ (* i C) c)]
                                  (dotimes [mi 5]
                                    (let [br (mt/brier-exceedance (aget panyi mi) y_d)
                                          pp (aget panyi mi)
                                          b (max 0 (min 9 (int (* 10.0 pp))))]
                                      (aset bri mi br)
                                      (aset brier-sum mi (+ (aget brier-sum mi) br))
                                      (aset cov-sum mi (+ (aget cov-sum mi) (aget covi mi)))
                                      (aset crps-sum mi (+ (aget crps-sum mi) (aget crpsi mi)))
                                      (aset s-brier (+ (* mi nseries) sidx)
                                            (+ (aget s-brier (+ (* mi nseries) sidx)) br))
                                      (aset s-cov (+ (* mi nseries) sidx)
                                            (+ (aget s-cov (+ (* mi nseries) sidx)) (aget covi mi)))
                                      (aset s-crps (+ (* mi nseries) sidx)
                                            (+ (aget s-crps (+ (* mi nseries) sidx)) (aget crpsi mi)))
                                      (let [k (+ (* mi 10) b)]
                                        (aset rel-c k (+ (aget rel-c k) 1.0))
                                        (aset rel-p k (+ (aget rel-p k) pp))
                                        (aset rel-o k (+ (aget rel-o k) (if (> y_d 0.0) 1.0 0.0)))))))
                                (vswap! nrows-dist inc)
                                (let [dbr (- (aget bri 4) (aget bri 3))
                                      dcr (- (aget crpsi 4) (aget crpsi 3))]
                                  (vswap! d-brier-sum + dbr)
                                  (vswap! d-brier-sq + (* dbr dbr))
                                  (vswap! d-crps-sum + dcr)
                                  (vswap! d-crps-sq + (* dcr dcr))
                                  (when (< dbr 0.0) (vswap! win-brier inc))
                                  (when (< dcr 0.0) (vswap! win-crps inc)))))))
                        (recur (inc si)))))))
              ;; running climatology sums include burn-in and eval bins
              (doseq [id ids]
                (let [i (idx id)
                      ^doubles yarr (get bin id)]
                  (dotimes [c C]
                    (aset ysum (+ (* i C) c)
                          (+ (aget ysum (+ (* i C) c)) (aget yarr c))))))
              (recur (inc t) hm2 bm2))
            {:hm hm :bm bm}))
        nl (long @nrows-log)
        nd (long @nrows-dist)
        rows-log (long (/ nl 1)) ; rows count (one per eval row, log once)
        rows-eval (long (* nseries eval-bins))
        mean-scalar (fn [^double s ^long n] (if (pos? n) (/ s (double n)) 0.0))
        sd-scalar (fn [^double sumsq ^double sum ^long n]
                    (if (> n 1)
                      (let [m (/ sum (double n))
                            v (/ (- sumsq (* (double n) m m)) (double (dec n)))]
                        (Math/sqrt (Math/max 0.0 v)))
                      0.0))
        rel-stats (fn [mi]
                    (let [bs (mapv (fn [b]
                                     (let [k (+ (* mi 10) b)
                                           cnt (aget rel-c k)]
                                       {:lo (* 0.1 b) :hi (* 0.1 (inc b)) :n (long cnt)
                                        :mean-p (if (pos? cnt) (/ (aget rel-p k) cnt) 0.0)
                                        :empirical (if (pos? cnt) (/ (aget rel-o k) cnt) 0.0)}))
                                   (range 10))
                          tot (reduce + (map :n bs))]
                      {:n (long tot)
                       :ece (if (pos? tot)
                              (reduce + (map (fn [b]
                                               (* (/ (double (:n b)) (double tot))
                                                  (Math/abs (- (double (:mean-p b)) (double (:empirical b))))))
                                             bs))
                              0.0)
                       :bins bs}))
        methods [:persistence :three-bin-mean :climatology :bnm :holon]
        ;; volume stratum terciles by burn-in series volume
        order (vec (sort-by (fn [sidx] (aget series-volume (long sidx))) (range nseries)))
        n-low (quot nseries 3)
        n-mid (quot nseries 3)
        n-high (- nseries n-low n-mid)
        strata-idx [(subvec order 0 n-low)
                    (subvec order n-low (+ n-low n-mid))
                    (subvec order (+ n-low n-mid) nseries)]
        strata-names [:low :mid :high]
        stratum-sum (fn [^doubles arr ^long mi ^long cnt-per-series sidxs]
                      (let [base (* mi nseries)]
                        (/ (reduce + (map (fn [sx] (aget arr (+ base (long sx)))) sidxs))
                           (double (* (max 1 (count sidxs)) cnt-per-series)))))
        log-count eval-bins
        dist-count (* eval-bins nseeds)
        metric-map (fn [mi]
                     {:log-score (mean-scalar (aget log-sum mi) nl)
                      :brier (mean-scalar (aget brier-sum mi) nd)
                      :crps (mean-scalar (aget crps-sum mi) nd)
                      :coverage (mean-scalar (aget cov-sum mi) nd)
                      :reliability (rel-stats mi)})
        macro-map (fn [mi]
                    (let [base (* mi nseries)]
                      {:log-score (mean-scalar (reduce + (map #(aget s-log (+ base %)) (range nseries)))
                                               (* nseries log-count))
                       :brier (mean-scalar (reduce + (map #(aget s-brier (+ base %)) (range nseries)))
                                           (* nseries dist-count))
                       :crps (mean-scalar (reduce + (map #(aget s-crps (+ base %)) (range nseries)))
                                          (* nseries dist-count))
                       :coverage (mean-scalar (reduce + (map #(aget s-cov (+ base %)) (range nseries)))
                                              (* nseries dist-count))}))
        strata-map (fn [mi]
                     (into {}
                           (for [[sname sidxs] (map vector strata-names strata-idx)]
                             [sname {:log-score (stratum-sum s-log mi log-count sidxs)
                                     :brier (stratum-sum s-brier mi dist-count sidxs)
                                     :crps (stratum-sum s-crps mi dist-count sidxs)
                                     :coverage (stratum-sum s-cov mi dist-count sidxs)}])))
        models (into {}
                     (for [mi (range 5)
                           :let [m (nth methods mi)]]
                       [m (assoc (metric-map mi)
                                 :macro (macro-map mi)
                                 :strata (strata-map mi))]))]
    {:contract {:units units
                :normalization (if raw?
                                 "raw weekly counts; bnm :exposure empty => unit 1.0"
                                 "events per 1000 source events (bnm.series EMA exposure 0.08); bnm :exposure {\"gdelt\" e_t} => unit=1000/e_t")
                :structure-nodes n :bin-range [bin-start bin-end]
                :burn-bins burn-bins :eval-bins eval-bins
                :eval-bin-range [(+ bin-start burn-bins) bin-end]
                :sims sims :mc-seeds mc-seeds
                :rows-eval rows-eval :rows-log rows-log :rows-dist nd
                :series nseries
                :strata-counts {:low (count (nth strata-idx 0))
                                :mid (count (nth strata-idx 1))
                                :high (count (nth strata-idx 2))}
                :strata-volume-cutoffs [(aget series-volume (long (last (nth strata-idx 0))))
                                        (aget series-volume (long (last (nth strata-idx 1))))]
                :baseline-mc-seeds mc-seeds}
     :methods models
     :paired-holon-minus-bnm {:n-log rows-eval :n-dist nd
                              :log-mean (mean-scalar @d-log-sum nl)
                              :brier-mean (mean-scalar @d-brier-sum nd)
                              :brier-sd (sd-scalar @d-brier-sq @d-brier-sum nd)
                              :crps-mean (mean-scalar @d-crps-sum nd)
                              :crps-sd (sd-scalar @d-crps-sq @d-crps-sum nd)
                              :brier-wins (long @win-brier)
                              :crps-wins (long @win-crps)
                              :log-wins (long @win-log)}}))

(defn -main [& _]
  (let [r (run)]
    (println "===RESULT===")
    (prn r)))
