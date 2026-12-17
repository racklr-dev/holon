(ns bnm-ab.stage2d-horizon
  "Stage 2 D1 multi-step hierarchical forecast comparison: holon forecast
  horizon 13 vs bnm.model forecast horizon 13 on paired synthetic worlds or
  Stage 1b periods, scoring period totals with shared metrics. One fixed
  paired forecast MC seed (1) per origin, sims 64; origins are spaced by 13
  bins after burn-in so periods do not overlap."
  (:require [bnm-ab.metrics :as mt]
            [bnm-ab.lattice-adapter :as la]
            [bnm-ab.world :as w]
            [bnm-ab.stage1b :as s1b]
            [bnm.model :as bnm]
            [holon.lattice.model :as lat]
            [clojure.string :as str]))

(def C 6)
(def sims 64)
(def horizon 13)
(def mc-seed 1)

(defn summarize-samples [^doubles s]
  (let [n (alength s)
        sm (loop [i 0 acc 0.0] (if (< i n) (recur (inc i) (+ acc (aget s i))) acc))
        any (loop [i 0 acc 0] (if (< i n) (recur (inc i) (if (pos? (aget s i)) (inc acc) acc)) acc))
        [lo hi] (mt/interval-bounds s)]
    {:mean (/ sm (double n))
     :p-any (/ (double any) (double n))
     :lo lo :hi hi}))

(defn holon-hsum [model]
  (lat/forecast model {:horizon horizon :sims sims :seed mc-seed :samples? true}))

(defn bnm-hsum [model]
  (let [fc (bnm/forecast model {:horizon horizon :sims sims :seed mc-seed})
        ids (:ids fc)
        tots (:totals fc)]
    (into {}
          (map (fn [i]
                 (let [id (nth ids i)
                       ^doubles tot (aget ^objects tots i)
                       samps (mapv (fn [c]
                                     (let [a (double-array sims)]
                                       (dotimes [s sims]
                                         (aset a s (aget tot (+ (* s C) c))))
                                       a))
                                   (range C))
                       ms (double-array C) pa (double-array C)
                       lo (double-array C) hi (double-array C)]
                   (dotimes [c C]
                     (let [sm (summarize-samples (nth samps c))]
                       (aset ms c (:mean sm))
                       (aset pa c (:p-any sm))
                       (aset lo c (:lo sm))
                       (aset hi c (:hi sm))))
                   [id {:mean ms :p-any pa :lo lo :hi hi :samples samps}]))
               (range (count ids))))))

(defn init-acc []
  (atom {:bnm {:crps 0.0 :brier 0.0 :cov 0.0
               :rel-n (vec (repeat 10 0)) :rel-p (vec (repeat 10 0.0)) :rel-o (vec (repeat 10 0.0))}
         :holon {:crps 0.0 :brier 0.0 :cov 0.0
                 :rel-n (vec (repeat 10 0)) :rel-p (vec (repeat 10 0.0)) :rel-o (vec (repeat 10 0.0))}
         :paired {:n 0 :crps-diff 0.0 :crps-diff-sq 0.0 :brier-diff 0.0 :brier-diff-sq 0.0
                  :crps-wins 0 :brier-wins 0}}))

(defn score-row! [acc kind fmap ^doubles y]
  (let [^doubles pany (:p-any fmap)
        ^doubles lo (:lo fmap)
        ^doubles hi (:hi fmap)
        samps (:samples fmap)]
    (dotimes [c C]
      (let [pr (aget pany c)
            yv (double (aget y c))
            br (mt/brier-exceedance pr yv)
            cv (mt/coverage (aget lo c) (aget hi c) yv)
            cp (mt/crps-samples (nth samps c) yv)
            b (max 0 (min 9 (int (* 10.0 (double pr)))))]
        (swap! acc update kind
               (fn [m]
                 (-> m
                     (update :crps + cp)
                     (update :brier + br)
                     (update :cov + cv)
                     (update-in [:rel-n b] (fnil inc 0))
                     (update-in [:rel-p b] (fnil + 0.0) (double pr))
                     (update-in [:rel-o b] (fnil + 0.0) (if (> yv 0.0) 1.0 0.0)))))))))

(defn score-paired! [acc hv bv ^doubles y]
  (let [^doubles hp (:p-any hv) ^doubles bp (:p-any bv)
        hs (:samples hv) bs (:samples bv)]
    (dotimes [c C]
      (let [yv (double (aget y c))
            hcr (mt/crps-samples (nth hs c) yv)
            bcr (mt/crps-samples (nth bs c) yv)
            hbr (mt/brier-exceedance (aget hp c) yv)
            bbr (mt/brier-exceedance (aget bp c) yv)
            dcr (- hcr bcr)
            dbr (- hbr bbr)]
        (swap! acc update :paired
               (fn [p]
                 (-> p
                     (update :n inc)
                     (update :crps-diff + dcr)
                     (update :crps-diff-sq + (* dcr dcr))
                     (update :brier-diff + dbr)
                     (update :brier-diff-sq + (* dbr dbr))
                     (update :crps-wins (fn [w] (+ w (if (< dcr 0.0) 1 0))))
                     (update :brier-wins (fn [w] (+ w (if (< dbr 0.0) 1 0)))))))))))

(defn score-origin! [acc bins t structure hm bm]
  (let [ids (mapv :id (:nodes structure))
        hsum (holon-hsum hm)
        bsum (bnm-hsum bm)]
    (doseq [id ids]
      (let [^doubles y (double-array C)
            hmap (get hsum id)
            bmap (get bsum id)]
        (doseq [k (range horizon)]
          (let [^doubles yk (get (nth bins (+ t k)) id)]
            (dotimes [c C] (aset y c (+ (aget y c) (aget yk c))))))
        (score-row! acc :holon hmap y)
        (score-row! acc :bnm bmap y)
        (score-paired! acc hmap bmap y)))
    (* (count ids) C)))

(defn ece [m n]
  (reduce + (map (fn [i]
                   (let [cnt (double (nth (:rel-n m) i))]
                     (* (/ cnt (double (max 1 n)))
                        (Math/abs (- (/ (nth (:rel-p m) i) (max 1.0 cnt))
                                     (/ (nth (:rel-o m) i) (max 1.0 cnt)))))))
                 (range 10))))

(defn report [title nrows acc]
  (let [a @acc
        rows (double (max 1 nrows))
        mmean (fn [m k] (/ (double (get-in a [m k])) rows))
        p (:paired a)
        pn (double (max 1 (:n p)))
        sd (fn [sq sum] (Math/sqrt (Math/max 0.0 (- (/ (double sq) pn)
                                                    (Math/pow (/ (double sum) pn) 2.0)))))]
    (println "===" title "rows" nrows "horizon" horizon "sims" sims "mc-seed" mc-seed)
    (println "method   crps      brier     cover80  ece")
    (doseq [m [:bnm :holon]]
      (println (format "%-8s %.5f   %.5f   %.4f   %.4f"
                       (name m) (mmean m :crps) (mmean m :brier) (mmean m :cov)
                       (ece (get a m) nrows))))
    (println (format "paired holon-bnm: n=%d crps mean %.5f sd %.5f wins %d | brier mean %.5f sd %.5f wins %d"
                     (long (:n p))
                     (/ (double (:crps-diff p)) pn) (sd (:crps-diff-sq p) (:crps-diff p))
                     (long (:crps-wins p))
                     (/ (double (:brier-diff p)) pn) (sd (:brier-diff-sq p) (:brier-diff p))
                     (long (:brier-wins p))))))

(defn run-synthetic [worlds]
  (let [structure (w/make-structure)
        acc (init-acc)
        origins (vec (range 500 688 horizon))
        origin-set (set origins)
        nrows (atom 0)]
    (doseq [ws worlds]
      (let [obs (:bins (w/generate-observations :seed ws :bins 700))
            hm0 (la/create-holon structure {:channels C})
            bm0 (bnm/create structure {})]
        (loop [t 0 hm hm0 bm bm0]
          (when (< t 700)
            (when (contains? origin-set t)
              (swap! nrows + (score-origin! acc obs t structure hm bm)))
            (let [hm2 (lat/observe! hm t (nth obs t))
                  bm2 (bnm/observe! bm t (nth obs t))]
              (recur (inc t) hm2 bm2))))))
    (report (str "synthetic worlds" (vec worlds)) @nrows acc)))

(defn run-stage1b [units]
  (let [structure (s1b/load-structure)
        manifest (s1b/load-manifest)
        exposures (mapv :exposure (:bins manifest))
        bins (s1b/load-bins structure units)
        norm? (= units "normalized")
        origins (vec (range 200 291 horizon))
        origin-set (set origins)
        hm0 (la/create-holon structure {:channels C})
        bm0 (bnm/create structure {})
        acc (init-acc)
        nrows (atom 0)]
    (loop [t 0 hm hm0 bm bm0]
      (when (< t (count bins))
        (when (contains? origin-set t)
          (swap! nrows + (score-origin! acc bins t structure hm bm)))
        (let [bin (nth bins t)
              e-t (when norm? (double (nth exposures t)))
              bm-in (if norm? (assoc bm :exposure {"gdelt" e-t}) bm)
              hm2 (lat/observe! hm t bin)
              bm2 (bnm/observe! bm-in t bin)]
          (recur (inc t) hm2 bm2))))
    (report (str "stage1b " units " periods") @nrows acc)))

(defn -main [& _]
  (mt/self-test)
  (let [mode (or (System/getenv "BNM_AB_HORIZON_MODE") "synthetic")]
    (case mode
      "synthetic" (let [ws (if-let [s (System/getenv "BNM_AB_WORLDS")]
                             (mapv parse-long (str/split s #","))
                             (vec (range 1 13)))]
                    (run-synthetic ws))
      "raw" (run-stage1b "raw")
      "normalized" (run-stage1b "normalized")
      (throw (ex-info "BNM_AB_HORIZON_MODE must be synthetic, raw or normalized" {:mode mode})))))
