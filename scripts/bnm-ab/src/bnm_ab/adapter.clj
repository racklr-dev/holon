(ns bnm-ab.adapter
  "Common adapter and online evaluation harness for bnm.model and
  holon.lattice.model.  Raw counts are fed to both models directly; bnm's
  :exposure map is empty so bnm.model/unit is 1.0 and :scale does not scale
  observations, matching holon's raw counts."
  (:require [bnm-ab.metrics :as mt]
            [bnm-ab.lattice-adapter :as la]
            [bnm-ab.world :as w]
            [bnm.model :as bnm]
            [holon.lattice.model :as lat]
            [augur.math :as m]))

(def C 6)

(defn make-model [kind structure cfg]
  (if (= kind :holon)
    (la/create-holon structure (or cfg {}))
    (bnm/create structure (or cfg {}))))

(defn model-config [kind]
  (let [s {:nodes [{:id "r/solo" :level 0 :parents [] :neighbors [] :children []}]}]
    (if (= kind :holon)
      (:config (la/create-holon s {:channels 6}))
      (:config (bnm/create s {})))))

(defn observe-model! [kind model t obs]
  (if (= kind :holon)
    (lat/observe! model t obs)
    (bnm/observe! model t obs)))

(defn holon-points [model]
  (lat/predict-rates model))

(defn bnm-points
  "bnm :lam arrays hold the pre-update one-step prediction made at the start
  of observe!; read them immediately after observe! for bin t."
  [model ids]
  (let [idx (:index model)
        nodes (:nodes model)]
    (into {} (map (fn [id] [id (:lam (nth nodes (idx id)))]) ids))))

(defn bnm-forecast-summary
  "One-step MC forecast summaries per node in the same shape as holon's
  forecast with :samples? true: map id -> {:mean :p-any :lo :hi :samples}
  with double arrays C and samples a vector of C double-array draws."
  [model seed sims]
  (let [fc (bnm/forecast model {:horizon 1 :sims (long sims) :seed (long seed)})
        ids (:ids fc)
        totals (:totals fc)]
    (into {}
          (map (fn [i]
                 (let [id (nth ids i)
                       ^doubles tot (aget ^objects totals i)
                       means (double-array C)
                       pany (double-array C)
                       lo (double-array C)
                       hi (double-array C)
                       samps (mapv (fn [_] (double-array sims)) (range C))]
                   (dotimes [c C]
                     (let [^doubles arr (nth samps c)]
                       (dotimes [s sims]
                         (aset arr s (aget tot (+ (* s C) c))))
                       (aset means c (mt/sample-mean arr))
                       (aset pany c (mt/p-any-samples arr))
                       (let [[l h] (mt/interval-bounds arr)]
                         (aset lo c l)
                         (aset hi c h))))
                   [id {:mean means :p-any pany :lo lo :hi hi :samples samps}]))
               (range (count ids))))))

(defn forecast-summary [kind model seed sims]
  (if (= kind :holon)
    (lat/forecast model {:sims (long sims) :seed (long seed) :samples? true})
    (bnm-forecast-summary model seed sims)))

(defn source-index [node src]
  (let [ss (:sources node)]
    (loop [j 0]
      (if (< j (count ss))
        (if (= (nth ss j) src) j (recur (inc j)))
        -1))))

(defn link-strength
  "Learned share of target's typical rate explained by `src`, maximum over
  target channels: for target channel c,
  share_c = sum_{scales s, source channels c'} alpha[c,j,s,c'] * sybar[c'] / tybar[c]."
  ^double [kind model src target]
  (let [node (if (= kind :holon) (lat/node model target) (bnm/node model target))
        snode (if (= kind :holon) (lat/node model src) (bnm/node model src))
        j (source-index node src)]
    (if (neg? j)
      0.0
      (let [cfg (:config model)
            S (if (= kind :holon) (count (:decays cfg)) (bnm/scales cfg))
            sc (* S C)
            k (count (:sources node))
            ksc (* k sc)
            ^doubles alpha (:alpha node)
            ^doubles ybar (:ybar node)
            ^doubles sybar (:ybar snode)]
        (loop [c 0 mx 0.0]
          (if (< c C)
            (let [total (loop [q 0 acc 0.0]
                          (if (< q sc)
                            (let [a (aget alpha (+ (* c ksc) (* j sc) q))
                                  sy (aget sybar (mod q C))]
                              (recur (inc q) (+ acc (* a sy))))
                            acc))
                  share (/ total (Math/max 1e-9 (aget ybar c)))]
              (recur (inc c) (max mx share)))
            mx))))))

(defn link-scores [kind model structure]
  (mapv (fn [{:keys [src target label]}]
          {:src src :target target :label label
           :score (link-strength kind model src target)})
        (w/candidate-links structure)))

(defn summarize-links [scored]
  (let [trues (filter :label scored)
        decs (remove :label scored)
        mean (fn [xs] (if (seq xs) (/ (reduce + (map :score xs)) (double (count xs))) 0.0))
        median (fn [xs] (if (seq xs)
                          (let [a (vec (sort (map :score xs)))] (nth a (quot (count a) 2)))
                          0.0))
        pr (mt/precision-recall-at scored 0.05)
        K (count trues)
        topk (take K (sort-by (comp - :score) scored))
        topk-precision (if (pos? K) (/ (double (count (filter :label topk))) (double K)) 0.0)]
    (cond-> {:auroc (mt/auroc scored)
             :top-k K
             :precision-at-top-k topk-precision
             :recall-at-top-k topk-precision
             :auprc (mt/average-precision scored)
             :precision-at-0.05 (:precision pr)
             :recall-at-0.05 (:recall pr)
             :selected-at-0.05 (:selected pr)
             :zeroed-fraction-below-0.02 (mt/zeroed-fraction scored 0.02)
             :true-n (count trues) :decoy-n (count decs)
             :true-mean (mean trues) :decoy-mean (mean decs)
             :true-median (median trues) :decoy-median (median decs)
             :decoy-max (if (seq decs) (apply max (map :score decs)) 0.0)}
      (empty? decs) (assoc :auroc nil :auprc nil :precision-at-0.05 nil
                           :recall-at-0.05 nil :zeroed-fraction-below-0.02 nil))))

(def default-seeds (vec (range 1 13)))

(defn recovery-time
  "First post-shift index where three consecutive point predictions are
  within 25% of post-shift true mean; eval-len when never."
  ^long [^doubles preds ^double post-mean]
  (let [n (alength preds)
        lo (* 0.75 post-mean)
        hi (* 1.25 post-mean)]
    (loop [i 0]
      (if (<= (+ i 2) (dec n))
        (let [a (aget preds i) b (aget preds (inc i)) c (aget preds (+ i 2))]
          (if (and (>= a lo) (<= a hi) (>= b lo) (<= b hi) (>= c lo) (<= c hi))
            i
            (recur (inc i))))
        n))))

(defn- score-points!
  "Accumulate point one-step log scores once per eval bin (independent of
  forecast MC seeds). Mutates log-sum/nrows/track-log volatiles."
  [ids n bin points track-id track-channel log-sum nrows track-log]
  (loop [i 0]
    (when (< i n)
      (let [id (nth ids i)
            ^doubles yarr (get bin id)
            ^doubles parr (get points id)]
        (loop [c 0]
          (when (< c C)
            (let [y (aget yarr c)
                  ls (mt/poisson-log-score y (aget parr c))]
              (vswap! log-sum + ls)
              (vswap! nrows inc)
              (when (and track-id (= id track-id) (= c track-channel))
                (vswap! track-log + ls)))
            (recur (inc c)))))
      (recur (inc i)))))

(defn- score-forecasts!
  "Accumulate per-forecast-seed exceedance Brier, 80% coverage, empirical
  CRPS, pooled reliability bins (and tracked-node versions) for one eval bin."
  [ids n bin fsums seedv brier cov crps rel-c rel-p rel-o tbrier tcov tcrps
   track-id track-channel]
  (let [nseeds (count seedv)]
    (loop [si 0]
      (when (< si nseeds)
        (let [fsum (nth fsums si)]
          (loop [i 0]
            (when (< i n)
              (let [id (nth ids i)
                    ^doubles yarr (get bin id)
                    fmap (get fsum id)
                    ^doubles pany (:p-any fmap)
                    ^doubles lo (:lo fmap)
                    ^doubles hi (:hi fmap)
                    samps (:samples fmap)]
                (loop [c 0]
                  (when (< c C)
                    (let [y (aget yarr c)
                          p (aget pany c)
                          br (mt/brier-exceedance p y)
                          cv (mt/coverage (aget lo c) (aget hi c) y)
                          ^doubles sarr (nth samps c)
                          cp (mt/crps-samples sarr y)
                          pp (double p)
                          b (max 0 (min 9 (int (* 10.0 pp))))]
                      (aset brier si (+ (aget brier si) br))
                      (aset cov si (+ (aget cov si) cv))
                      (aset crps si (+ (aget crps si) cp))
                      (aset rel-c b (+ (aget rel-c b) 1.0))
                      (aset rel-p b (+ (aget rel-p b) pp))
                      (aset rel-o b (+ (aget rel-o b) (if (> y 0.0) 1.0 0.0)))
                      (when (and track-id (= id track-id) (= c track-channel))
                        (aset tbrier si (+ (aget tbrier si) br))
                        (aset tcov si (+ (aget tcov si) cv))
                        (aset tcrps si (+ (aget tcrps si) cp))))
                    (recur (inc c)))))
              (recur (inc i)))))
        (recur (inc si))))))

(defn run-online
  "Run one model online over `bins`. Scores one-step forecasts on
  [eval-start, eval-end) before each observe!. Returns metrics and final
  model. Seeds only vary forecast MC simulation seeds; data is the supplied
  deterministic bins."
  [{:keys [kind structure bins seeds sims eval-start eval-end extra-cfg
           track-id track-channel post-shift-true-mean]
    :or {sims 64 eval-start 500 eval-end 700 seeds default-seeds}}]
  (let [model0 (make-model kind structure extra-cfg)
        ids (mapv :id (:nodes structure))
        n (count ids)
        nseeds (count seeds)
        seedv (vec seeds)
        eval-len (- (long eval-end) (long eval-start))
        log-sum (volatile! 0.0)
        nrows (volatile! 0.0)
        track-log (volatile! 0.0)
        brier (double-array nseeds)
        cov (double-array nseeds)
        crps (double-array nseeds)
        tbrier (double-array nseeds)
        tcov (double-array nseeds)
        tcrps (double-array nseeds)
        rel-c (double-array 10)
        rel-p (double-array 10)
        rel-o (double-array 10)
        track-preds (double-array (max 1 eval-len))
        model
        (loop [t 0 model model0]
          (if (< t (count bins))
            (let [bin (nth bins t)
                  eval? (and (>= t eval-start) (< t eval-end))
                  hpoints (when (and eval? (= kind :holon)) (holon-points model))
                  fsums (when eval? (mapv (fn [s] (forecast-summary kind model s sims)) seedv))
                  model' (observe-model! kind model t bin)]
              (when eval?
                (let [points (if (= kind :holon) hpoints (bnm-points model' ids))]
                  (score-points! ids n bin points track-id track-channel
                                 log-sum nrows track-log)
                  (when (and track-id post-shift-true-mean)
                    (let [^doubles tp (get points track-id)]
                      (aset track-preds (- t eval-start) (aget tp track-channel))))
                  (score-forecasts! ids n bin fsums seedv brier cov crps
                                    rel-c rel-p rel-o tbrier tcov tcrps
                                    track-id track-channel)))
              (recur (inc t) model'))
            model))
        rows (long @nrows)
        total-pairs (* rows nseeds)
        rel-bins (mapv (fn [b]
                         (let [cnt (aget rel-c b)]
                           {:lo (* 0.1 b) :hi (* 0.1 (inc b)) :n (long cnt)
                            :mean-p (if (pos? cnt) (/ (aget rel-p b) cnt) 0.0)
                            :empirical (if (pos? cnt) (/ (aget rel-o b) cnt) 0.0)}))
                       (range 10))
        ece (if (pos? total-pairs)
              (reduce + (map (fn [b]
                               (* (/ (double (:n b)) (double total-pairs))
                                  (Math/abs (- (double (:mean-p b)) (double (:empirical b))))))
                             rel-bins))
              0.0)
        mean-arr (fn [^doubles a ^double denom]
                   (mapv (fn [i] (/ (aget a i) (max 1e-12 denom))) (range (alength a))))
        track-n (if track-id eval-len 0)]
    {:kind kind
     :nrows rows :nseeds nseeds :seeds seedv
     :log-score (if (pos? rows) (/ (double @log-sum) (double rows)) nil)
     :brier (mean-arr brier (double rows))
     :coverage (mean-arr cov (double rows))
     :crps (mean-arr crps (double rows))
     :reliability {:n (long total-pairs) :ece ece :bins rel-bins}
     :tracked (when track-id
                {:id track-id :channel track-channel :n track-n
                 :log-score (if (pos? track-n) (/ (double @track-log) (double track-n)) nil)
                 :brier (mean-arr tbrier (double track-n))
                 :coverage (mean-arr tcov (double track-n))
                 :crps (mean-arr tcrps (double track-n))
                 :recovery-time (if (and post-shift-true-mean (>= eval-len 3))
                                  (recovery-time track-preds (double post-shift-true-mean))
                                  nil)
                 :post-shift-true-mean post-shift-true-mean})
     :model model}))
