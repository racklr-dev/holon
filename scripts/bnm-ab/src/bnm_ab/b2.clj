(ns bnm-ab.b2
  "Phase 7 B2: unified streaming loop over quantized event streams versus the
  same hybrid experts without unified scope/lattice, following challenge.md."
  (:require [bnm-ab.b1 :as b1]
            [bnm-ab.lattice-adapter :as la]
            [bnm-ab.newsroom-stream :as news]
            [bnm-ab.sequence-expert :as se]
            [bnm-ab.world :as w]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [holon.columns.temporal-memory :as tm]
            [holon.model.hybrid :as hybrid]
            [holon.model.unified :as unified]
            [holon.scope.discover :as scope]))

(set! *unchecked-math* true)

(def H 13)
(def C 6)
(def SIMS 64)
(def STAGE3-SUBSET-SIZE 256)
(def dcls (Class/forName "[D"))

(def b2-hybrid-opts
  {:vocab 5 :column-count 64 :sym-width 8 :cells-per-column 4
   :seed 61 :temp 4.0 :readout-lr 0.15 :delta-beta 0.8})

(def b2-scope-opts
  {:n 64 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1
   :max-fine 2048 :max-coarse 256})

(def b2-lattice-cfg
  {:channels 1 :decays [0.5 0.93] :forget 0.995 :level-discount 0.95
   :prior-weight 6.0
   :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
           :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.08 :neighbor-cross 0.001}
   :scale-split [0.6 0.4] :max-branching 0.95
   :cusum-enabled false})

(def token-scheme
  {:vocab 5
   :symbols "period-total count quantized into 5 buckets 0..4"
   :period-bins H
   :edges "nearest-rank p50,p75,p90,p97 of that series' complete pre-eval periods"
   :channels [:violence :protest :coercion :verbal-conflict]
   :hybrid-opts b2-hybrid-opts
   :scope-opts b2-scope-opts
   :lattice-cfg b2-lattice-cfg
   :controller "holon.controller/make-controller defaults (max-experts 4, max-sweeps 3, surprise-threshold 0.75, growth-streak 3, growth-budget 1)"
   :calibrator "unified default fresh holon.lattice.calibrate/make-calibrator"
   :lattice-max-active 1
   :stage3-subset {:size STAGE3-SUBSET-SIZE
                   :rule "complete series present in all 11 scored periods, sorted ascending by (str level \"/\" id \"/\" channel), first 256"
                   :tokens-per-series "1 pre-eval :last symbol + 11 scored actual symbols"
                   :eval-indices "1..11"}})

(defn- to-doubles ^doubles [x]
  (if (instance? dcls x) x (double-array (vec x))))

(defn- period-series
  [bins ids period-bins]
  (let [nper (quot (count bins) (long period-bins))]
    (into {}
          (for [id ids
                c (range C)
                :let [vals
                      (vec
                       (for [k (range nper)]
                         (loop [j 0 s 0.0]
                           (if (< j (long period-bins))
                             (let [b (nth bins (+ (* (long k) (long period-bins)) j))
                                   ^doubles arr (get b id)]
                               (recur (inc j) (+ s (aget arr c))))
                             s))))]]
            [[id c] vals]))))

(defn- period-sequences
  "Token sequences for a period-aggregated slice. Returns
  {:seqs [{:series :symbols :eval-idxs :edges}] :edges ...}."
  [{:keys [structure bins ids eval-start edge-hist scored-only? series-prefix]}]
  (let [period-bins H
        nper (quot (count bins) (long period-bins))
        totals (period-series bins ids period-bins)
        levels (into {} (for [n (:nodes (la/annotate-structure structure))]
                          [(:id n) (:kind n)]))
        scored-ids (if scored-only?
                     (filterv #(contains? (:scored-kinds la/eval-options)
                                          (get levels %))
                              ids)
                     (vec ids))
        cidx (b1/escalation-cidx)
        chs (:channels la/eval-options)
        eval-idxs (set (range (long eval-start) nper))
        seqs
        (vec
         (for [id scored-ids
               c cidx
               :let [ch (nth chs c)
                     vals (get totals [id c])
                     edges (vec (se/pre-eval-edges vals edge-hist))
                     symbols (mapv #(se/symbolize edges %) vals)
                     skey (if series-prefix
                            (into series-prefix [id ch])
                            [id ch])]]
           {:series skey :symbols symbols :eval-idxs eval-idxs :edges edges}))
        edges-map (into {}
                        (for [s seqs
                              :let [ser (:series s)
                                    n (count ser)
                                    id (nth ser (- n 2))
                                    ch (nth ser (dec n))]]
                          [[id ch] (:edges s)]))]
    {:seqs seqs
     :edges edges-map
     :scored-ids (count scored-ids)}))

(defn stage1a-sequences [worlds]
  (let [full (w/make-structure)
        ids (mapv :id (:nodes full))
        per-world
        (vec
         (for [ws worlds
               :let [obs (w/generate-observations :seed ws :bins 700)
                     r (period-sequences
                        {:structure full
                         :bins (:bins obs)
                         :ids ids
                         :eval-start 39
                         :edge-hist 39
                         :scored-only? false
                         :series-prefix [ws]})]]
           r))]
    {:slice :stage1a
     :seqs (vec (mapcat :seqs per-world))
     :edges {:worlds (vec (map (fn [ws r] {:world ws :edges (:edges r)})
                               worlds per-world))}
     :extra {:worlds (vec worlds)
             :eval-periods [39 52]
             :periods 53
             :channels [:violence :protest :coercion :verbal-conflict]
             :note "all 14 Stage 1a nodes x 4 escalation channels; edges from pre-eval periods 0..38"}}))

(defn stage1b-sequences [base units]
  (let [structure (:structure
                   (edn/read-string
                    (slurp (str base "/subset-structure.edn"))))
        bins (b1/load-stage1b-bins base structure units)
        ids (mapv :id (:nodes structure))
        r (period-sequences
           {:structure structure
            :bins bins
            :ids ids
            :eval-start 16
            :edge-hist 16
            :scored-only? true
            :series-prefix [units]})]
    (assoc r
           :slice (keyword (str "stage1b-" units))
           :extra {:units units
                   :bin-range [469 768]
                   :structure-nodes (count ids)
                   :eval-periods [16 22]
                   :note "period k = 13 bins from abs bin 469+13k; eval abs bins 677..767"})))

(defn newsroom-sequences []
  (let [g (news/generate)
        structure news/structure
        ids (mapv :id (:nodes structure))
        r (period-sequences
           {:structure structure
            :bins (:bins g)
            :ids ids
            :eval-start news/eval-period-start
            :edge-hist news/eval-period-start
            :scored-only? true
            :series-prefix [:newsroom]})]
    (assoc r
           :slice :newsroom-like
           :extra {:generator-seed news/seed
                   :bins news/n-bins
                   :eval-period-start news/eval-period-start
                   :eval-periods [13 27]
                   :channels (mapv name news/channels)
                   :sources news/source-names
                   :note "synthetic newsroom-like generator; scored kinds countries+actors"})))

(defn stage3-sequences [baseline-dir]
  (let [{:keys [summary] rows0 :rows} (b1/read-stage3-baseline baseline-dir)
        by-series (group-by (juxt :level :id :channel) rows0)
        sorted-series (into {}
                            (for [[k rs] by-series]
                              [k (vec (sort-by :period rs))]))
        min-period (first (sort (map :period rows0)))
        edges-by-ch
        (into {}
              (for [ch (:escalation-channels la/eval-options)
                    :let [vals (vec (for [[[lvl id c] rs] sorted-series
                                          :when (and (= ch c)
                                                     (= min-period (:period (first rs))))]
                                      (double (:last (first rs)))))]]
                [ch (vec (se/quantile-edges vals))]))
        complete-series (into {}
                              (filter (fn [[_ rs]] (= 11 (count rs)))
                                      sorted-series))
        subset-keys (vec (take STAGE3-SUBSET-SIZE
                               (sort-by (fn [[lvl id ch]]
                                          (str lvl "/" id "/" ch))
                                        (keys complete-series))))
        seqs
        (vec
         (for [[lvl id ch :as sk] subset-keys
               :let [sorted (get sorted-series sk)
                     edges (get edges-by-ch ch)
                     vals (into [(double (:last (first sorted)))]
                                (map #(double (:actual %)) sorted))
                     symbols (mapv #(se/symbolize edges %) vals)]]
           {:series sk
            :symbols symbols
            :eval-idxs (set (range 1 (count symbols)))
            :edges edges}))]
    {:slice :stage3-gdelt-bounded
     :seqs seqs
     :edges edges-by-ch
     :extra {:subset-size (count subset-keys)
             :subset-rule (:stage3-subset token-scheme)
             :subset-series subset-keys
             :slice-sha256 (:slice-sha256 summary)
             :eval-periods 11
             :tokens-per-series 12
             :edge-history {:kind :first-eval-period-last
                            :period min-period}}}))

;; --- next-token statistics --------------------------------------------------------------

(defn- new-token-stats []
  {:n 0 :correct 0 :loss 0.0
   :conf (double-array 10)
   :corr (long-array 10)
   :bin-n (long-array 10)})

(defn- observe-token!
  [stats ^doubles mix ^long x]
  (let [p (Math/max 1e-12 (aget mix x))
        loss (- (Math/log p))
        V (alength mix)
        mx (loop [i 0 m 0.0]
             (if (< i V)
               (recur (inc i) (Math/max m (aget mix i)))
               m))
        pred (loop [i 1 bi 0 bv (aget mix 0)]
               (if (< i V)
                 (if (> (aget mix i) bv)
                   (recur (inc i) i (aget mix i))
                   (recur (inc i) bi bv))
                 bi))
        correct (if (= pred x) 1 0)
        bin (max 0 (min 9 (long (Math/floor (* 10.0 (double mx))))))
        ^doubles conf (:conf stats)
        ^longs corr (:corr stats)
        ^longs bn (:bin-n stats)]
    (aset conf bin (+ (aget conf bin) (double mx)))
    (aset corr bin (+ (aget corr bin) (long correct)))
    (aset bn bin (inc (aget bn bin)))
    (-> stats
        (update :n inc)
        (update :correct + correct)
        (update :loss + loss))))

(defn- finalize-token-stats [stats]
  (let [n (long (:n stats 0))
        ^doubles conf (:conf stats)
        ^longs corr (:corr stats)
        ^longs bn (:bin-n stats)
        ece (if (pos? n)
              (reduce + 0.0
                      (for [b (range 10)
                            :let [nb (aget bn b)]
                            :when (pos? nb)]
                        (* (/ (double nb) (double n))
                           (Math/abs (- (/ (aget conf b) (double nb))
                                        (/ (double (aget corr b)) (double nb)))))))
              0.0)
        mean-conf (if (pos? n)
                    (/ (reduce + 0.0 (for [b (range 10)]
                                       (aget conf b)))
                       (double n))
                    0.0)]
    {:n n
     :loss (if (pos? n) (/ (double (:loss stats 0.0)) (double n)) 0.0)
     :accuracy (if (pos? n) (/ (double (:correct stats 0)) (double n)) 0.0)
     :ece ece
     :mean-top1-confidence mean-conf}))

;; --- unified loop and hybrid-only baseline -------------------------------------------------

(defn run-unified-loop [seqs]
  (let [u0 (unified/make-unified
            {:hybrid-opts b2-hybrid-opts
             :scope-opts b2-scope-opts
             :lattice-cfg b2-lattice-cfg
             :lattice-max-active 1})
        t0 (System/nanoTime)
        [u stats growths]
        (loop [u u0
               xs seqs
               stats (new-token-stats)
               growths 0]
          (if (seq xs)
            (let [{:keys [symbols eval-idxs]} (first xs)
                  u (unified/reset-sequence u)
                  [u stats growths]
                  (loop [u u
                         toks (seq symbols)
                         idx 0
                         stats stats
                         growths growths]
                    (if (seq toks)
                      (let [x (long (first toks))
                            [u2 info] (unified/step! u x true)
                            stats2 (if (contains? eval-idxs idx)
                                     (observe-token! stats ^doubles (:mix info) x)
                                     stats)]
                        (recur u2 (next toks) (inc idx) stats2
                               (if (:growth? info) (inc growths) growths)))
                      [u stats growths]))]
              (recur u (rest xs) stats growths))
            [u stats growths]))
        elapsed-ms (/ (double (- (System/nanoTime) t0)) 1e6)
        model (get-in u [:runtime :model])
        sc (get-in u [:runtime :scope])
        ctrl (:controller u)
        covered (long (:forecast-covered u 0))
        total (long (:forecast-total u 0))]
    (assoc (finalize-token-stats stats)
           :growths growths
           :controller-growths (long (:growths ctrl 0))
           :lattice-nodes (count (:nodes model))
           :fine-scopes (scope/fine-count sc)
           :coarse-scopes (scope/coarse-count sc)
           :forecast-covered covered
           :forecast-total total
           :forecast-coverage (when (pos? total)
                                (/ (double covered) (double total)))
           :runtime-ms elapsed-ms)))

(defn run-hybrid-only-loop [seqs]
  (let [h0 (hybrid/make-hybrid b2-hybrid-opts)
        t0 (System/nanoTime)
        [h stats]
        (loop [h h0
               xs seqs
               stats (new-token-stats)]
          (if (seq xs)
            (let [{:keys [symbols eval-idxs]} (first xs)
                  h (assoc h :tm (tm/reset (:tm h)))
                  [h stats]
                  (loop [h h
                         prev nil
                         ctx []
                         toks (seq symbols)
                         idx 0
                         stats stats]
                    (if (seq toks)
                      (let [x (long (first toks))
                            [h2 info] (hybrid/step-token h prev ctx x true)
                            stats2 (if (contains? eval-idxs idx)
                                     (observe-token! stats ^doubles (:mix info) x)
                                     stats)]
                        (recur h2 x (conj ctx x) (next toks) (inc idx) stats2))
                      [h stats]))]
              (recur h (rest xs) stats))
            [h stats]))
        elapsed-ms (/ (double (- (System/nanoTime) t0)) 1e6)]
    (assoc (finalize-token-stats stats)
           :runtime-ms elapsed-ms)))

(defn run-b2-slice [spec]
  (let [seqs (:seqs spec)
        nseq (count seqs)
        tokens (reduce + 0 (map (comp count :symbols) seqs))
        eval-tokens (reduce + 0 (map (comp count :eval-idxs) seqs))
        unified-m (run-unified-loop seqs)
        hybrid-m (run-hybrid-only-loop seqs)]
    {:slice (:slice spec)
     :sequences nseq
     :tokens tokens
     :eval-tokens eval-tokens
     :unified unified-m
     :hybrid-only hybrid-m
     :edges (:edges spec)
     :extra (:extra spec)
     :token-scheme token-scheme}))

;; --- runner -------------------------------------------------------------------------------

(defn- parse-mode [] (or (System/getenv "BNM_AB_PHASE7_MODE") "all"))

(defn- stage1b-work-dir []
  (or (System/getenv "BNM_AB_STAGE1B_WORK")
      (let [cd (System/getenv "BNM_AB_CHALLENGE_DIR")]
        (when cd (str cd "/stage1b-subset")))
      "/tmp/stage1b-subset"))

(defn- stage3-baseline-dir []
  (or (System/getenv "BNM_AB_STAGE3_BASELINE_DIR")
      (let [cd (System/getenv "BNM_AB_CHALLENGE_DIR")]
        (when cd (str cd "/arms/baseline")))
      "/tmp/stage3-challenge/arms/baseline"))

(defn run [& {:keys [mode] :or {mode (parse-mode)}}]
  (let [want? (fn [m] (or (= mode "all") (.contains ^String (str mode) ^String m)))
        specs (cond-> []
                (want? "stage1a")
                (conj (stage1a-sequences (vec (range 1 13))))
                (want? "stage1b-raw")
                (conj (stage1b-sequences (stage1b-work-dir) "raw"))
                (want? "stage1b-normalized")
                (conj (stage1b-sequences (stage1b-work-dir) "normalized"))
                (want? "newsroom")
                (conj (newsroom-sequences))
                (want? "stage3")
                (conj (stage3-sequences (stage3-baseline-dir))))
        results (mapv run-b2-slice specs)]
    (doseq [r results]
      (println "B2" (:slice r)
               "seqs" (:sequences r) "tokens" (:tokens r)
               "eval" (:eval-tokens r)
               "unified loss" (format "%.5f" (double (get-in r [:unified :loss])))
               "acc" (format "%.4f" (double (get-in r [:unified :accuracy])))
               "ece" (format "%.4f" (double (get-in r [:unified :ece])))
               "hybrid loss" (format "%.5f" (double (get-in r [:hybrid-only :loss])))
               "acc" (format "%.4f" (double (get-in r [:hybrid-only :accuracy])))
               "ms" (format "%.0f" (double (get-in r [:unified :runtime-ms])))
               "/" (format "%.0f" (double (get-in r [:hybrid-only :runtime-ms]))))
      (flush))
    {:mode "b2"
     :token-scheme token-scheme
     :slices results}))
