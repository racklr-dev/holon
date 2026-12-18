(ns bnm-ab.stage3-real
  "Stage 3 real-data backtest driver: drives holon.lattice.model over the
  bnm.train weekly stream with the same protocol as bnm.train --every 13
  (initial structure from first year volumes, yearly restructure at the
  same period boundaries, normalized observations from bnm.series, issued
  forecasts before outcomes, online calibration/spread/climate/history).
  Writes scored rows per dev/confirm split and an EDN summary under
  BNM_AB_STAGE3_OUT (default /tmp/stage3-holon-<tag>.edn)."
  (:require [bnm-ab.lattice-adapter :as la]
            [bnm-ab.live :as live]
            [bnm.model :as bnm]
            [bnm.series :as series]
            [bnm.structure :as structure]
            [bnm.time :as t]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.lattice.eval :as heval]
            [holon.lattice.model :as lat]))

(def C 6)

(def v4-q-config
  {:bin-days 7
   :decays [0.6 0.97]
   :forget 0.99
   :level-discount 0.95
   :prior-weight 8.0
   :share {:mu 0.8
           :self-same 0.6 :self-cross 0.01
           :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.03 :neighbor-cross 0.001}
   :scale-split [0.4 0.6]
   :blend-forget 0.95
   :disp-rate 0.02
   :max-growth 20.0
   :max-branching 0.95
   :param-uncertainty true
   :pooling true
   :level-noise 0.0
   :bottom-up #{:country}
   :spread-mode :symmetric
   :scale 1000.0})

(defn env-long [k default]
  (if-let [s (System/getenv k)] (parse-long s) default))

(defn env-str [k default]
  (or (System/getenv k) default))

(defn- parse-int-list [s]
  (mapv parse-long (str/split s #",")))

(defn holon-config
  "Translate the super-set bnm config into holon lattice options, keeping
  overlapping model parameters identical and pinning the reference-equivalent
  paths (no L1 penalty, total prior normalization, reference dispersion and
  forecast sampler, cusum off, reference shock/param-uncertainty/bottom-up)
  so this is a like-for-like reference configuration."
  [cfg]
  (merge {:channels 6
          ;; bnm.model has no L1 excitation penalty and normalizes prior
          ;; shares over every source (not per distinct source kind)
          :alpha-l1 0.0
          :prior-normalize :total
          :disp-update :constant-rate
          :cusum-enabled false
          :forecast-mode :posterior-nb
          :channel-names [:verbal-coop :material-coop :verbal-conflict
                          :protest :coercion :violence]}
         (select-keys cfg [:decays :forget :level-discount :prior-weight
                           :share :scale-split :max-growth :max-branching
                           :blend-forget :disp-rate :pooling :level-noise
                           :param-uncertainty :shock :bottom-up])))

(defn- add-actual [actual bin]
  (let [dcls (Class/forName "[D")]
    (reduce-kv
     (fn [acc id arr]
       (let [prev (or (get acc id) (double-array C))]
         (dotimes [c C]
           (aset prev c (+ (aget prev c)
                           (if (instance? dcls arr) (aget ^doubles arr c)
                               (double (nth arr c 0.0))))))
         (assoc acc id prev)))
     actual bin)))

(defn- mean [xs]
  (when (seq xs) (/ (reduce + (map double xs)) (double (count xs)))))

(defn- bss [x ref]
  (when (and x ref (pos? (double ref)))
    (* 100.0 (- 1.0 (/ (double x) (double ref))))))

(defn pooled-totals
  "Row-pooled per-key totals across periods: sums n, sums n*metric and PIT
  counts from raw period totals, then divides by the summed n."
  [results]
  (into (sorted-map)
        (for [key (distinct (mapcat (comp keys :totals) results))
              :let [xs (keep #(get-in % [:totals key]) results)
                    nsum (reduce + 0.0 (keep #(when (:n %) (double (:n %))) xs))]
              :when (pos? nsum)]
          [key (let [wmean (fn [f]
                             (let [vs (keep (fn [t]
                                              (when-let [v (f t)]
                                                [(double (:n t)) (double v)]))
                                            xs)
                                   wn (reduce + 0.0 (map first vs))]
                               (when (pos? wn)
                                 (/ (reduce + 0.0 (map #(* (first %) (second %)) vs))
                                    wn))))
                     pit (when (some :pit xs)
                           (vec (for [i (range 10)]
                                  (/ (reduce + 0.0
                                             (for [t xs :when (:pit t)]
                                               (* (double (:n t))
                                                  (double (nth (:pit t) i)))))
                                     nsum))))]
                 (cond-> {:n (long nsum)
                          :err-model (wmean :err-model)
                          :err-median (wmean :err-median)
                          :err-persist (wmean :err-persist)
                          :err-clim (wmean :err-clim)
                          :crps-model (wmean :crps-model)
                          :crps-hist (wmean :crps-hist)
                          :coverage80 (wmean :coverage80)}
                   pit (assoc :pit pit)))])))

(defn split-metrics
  "Weighted split metrics from per-key pooled totals (which carry summed n);
  escalation metrics use the pooled scored rows when provided."
  [results scored-rows]
  (let [tm (pooled-totals results)
        totals (vals tm)
        nsum (reduce + 0.0 (keep :n totals))
        wmean (fn [f] (when (pos? nsum)
                        (/ (reduce + 0.0 (for [t totals :when (f t)]
                                            (* (double (:n t)) (double (f t)))))
                           nsum)))
        pit (when (pos? nsum)
              (vec (for [i (range 10)]
                     (/ (reduce + 0.0 (for [t totals :when (:pit t)]
                                        (* (double (:n t)) (double (nth (:pit t) i)))))
                        nsum))))
        esc (when scored-rows (heval/escalation-scores scored-rows la/eval-options))]
    (cond-> {:periods (count results)
             :totals-map tm
             :rows (reduce + (for [res results [_ t] (:totals res)] (long (:n t))))
             :err-model (wmean :err-model)
             :err-median (wmean :err-median)
             :err-persist (wmean :err-persist)
             :err-clim (wmean :err-clim)
             :crps-model (wmean :crps-model)
             :crps-hist (wmean :crps-hist)
             :coverage80 (wmean :coverage80)
             :pit pit}
      esc (assoc :escalation
                 {:n (:n esc) :positives (:positives esc) :rate (:rate esc)
                  :brier-model (:brier-model esc) :brier-cal (:brier-cal esc)
                  :brier-hist (:brier-hist esc) :brier-clim (:brier-clim esc)
                  :bss-raw (bss (:brier-model esc) (:brier-clim esc))
                  :bss-cal (bss (:brier-cal esc) (:brier-clim esc))
                  :bss-hist (bss (:brier-hist esc) (:brier-clim esc))
                  :auc-model (:auc-model esc) :auc-hist (:auc-hist esc)
                  :ap-model (:ap-model esc) :ap-hist (:ap-hist esc)
                  :p10-model (get-in esc [:top-model :precision])
                  :p10-hist (get-in esc [:top-hist :precision])
                  :r10-model (get-in esc [:top-model :recall])
                  :r10-hist (get-in esc [:top-hist :recall])
                  :mc-se (:mc-se esc) :brier-mc (:brier-mc esc)}))))

(defn- fmt [x] (if (nil? x) "  -  " (format "%.5f" (double x))))
(defn- fmt4 [x] (if (nil? x) "  -  " (format "%.4f" (double x))))
(defn- fmtp [x] (if (nil? x) "   -  " (format "%+7.1f%%" (double x))))

(defn- print-metrics [label m]
  (println label "periods" (:periods m)
           "| crps" (fmt (:crps-model m)) "(hist" (fmt (:crps-hist m)) ")"
           "| err" (fmt (:err-model m)) "(median" (fmt (:err-median m))
           "persist" (fmt (:err-persist m)) "clim" (fmt (:err-clim m)) ")"
           "| cov80" (fmt4 (:coverage80 m))
           "PIT" (pr-str (mapv #(Math/round (* 100.0 (double %))) (:pit m))))
  (when-let [e (:escalation m)]
    (println "   esc n" (:n e) "pos" (:positives e)
             "BSS raw" (fmtp (:bss-raw e)) "cal" (fmtp (:bss-cal e))
             "hist" (fmtp (:bss-hist e))
             "AUC" (fmt (:auc-model e)) "/" (fmt (:auc-hist e))
             "AP" (fmt (:ap-model e)) "/" (fmt (:ap-hist e))
             "P@10" (fmt (:p10-model e)) "/" (fmt (:p10-hist e))
             "R@10" (fmt (:r10-model e)) "/" (fmt (:r10-hist e))
             "brier" (fmt (:brier-model e)) "/" (fmt (:brier-cal e))
             "/" (fmt (:brier-hist e)) "/" (fmt (:brier-clim e))
             "mc" (fmt (:mc-se e)))))

(defn- period-year [label]
  (parse-long (subs (str label) 0 4)))

(defn- diag-blank []
  {:n 0 :q50-zero 0 :actual-zero 0
   :sum-mean 0.0 :sum-q10 0.0 :sum-q50 0.0 :sum-q90 0.0
   :sum-actual 0.0 :sum-last 0.0})

(defn- diag-row-add [m k r]
  (let [prev (get m k (diag-blank))
        q50 (double (:q50 r))
        act (double (:actual r))]
    (assoc m k
           (-> prev
               (update :n inc)
               (update :q50-zero + (if (< (Math/abs q50) 1e-12) 1 0))
               (update :actual-zero + (if (< (Math/abs act) 1e-12) 1 0))
               (update :sum-mean + (double (:mean r)))
               (update :sum-q10 + (double (:q10 r)))
               (update :sum-q50 + q50)
               (update :sum-q90 + (double (:q90 r)))
               (update :sum-actual + act)
               (update :sum-last + (double (:last r)))))))

(defn- diag-acc
  "Accumulate scored escalation rows by volume stratum, kind and channel,
  plus kind/stratum rolled across channels and the overall total."
  [acc rows]
  (reduce
   (fn [m r]
     (if (and (contains? (:scored-kinds la/eval-options) (:level r))
              (heval/escalation-row? r la/eval-options))
       (let [lvl (:level r) st (:stratum r) ch (:channel r)]
         (-> m
             (diag-row-add [:overall] r)
             (diag-row-add [:kind-stratum lvl st] r)
             (diag-row-add [:kind-stratum-channel lvl st ch] r)))
       m))
   acc rows))

(defn- diag-merge [a b]
  (merge-with (fn [x y]
                (merge-with (fn [u v] (if (number? u) (+ u v) v)) x y))
              a b))

(defn- diag-finalize [acc]
  (into {}
        (for [[k s] acc
              :let [n (long (:n s))]]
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

(defn period-complete?
  "Whether a pending forecast covers all `observed-bins` of its horizon."
  [pending observed-bins]
  (boolean (and (some? pending)
                (= (long observed-bins) (long (:horizon pending))))))

(defn close-period
  "Close the current period at a boundary or end-of-stream. Scores and
  records the period only when `pending` exists and `observed-bins` equals
  its horizon; a partial period is returned as :incomplete-entry without
  scoring. When `pending` is nil (pre-eval warmup) history is still appended
  if :always-history? is true. Returns the updated ctx plus :r :scored
  :complete? :incomplete-entry."
  [{:keys [pending actual hist clim state dev-w conf-w results
           kept-dev kept-conf diag-dev diag-conf hold-scored?
           observed-bins always-history?]
    :as ctx}]
  (cond
    (nil? pending)
    (assoc ctx :r nil :scored nil :complete? false :incomplete-entry nil
           :hist (if always-history?
                   (heval/add-history hist actual C la/eval-options)
                   hist))
    (not (period-complete? pending observed-bins))
    (assoc ctx :r nil :scored nil :complete? false
           :incomplete-entry {:period (:period pending)
                              :observed-bins (long observed-bins)
                              :horizon (long (:horizon pending))})
    :else
    (let [r (heval/score pending {:actual actual :hist hist :clim clim})
          scored (:scored r)
          split (if (<= (period-year (:period r)) (long 2024)) :dev :confirm)
          _ (heval/write-scored! (if (= split :dev) dev-w conf-w) scored)
          state (la/learn-period state (:rows r) (:outcomes r))
          clim (heval/learn-climate clim scored)
          hist (heval/add-history hist actual C la/eval-options)
          results (conj results (assoc (heval/slim r) :split split))
          kept-dev (if (and hold-scored? (= split :dev)) (into kept-dev scored) kept-dev)
          kept-conf (if (and hold-scored? (= split :confirm)) (into kept-conf scored) kept-conf)
          diag-dev (if (= split :dev) (diag-acc diag-dev (:rows r)) diag-dev)
          diag-conf (if (= split :confirm) (diag-acc diag-conf (:rows r)) diag-conf)]
      (assoc ctx :r r :scored scored :complete? true :incomplete-entry nil
             :state state :clim clim :hist hist :results results
             :kept-dev kept-dev :kept-conf kept-conf
             :diag-dev diag-dev :diag-conf diag-conf))))

(defn run
  [{:keys [data-dir sources from eval-from eval-to every sims config
           hold-scored? out-path tag seed-offset holon-extra slice-sha256
           archive-dir]
    :or {data-dir "/Users/yogthos/src/bayesian-news-model/data/bins"
         sources ["gdelt"] from 1979 eval-from 2000 eval-to 2026 every 13
         sims 100 hold-scored? false out-path "/tmp/stage3-holon.edn"
         tag "q" seed-offset 0 holon-extra {} slice-sha256 nil
         archive-dir nil}}]
  (let [bnm-cfg (merge bnm/defaults config)
        bin-days (long (:bin-days bnm-cfg))
        year-of #(live/bin-year % bin-days)
        period-of (if every #(quot (long %) (long every)) year-of)
        label-of (fn [b] (if every (t/date-str (* (long b) bin-days))
                           (str (year-of b))))
        structure-opts (:structure-opts bnm-cfg {})
        dir (str (System/getProperty "java.io.tmpdir") "/stage3-" tag)
        _ (io/make-parents (str dir "/x"))
        diag (str dir "/diagnostics.txt")
        dev-scored-path (str dir "/scored-dev.edn")
        conf-scored-path (str dir "/scored-confirm.edn")
        dev-w (heval/open-scored dev-scored-path)
        conf-w (heval/open-scored conf-scored-path)
        [r1 s1] (live/open-stream data-dir sources nil)
        [vols y0] (live/first-year-volumes s1 bin-days from)
        _ (doseq [r (vals r1)] (.close ^java.io.Reader r))
        _ (when-not vols
            (throw (ex-info "no bins in stream at or after from" {:from from})))
        structure (structure/build vols structure-opts)
        ;; initial routing model mirrors bnm series exposure/volumes
        rm (live/routing-model structure bnm-cfg)
        hcfg (merge (holon-config bnm-cfg) holon-extra)
        hm (la/create-holon structure hcfg)
        state0 (la/eval-state hm {:spread-mode (:spread-mode bnm-cfg :coverage)})
        [r2 s2] (live/open-stream data-dir sources nil)
        stream (->> s2
                    (drop-while #(< (year-of (first %)) (long from)))
                    (take-while #(or (nil? eval-to) (<= (year-of (first %)) (long eval-to)))))
        hold-scored? hold-scored?
        started (System/nanoTime)
        result
        (try
          (loop [stream (seq stream) state state0 rm rm
                 period nil start nil actual {} hist {} clim {}
                 pending nil results [] nbin 0 nent 0 pbins 0
                 kept-dev [] kept-conf [] diag-dev {} diag-conf {}
                 incomplete []]
            (if-not stream
              (let [closed (close-period
                            {:pending pending :actual actual :hist hist :clim clim
                             :state state :dev-w dev-w :conf-w conf-w
                             :results results :kept-dev kept-dev :kept-conf kept-conf
                             :diag-dev diag-dev :diag-conf diag-conf
                             :hold-scored? hold-scored?
                             :observed-bins pbins :always-history? false})
                    r (:r closed)
                    incomplete (if-let [e (:incomplete-entry closed)]
                                 (conj incomplete e) incomplete)]
                (when r
                  (println "period" (:period r) "done; rows" (count (:rows r))
                           "scored" (count (:scored closed))
                           "nodes" (count (:nodes (:model (:state closed))))
                           "elapsed"
                           (format "%.1f"
                                   (/ (double (- (System/nanoTime) started)) 1e9))
                           "s")
                  (flush))
                {:results (:results closed) :nbin nbin :nent nent
                 :state (:state closed)
                 :kept-dev (:kept-dev closed) :kept-conf (:kept-conf closed)
                 :diag-dev (:diag-dev closed) :diag-conf (:diag-conf closed)
                 :incomplete incomplete
                 :finish-ms (/ (double (- (System/nanoTime) started)) 1e6)})
              (let [[b by-source] (first stream)
                    p (period-of b)
                    year (year-of b)]
                (if (and period (not= p period))
                  (let [closed (close-period
                                {:pending pending :actual actual :hist hist :clim clim
                                 :state state :dev-w dev-w :conf-w conf-w
                                 :results results :kept-dev kept-dev :kept-conf kept-conf
                                 :diag-dev diag-dev :diag-conf diag-conf
                                 :hold-scored? hold-scored?
                                 :observed-bins pbins :always-history? true})
                        r (:r closed)
                        scored (:scored closed)
                        state (:state closed)
                        clim (:clim closed)
                        hist (:hist closed)
                        results (:results closed)
                        kept-dev (:kept-dev closed)
                        kept-conf (:kept-conf closed)
                        diag-dev (:diag-dev closed)
                        diag-conf (:diag-conf closed)
                        incomplete (if-let [e (:incomplete-entry closed)]
                                     (conj incomplete e) incomplete)
                        year-changed? (or (not every) (not= year (year-of start)))
                        rm (if (and year-changed? (:restructure? bnm-cfg true))
                             (live/restructure-routing rm structure-opts)
                             rm)
                        state (if (and year-changed? (:restructure? bnm-cfg true))
                                (assoc state :model
                                       (la/restructure-holon (:model state)
                                                             (:structure rm)))
                                state)
                        horizon (count (take-while #(= p (period-of %)) (iterate inc b)))
                        label (label-of b)
                        live? (and (<= eval-from year eval-to)
                                   (or (nil? eval-to) (<= year eval-to)))
                        pending (when live?
                                  (let [t1 (System/nanoTime)
                                        fc (lat/forecast (:model state)
                                                         {:horizon horizon :sims sims
                                                          :seed (+ (long p) (long seed-offset))
                                                          :samples? true})
                                        pend (la/prepare-forecast
                                              state fc {:period label :horizon horizon
                                                        :sims sims})
                                        ms (/ (double (- (System/nanoTime) t1)) 1e6)]
                                    (println "forecast" label (count (:ids pend)) "nodes"
                                             (format "%.0f" ms) "ms")
                                    (flush)
                                    pend))
                        _ (when r
                            (println "period" (:period r) "done; rows" (count (:rows r))
                                     "scored" (count scored)
                                     "nodes" (count (:nodes (:model state)))
                                     "elapsed"
                                     (format "%.1f"
                                             (/ (double (- (System/nanoTime) started)) 1e9))
                                     "s")
                            (flush))]
                    ;; keep the current bin in the stream: the boundary branch
                    ;; scores the ended period and issues the next forecast; the
                    ;; observation branch must still observe bin b (bnm.train
                    ;; re-cons's it for the same reason).
                    (recur stream state rm p b {} hist clim pending results
                           nbin nent 0 kept-dev kept-conf diag-dev diag-conf incomplete))
                  (let [[hm' rm' obs] (live/observe-bin (:model state) rm b by-source {:sparse? false})
                        state (assoc state :model hm')
                        actual' (add-actual actual obs)]
                    (recur (next stream) state rm' p (or start b) actual'
                           hist clim pending results (inc nbin) (+ nent (count obs))
                           (inc pbins) kept-dev kept-conf diag-dev diag-conf incomplete))))))
          (finally
            (heval/close-scored! dev-w)
            (heval/close-scored! conf-w)
            (doseq [r (vals r2)] (.close ^java.io.Reader r))))
        results (:results result)
        dev-res (filterv #(= :dev (:split %)) results)
        conf-res (filterv #(= :confirm (:split %)) results)
        split-of (fn [res rows-kept] (split-metrics res rows-kept))
        dev-m (split-of dev-res (when hold-scored? (:kept-dev result)))
        conf-m (split-of conf-res (when hold-scored? (:kept-conf result)))
        all-m (split-of results (when hold-scored?
                                  (into (:kept-dev result) (:kept-conf result))))
        summary {:tag tag
                 :slice-sha256 slice-sha256
                 :contract {:sources sources :from from :eval-from eval-from
                            :eval-to eval-to :every every :sims sims
                            :seed-offset seed-offset
                            :slice-sha256 slice-sha256
                            :data-dir data-dir
                            :reference-config bnm-cfg :holon-config hcfg
                            :holon-extra holon-extra
                            :spread-mode (:spread-mode bnm-cfg :coverage)
                            :nodes-initial (count (:nodes structure))
                            :nodes-final (count (:nodes (:model (:state result))))
                            :bins (:nbin result) :obs-entries (:nent result)
                            :periods (count results)
                            :period-labels (mapv :period results)
                            :dev-scored-path dev-scored-path
                            :confirm-scored-path conf-scored-path
                            :incomplete-periods (:incomplete result)
                            :finish-ms (:finish-ms result)}
                 :dev dev-m :confirm conf-m :all all-m
                 :diagnostics {:dev (diag-finalize (:diag-dev result))
                               :confirm (diag-finalize (:diag-conf result))
                               :all (diag-finalize (diag-merge (:diag-dev result)
                                                               (:diag-conf result)))}
                 :periods (vec results)}
        _ (spit out-path (pr-str summary))
        _ (when archive-dir
            (io/make-parents (str archive-dir "/x"))
            (io/copy (io/file dev-scored-path)
                     (io/file archive-dir "scored-dev.edn"))
            (io/copy (io/file conf-scored-path)
                     (io/file archive-dir "scored-confirm.edn")))]
    (println "=== stage3 holon" tag "===")
    (println "slice sha256" (or slice-sha256 "-"))
    (println "contract bins" (:nbin result) "entries" (:nent result) "periods" (count results)
             "nodes" (count (:nodes (:model (:state result)))) "-> see out" out-path)
    (println "dev     (2000-2024)" (count dev-res) "periods")
    (print-metrics "holon dev    " dev-m)
    (println "confirm (2025-2026)" (count conf-res) "periods")
    (print-metrics "holon confirm" conf-m)
    (print-metrics "holon all    " all-m)
    (when-let [d (get-in summary [:diagnostics :all [:overall]])]
      (println "diag q50=0 frac" (format "%.4f" (double (:frac-q50-zero d 0.0)))
               "actual=0 frac" (format "%.4f" (double (:frac-actual-zero d 0.0)))
               "mean-q50" (format "%.5f" (double (:mean-q50 d 0.0)))
               "mean-actual" (format "%.5f" (double (:mean-actual d 0.0)))))
    (println "out" out-path)
    summary))

(defn -main [& _]
  (let [cfg-str (System/getenv "BNM_AB_STAGE3_CONFIG")
        cfg (if cfg-str (edn/read-string cfg-str) v4-q-config)
        extra-str (System/getenv "BNM_AB_STAGE3_HOLON_EXTRA")
        holon-extra (if (and extra-str (not (str/blank? extra-str)))
                      (edn/read-string extra-str) {})
        sources (mapv str (str/split (env-str "BNM_AB_STAGE3_SOURCES" "gdelt") #","))
        opts {:data-dir (env-str "BNM_AB_DATA_DIR"
                                 "/Users/yogthos/src/bayesian-news-model/data/bins")
              :sources sources
              :from (env-long "BNM_AB_STAGE3_FROM" 1979)
              :eval-from (env-long "BNM_AB_STAGE3_EVAL_FROM" 2000)
              :eval-to (env-long "BNM_AB_STAGE3_EVAL_TO" 2026)
              :every (env-long "BNM_AB_STAGE3_EVERY" 13)
              :sims (env-long "BNM_AB_STAGE3_SIMS" 100)
              :config cfg
              :hold-scored? (= "1" (env-str "BNM_AB_STAGE3_HOLD_SCORED" "0"))
              :tag (env-str "BNM_AB_STAGE3_TAG" "q")
              :out-path (env-str "BNM_AB_STAGE3_OUT" "/tmp/stage3-holon.edn")
              :seed-offset (env-long "BNM_AB_STAGE3_SEED_OFFSET" 0)
              :slice-sha256 (env-str "BNM_AB_STAGE3_SLICE_SHA" nil)
              :archive-dir (env-str "BNM_AB_STAGE3_ARCHIVE_DIR" nil)
              :holon-extra holon-extra}]
    (run opts)))
