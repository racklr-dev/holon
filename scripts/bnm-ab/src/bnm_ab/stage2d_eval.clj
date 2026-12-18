(ns bnm-ab.stage2d-eval
  "Stage 2 D3 verification: bnm.eval/calibrate/track-compatible scoring
  parity and multi-step period evaluation workflow on synthetic worlds and
  Stage 1b raw/normalized periods with history, climatology, persistence
  benchmarks, escalation/strata and spread/coverage calibration learned
  across periods at the same issued-before-outcome timing."
  (:require [augur.calibrate :as pcal]
            [augur.math :as m]
            [bnm-ab.lattice-adapter :as la]
            [bnm-ab.stage1b :as s1b]
            [bnm.calibrate :as bcal]
            [bnm.eval :as beval]
            [bnm.model :as bnm]
            [bnm.track :as btrack]
            [clojure.string :as str]
            [holon.lattice.calibrate :as hcal]
            [holon.lattice.eval :as heval]
            [holon.lattice.model :as lat]
            [holon.lattice.track :as htrack]))

(def C 6)
(def horizon 13)
(def sims 64)

;; --- parity of eval/calibrate/track against bnm ---------------------------------------------

(defn- close-enough? [a b]
  (cond
    (and (number? a) (number? b)) (< (Math/abs (- (double a) (double b))) 1e-9)
    (and (map? a) (map? b)) (and (= (set (keys a)) (set (keys b)))
                                 (every? (fn [k] (close-enough? (get a k) (get b k))) (keys a)))
    (and (sequential? a) (sequential? b)) (and (= (count a) (count b))
                                               (every? true? (map close-enough? a b)))
    (and (instance? (Class/forName "[D") a) (instance? (Class/forName "[D") b))
    (and (= (alength ^doubles a) (alength ^doubles b))
         (every? true? (for [i (range (alength ^doubles a))]
                         (close-enough? (aget ^doubles a i) (aget ^doubles b i)))))
    :else (= a b)))

(defn- parity-structure []
  {:nodes [{:id "USA" :level 2 :parents ["r/americas"] :neighbors ["FRA"] :children []}
           {:id "USA|FRA" :level 0 :parents ["USA" "FRA"] :neighbors [] :children []}
           {:id "USA:GOV" :level 1 :parents ["USA"] :neighbors [] :children []}
           {:id "r/americas" :level 4 :parents ["world"] :neighbors [] :children ["USA"]}]})

(defn- parity-samples [p id c]
  (let [g (m/rng (+ 7001 (* 97 p) (* 13 c) (count id)))
        arr (double-array 16)]
    (dotimes [s 16]
      (aset arr s (double (+ 1 (m/poisson! g (+ 0.8 (if (= c 5) 2.0 0.4)))))))
    arr))

(defn- eval-parity-mode [mode]
  (let [struct (parity-structure)
        ids (mapv :id (:nodes struct))
        kinds (into {} (for [n (:nodes struct)] [(:id n) (la/kind-of (:id n))]))
        hm (la/create-holon struct {:channels C})
        hist0 (into {} (for [id ids]
                         [id (vec (for [q (range 2)]
                                    (double-array (for [c (range C)]
                                                    (+ 1.0 (mod (+ c q (count id)) 4))))))]))
        clim0 {}
        go
        (loop [p 1, spread {}, cal {}, hist hist0, clim clim0, ok true, nrows 0, widen-ok true]
          (if (> p 5)
            {:ok (and ok widen-ok) :rows-checked nrows :widen-ok widen-ok}
            (let [samples-map (into {} (for [id ids]
                                         [id (vec (for [c (range C)]
                                                    (parity-samples p id c))) ]))
                  totals (object-array (count ids))]
              (doseq [[i id] (map-indexed vector ids)]
                (let [^doubles t (double-array (* 16 C))
                      sm (get samples-map id)]
                  (dotimes [c C]
                    (let [^doubles arr (nth sm c)]
                      (dotimes [s 16] (aset t (+ (* s C) c) (aget arr s)))))
                  (aset totals i t)))
              (let [fc-b {:ids ids :horizon horizon :sims 16 :totals totals :period p
                          :calibration cal :spread spread :spread-mode mode}
                    fc-h (heval/prepare-forecast
                          hm (into {} (for [[id sm] samples-map] [id {:samples sm}]))
                          {:period p :horizon horizon :sims 16 :ids ids
                           :calibration cal :spread spread :spread-mode mode
                           :eval-options la/eval-options
                           :kinds kinds})
                    actual (into {} (for [id ids]
                                      [id (double-array (for [c (range C)]
                                                          (+ 0.5 (double (mod (+ p c (count id)) 5)))))]))
                    ctx {:actual actual :hist hist :clim clim}
                    rb (beval/score fc-b ctx)
                    rh (heval/score fc-h ctx)
                    rows-ok (and (= (count (:rows rb)) (count (:rows rh)))
                                 (every? true? (map close-enough? (:rows rb) (:rows rh))))
                    scored-ok (close-enough? (:scored rb) (:scored rh))
                    outcomes-ok (close-enough? (:outcomes rb) (:outcomes rh))
                    totals-ok (close-enough? (:totals rb) (:totals rh))
                    esc-ok (close-enough? (beval/escalation-scores (:scored rb))
                                          (heval/escalation-scores (:scored rh)))
                    spread-b (bcal/learn-by mode spread (:rows rb))
                    spread-h (hcal/learn-by mode spread (:rows rh))
                    cal-b (pcal/learn cal (beval/outcomes (:rows rb)) bcal/probability)
                    cal-h (pcal/learn cal (heval/outcomes (:rows rh) la/eval-options) hcal/probability)
                    widen-now
                    (every? (fn [key]
                              (let [xs (double-array [0.0 1.0 2.0 4.0 8.0 16.0 32.0 64.0])
                                    wa (bcal/widen-by mode spread key xs)
                                    wh (hcal/widen-by mode spread key xs)]
                                (close-enough? (vec wa) (vec wh))))
                            [[:country :violence :active]
                             [:country :violence :low]
                             [:country :violence :quiet]
                             [:region :protest :low]])
                    hist-b (beval/add-history hist actual)
                    hist-h (heval/add-history hist actual C la/eval-options)
                    clim-b (beval/learn-climate clim (:scored rb))
                    clim-h (heval/learn-climate clim (:scored rh))
                    step-ok (and rows-ok scored-ok outcomes-ok totals-ok esc-ok
                                 (close-enough? spread-b spread-h)
                                 (close-enough? cal-b cal-h)
                                 (close-enough? clim-b clim-h)
                                 (every? (fn [id]
                                           (every? true?
                                                   (map close-enough?
                                                        (get hist-b id) (get hist-h id))))
                                         (keys hist-b)))]
                (recur (inc p) spread-b cal-b hist-b clim-b
                       (and ok step-ok) (+ nrows (count (:rows rb)))
                       (and widen-ok widen-now))))))
        _ (when-not (:ok go)
            (println "EVAL PARITY MISMATCH mode" mode "after rows" (:rows-checked go)))]
    go))

(defn- eval-parity []
  (let [modes [:coverage :coverage-sides :sides :symmetric]
        results (mapv (fn [mode] [mode (eval-parity-mode mode)]) modes)]
    {:ok (every? (comp :ok second) results)
     :rows-checked (reduce + (map (comp :rows-checked second) results))
     :widen-ok (every? (comp :widen-ok second) results)
     :modes (vec modes)}))

(defn- track-parity []
  (let [struct {:nodes [{:id "USA" :level 2 :parents [] :neighbors [] :children []}]}
        rows [{:node "USA" :channel :violence :p-escalate 0.4 :sims 8
               :p-cal 0.35 :p-hist 0.3 :p-clim 0.2 :stratum :active
               :last 10.0 :low 5.0 :median 10.0 :high 15.0 :bin 1 :horizon 2}
              {:node "USA" :channel :protest :p-escalate 0.2 :sims 8
               :p-cal 0.2 :p-hist 0.2 :p-clim 0.2 :stratum :quiet
               :last 4.0 :low 2.0 :median 4.0 :high 8.0 :bin 1 :horizon 2}]
        bm0 (-> (bnm/create struct {:period-bins 2}) (assoc :bin 1))
        bm (-> bm0 (btrack/register rows)
               (btrack/observe 2 {"USA" (doto (double-array C) (aset 5 12.0))})
               (btrack/observe 3 {"USA" (doto (double-array C) (aset 5 8.0))})
               (btrack/observe 4 {"USA" (double-array C)}))
        hstate0 {:model (-> (la/create-holon struct {:channels C :period-bins 2})
                            (assoc :bin 1))
                 :calibration {} :spread {} :spread-mode :coverage
                 :eval-options la/eval-options :track {}}
        hs (-> (htrack/register hstate0 rows)
               (htrack/observe 2 {"USA" (doto (double-array C) (aset 5 12.0))})
               (htrack/observe 3 {"USA" (doto (double-array C) (aset 5 8.0))})
               (htrack/observe 4 {"USA" (double-array C)}))
        brec (btrack/record bm)
        hrec (htrack/record hs)]
    {:calibration-equal (close-enough? (:calibration bm) (:calibration hs))
     :spread-equal (close-enough? (:spread bm) (:spread hs))
     :record-equal (close-enough? brec hrec)
     :hist-equal (close-enough? (get-in bm [:track :hist "USA"])
                                (get-in hs [:track :hist "USA"]))
     :clim-equal (close-enough? (get-in bm [:track :clim])
                                (get-in hs [:track :clim]))
     :ok (and (close-enough? (:calibration bm) (:calibration hs))
              (close-enough? (:spread bm) (:spread hs))
              (close-enough? brec hrec)
              (close-enough? (get-in bm [:track :hist "USA"])
                             (get-in hs [:track :hist "USA"]))
              (close-enough? (get-in bm [:track :clim])
                             (get-in hs [:track :clim])))}))

;; --- period evaluation workflow -------------------------------------------------------------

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

(defn- workflow-metrics [results]
  (let [rows (mapcat :rows results)
        scored (mapcat :scored results)
        agg (heval/aggregate results)
        totals (vals (:totals agg))
        nsum (reduce + (keep :n totals))
        wmean (fn [f] (when (pos? nsum)
                        (/ (reduce + (for [t totals :when (f t)]
                                       (* (double (:n t)) (double (f t)))))
                           (double nsum))))
        pit (when (pos? nsum)
              (vec (for [i (range 10)]
                     (/ (reduce + (for [t totals :when (:pit t)]
                                    (* (double (:n t)) (double (nth (:pit t) i)))))
                        (double nsum)))))
        esc (heval/escalation-scores scored)
        cov80 (for [r (mapcat :rows results)]
                (if (<= (double (:q10 r)) (double (:actual r)) (double (:q90 r))) 1.0 0.0))]
    {:periods (count results)
     :rows (count rows)
     :err-model (wmean :err-model)
     :err-persist (wmean :err-persist)
     :err-clim (wmean :err-clim)
     :crps-model (wmean :crps-model)
     :crps-hist (wmean :crps-hist)
     :coverage80 (wmean :coverage80)
     :coverage-rows (mean cov80)
     :pit pit
     :escalation {:n (:n esc) :positives (:positives esc)
                  :rate (:rate esc)
                  :brier-model (:brier-model esc)
                  :brier-cal (:brier-cal esc)
                  :brier-hist (:brier-hist esc)
                  :brier-clim (:brier-clim esc)
                  :bss-raw (bss (:brier-model esc) (:brier-clim esc))
                  :bss-cal (bss (:brier-cal esc) (:brier-clim esc))
                  :bss-hist (bss (:brier-hist esc) (:brier-clim esc))
                  :auc-model (:auc-model esc) :auc-hist (:auc-hist esc)
                  :ap-model (:ap-model esc) :ap-hist (:ap-hist esc)
                  :p10-model (get-in esc [:top-model :precision])
                  :p10-hist (get-in esc [:top-hist :precision])
                  :r10-model (get-in esc [:top-model :recall])
                  :r10-hist (get-in esc [:top-hist :recall])
                  :mc-se (:mc-se esc) :brier-mc (:brier-mc esc)}}))

(defn- period-coverage [r]
  (let [rows (:rows r)
        n (count rows)
        hit (count (filter (fn [x]
                             (<= (double (:q10 x)) (double (:actual x))
                                 (double (:q90 x)))) rows))]
    (/ (double hit) (double (max 1 n)))))

(defn- coverage-by-period [results]
  (let [by-p (group-by :period results)]
    (vec (for [p (sort (keys by-p))]
           (mean (map period-coverage (get by-p p)))))))

(defn- run-bnm-workflow [bins structure {:keys [exposures eval-from-bin]}]
  (let [n (count bins)
        h horizon s sims]
    (loop [t 0 bm (bnm/create structure {}) actual {} hist {} clim {}
           results [] pending nil]
      (if (= t n)
        {:results results :model bm}
        (let [p (quot t h)
              boundary? (and (pos? t) (zero? (mod t h)))
              [bm actual hist clim results pending]
              (if boundary?
                (let [r (when pending (beval/score pending {:actual actual :hist hist :clim clim}))
                      mode (get-in bm [:config :spread-mode] :coverage)
                      bm (cond-> bm
                           r (-> (update :calibration #(pcal/learn (or % {}) (:outcomes r) bcal/probability))
                                 (update :spread #(bcal/learn-by mode (or % {}) (:rows r)
                                                            (bcal/shock-learning (:config bm))))))
                      clim (cond-> clim r (beval/learn-climate (:scored r)))
                      hist (beval/add-history hist actual)
                      results (cond-> results r (conj r))]
                  [bm {} hist clim results nil])
                [bm actual hist clim results pending])
              ;; make the new forecast on boundary after state updates
              pending
              (if (and boundary? (nil? pending) (>= t eval-from-bin)
                       (<= (+ t h) n))
                (let [fc (bnm/forecast bm {:horizon h :sims s :seed p})]
                  (assoc fc :period p
                         :calibration (:calibration bm)
                         :spread (:spread bm)
                         :spread-mode (get-in bm [:config :spread-mode] :coverage)))
                pending)
              bin (nth bins t)
              bm-in (if exposures (assoc bm :exposure {"gdelt" (double (nth exposures t))}) bm)
              bm' (bnm/observe! bm-in t bin)
              actual' (add-actual actual bin)]
          (recur (inc t) bm' actual' hist clim results pending))))))

(defn- run-holon-workflow [bins structure {:keys [eval-from-bin]}]
  (let [n (count bins) h horizon s sims]
    (loop [t 0 state (la/eval-state (la/create-holon structure {:channels C}))
           actual {} hist {} clim {} results [] pending nil]
      (if (= t n)
        {:results results :state state}
        (let [p (quot t h)
              boundary? (and (pos? t) (zero? (mod t h)))
              [state actual hist clim results pending]
              (if boundary?
                (let [r (when pending (heval/score pending {:actual actual :hist hist :clim clim}))
                      state (if r (la/learn-period state (:rows r) (:outcomes r)) state)
                      clim (cond-> clim r (heval/learn-climate (:scored r)))
                      hist (heval/add-history hist actual C la/eval-options)
                      results (cond-> results r (conj r))]
                  [state {} hist clim results nil])
                [state actual hist clim results pending])
              pending
              (if (and boundary? (nil? pending) (>= t eval-from-bin)
                       (<= (+ t h) n))
                (let [hm (:model state)
                      fc (lat/forecast hm {:horizon h :sims s :seed p :samples? true})]
                  (la/prepare-forecast state fc {:period p :horizon h :sims s}))
                pending)
              bin (nth bins t)
              hm' (lat/observe! (:model state) t bin)
              state (assoc state :model hm')
              actual' (add-actual actual bin)]
          (recur (inc t) state actual' hist clim results pending))))))

;; --- reporting and modes --------------------------------------------------------------------

(defn- fmt [x] (if (nil? x) "  -  " (format "%.5f" (double x))))
(defn- fmt4 [x] (if (nil? x) "  -  " (format "%.4f" (double x))))
(defn- fmtp [x] (if (nil? x) "   -  " (format "%+7.1f%%" (double x))))

(defn- print-summary [label m]
  (println label
           "periods" (:periods m) "rows" (:rows m)
           "| crps" (fmt (:crps-model m)) "(hist" (fmt (:crps-hist m)) ")"
           "| err" (fmt (:err-model m)) "(persist" (fmt (:err-persist m))
           "clim" (fmt (:err-clim m)) ")"
           "| cov80" (fmt4 (:coverage80 m)) "PIT" (pr-str (mapv #(Math/round (* 100.0 (double %))) (:pit m)))
           "| esc n" (get-in m [:escalation :n])
           "pos" (get-in m [:escalation :positives])
           "BSS raw" (fmtp (get-in m [:escalation :bss-raw]))
           "cal" (fmtp (get-in m [:escalation :bss-cal]))
           "hist" (fmtp (get-in m [:escalation :bss-hist]))
           "AUC" (fmt (get-in m [:escalation :auc-model])) "/" (fmt (get-in m [:escalation :auc-hist]))
           "AP" (fmt (get-in m [:escalation :ap-model])) "/" (fmt (get-in m [:escalation :ap-hist]))
           "P@10" (fmt (get-in m [:escalation :p10-model])) "/" (fmt (get-in m [:escalation :p10-hist]))
           "R@10" (fmt (get-in m [:escalation :r10-model])) "/" (fmt (get-in m [:escalation :r10-hist]))
           "brier" (fmt (get-in m [:escalation :brier-model])) "/" (fmt (get-in m [:escalation :brier-cal]))
           "/" (fmt (get-in m [:escalation :brier-hist])) "/" (fmt (get-in m [:escalation :brier-clim]))
           "mc" (fmt (get-in m [:escalation :mc-se]))))

(defn- print-coverage-series [label results]
  (println label "coverage by period"
           (pr-str (mapv #(Math/round (* 1000.0 (double %))) (coverage-by-period results)))))

;; --- synthetic hierarchy periods with scheduled escalations --------------------------------

(def synth-countries ["USA" "FRA" "GBR" "RUS" "CHN" "IND"])
(def synth-subregions {"s/northern-america" "r/americas"
                       "s/western-europe" "r/europe"
                       "s/eastern-europe" "r/europe"
                       "s/eastern-asia" "r/asia"
                       "s/southern-asia" "r/asia"})
(def synth-country-subregion {"USA" "s/northern-america" "FRA" "s/western-europe"
                              "GBR" "s/western-europe" "RUS" "s/eastern-europe"
                              "CHN" "s/eastern-asia" "IND" "s/southern-asia"})
(def synth-dyads [["USA" "FRA"] ["USA" "GBR"] ["GBR" "RUS"] ["CHN" "IND"]])
(def synth-actors ["USA:GOV" "FRA:GOV" "GBR:GOV" "RUS:GOV" "CHN:GOV" "IND:GOV"])
(def synth-regions ["r/americas" "r/europe" "r/asia"])

(defn synth-structure []
  (let [countries (set synth-countries)
        sub-of synth-country-subregion
        countries-by-sub (reduce (fn [m c] (update m (get sub-of c) (fnil conj []) c))
                                 {} synth-countries)
        subs-by-reg (reduce (fn [m [s r]] (update m r (fnil conj []) s))
                            {} synth-subregions)]
    {:nodes
     (vec
      (concat
      (for [[a b] synth-dyads]
        {:id (str (first (sort [a b])) "|" (second (sort [a b])))
         :level 0 :parents [a b] :neighbors [] :children []})
      (for [a synth-actors]
        {:id a :level 1 :parents [(subs a 0 3)] :neighbors [] :children []})
      (for [c synth-countries]
        {:id c :level 2 :parents [(get sub-of c)]
         :neighbors (vec (take 2 (sort (remove #{c} synth-countries))))
         :children (vec (concat [(str c ":*")]
                                (for [[a b] synth-dyads :when (or (= a c) (= b c))]
                                  (str (first (sort [a b])) "|" (second (sort [a b]))))))})
      (for [[s r] synth-subregions]
        {:id s :level 3 :parents [r] :neighbors (vec (take 2 (sort (remove #{s} (keys synth-subregions)))))
         :children (vec (get countries-by-sub s []))})
      (for [r synth-regions]
        {:id r :level 4 :parents ["world"] :neighbors (vec (take 1 (sort (remove #{r} synth-regions))))
         :children (vec (get subs-by-reg r []))})
      [{:id "world" :level 5 :parents [] :neighbors []
        :children (vec synth-regions)}]))}))

(defn- synth-world-bins [ws n]
  (let [nodes (:nodes (synth-structure))
        g (m/rng (+ 9000 (long ws)))
        esc-ch [5 3 4 2]
        ch-scale [1.0 0.8 0.9 0.7 0.6 0.5]]
    (vec
     (for [t (range n)]
       (let [p (quot t horizon)
             target-country (nth synth-countries (mod (+ p ws) (count synth-countries)))
             target-ch (nth esc-ch (mod (+ p (* 2 ws)) (count esc-ch)))
             obs {}]
         (reduce
          (fn [acc node]
            (let [id (:id node)
                  kind (la/kind-of id)
                  base (case kind
                         :world 1.4 :region 1.0 :subregion 0.75
                         :country 0.55 :actor 0.30 :dyad 0.28 0.4)
                  ^doubles arr (double-array C)]
              (dotimes [c C]
                (let [surge (if (and (= id target-country) (= c target-ch)) 2.5 1.0)]
                  (aset arr c (double (m/poisson! g (* surge base (nth ch-scale c)))))))
              (assoc acc id arr)))
          obs nodes))))))

(defn- run-synthetic [worlds]
  (let [structure (synth-structure)
        _ (println "synthetic hierarchy nodes" (count (:nodes structure))
                   "periods/world 14 (bins 0..699, eval origins 507..676)")
        acc (atom {:holon [] :bnm []})]
    (doseq [ws worlds]
      (println "synthetic world" ws)
      (let [bins (synth-world-bins ws 700)
            bh (run-holon-workflow bins structure {:eval-from-bin 500})
            bb (run-bnm-workflow bins structure {:eval-from-bin 500})]
        (swap! acc update :holon into (:results bh))
        (swap! acc update :bnm into (:results bb))))
    (let [mh (workflow-metrics (:holon @acc))
          mb (workflow-metrics (:bnm @acc))]
      (println "=== stage2d eval synthetic hierarchy worlds" (vec worlds)
               "periods/world" (:periods mh) "rows" (:rows mh)
               "escalations" (get-in mh [:escalation :positives]))
      (print-summary "holon" mh)
      (print-summary "bnm  " mb)
      (print-coverage-series "holon" (:holon @acc))
      (print-coverage-series "bnm  " (:bnm @acc))
      mh mb)))

(defn- run-stage1b [units]
  (let [structure (s1b/load-structure)
        manifest (s1b/load-manifest)
        exposures (when (= units "normalized")
                    (mapv :exposure (:bins manifest)))
        bins (s1b/load-bins structure units)
        opts {:eval-from-bin 200 :exposures exposures}
        bh (run-holon-workflow bins structure opts)
        bb (run-bnm-workflow bins structure opts)
        mh (workflow-metrics (:results bh))
        mb (workflow-metrics (:results bb))]
    (println "=== stage2d eval stage1b" units
             "periods" (:periods mh) "rows" (:rows mh))
    (print-summary "holon" mh)
    (print-summary "bnm  " mb)
    (print-coverage-series "holon" (:results bh))
    (print-coverage-series "bnm  " (:results bb))
    mh mb))

(defn -main [& _]
  (let [mode (or (System/getenv "BNM_AB_EVAL_MODE") "parity")]
    (case mode
      "parity" (let [ep (eval-parity)
                     tp (track-parity)]
                 (println "=== stage2d eval parity ===")
                 (println "eval rows/score/spread/calibration parity"
                          (:ok ep) "rows checked" (:rows-checked ep)
                          "spread modes" (:modes ep) "widen parity" (:widen-ok ep))
                 (println "track/record parity" tp))
      "synthetic" (let [ws (if-let [s (System/getenv "BNM_AB_WORLDS")]
                             (mapv parse-long (str/split s #","))
                             (vec (range 1 13)))]
                    (run-synthetic ws))
      "raw" (run-stage1b "raw")
      "normalized" (run-stage1b "normalized")
      (throw (ex-info "BNM_AB_EVAL_MODE must be parity, synthetic, raw or normalized" {:mode mode})))))
