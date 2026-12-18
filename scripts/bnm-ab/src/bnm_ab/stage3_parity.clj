(ns bnm-ab.stage3-parity
  "Model-core parity diagnostic: build holon.lattice.model and bnm.model from
  one structure and one shared config, feed identical observation maps bin by
  bin, and compare per-node/channel mu, alpha, ybar, lam, disp and kappa.
  Synthetic mode uses a small fixed hierarchy and random observations; slice
  mode uses the real GDELT slice first-year structure and first N bins (with
  unit = scale/sum exposure and yearly restructure). Setting
  BNM_AB_PARITY_FORECAST=1 also compares horizon-13 forecast samples/moments
  (BNM_AB_PARITY_SIMS, BNM_AB_PARITY_HORIZON)."
  (:require [bnm-ab.lattice-adapter :as la]
            [bnm-ab.live :as live]
            [bnm-ab.stage3-real :as s3]
            [bnm.model :as bnm]
            [bnm.series :as series]
            [bnm.structure :as structure]
            [clojure.java.io :as io]
            [holon.lattice.model :as lat]
            [holon.rng :as rng]))

(defn env [k default] (or (System/getenv k) default))
(defn env-long [k default] (parse-long (env k (str default))))

(def bnm-config (merge bnm/defaults s3/v4-q-config))

(defn synthetic-structure []
  ;; bottom-up node order, as bnm.structure/build produces: leaves and local
  ;; views first, then countries, subregions, regions and the world last.
  {:nodes [{:id "RUS|UKR" :level 0 :parents ["RUS" "UKR"] :neighbors [] :children []}
           {:id "UKR:*" :level 0 :parents ["UKR"] :neighbors [] :children []}
           {:id "RUS:*" :level 0 :parents ["RUS"] :neighbors [] :children []}
           {:id "UKR:GOV" :level 1 :parents ["UKR"] :neighbors ["UKR:MIL"] :children []}
           {:id "UKR:MIL" :level 1 :parents ["UKR"] :neighbors ["UKR:GOV"] :children []}
           {:id "RUS:GOV" :level 1 :parents ["RUS"] :neighbors [] :children []}
           {:id "UKR.12" :level 1 :parents ["UKR"] :neighbors [] :children []}
           {:id "UKR" :level 2 :parents ["s/eastern-europe"] :neighbors ["RUS"]
            :children ["RUS|UKR" "UKR:*" "UKR:GOV" "UKR.12"]}
           {:id "RUS" :level 2 :parents ["s/eastern-europe"] :neighbors ["UKR"]
            :children ["RUS|UKR" "RUS:*" "RUS:GOV"]}
           {:id "s/eastern-europe" :level 3 :parents ["r/europe"] :neighbors [] :children ["UKR" "RUS"]}
           {:id "r/europe" :level 4 :parents ["world"] :neighbors [] :children ["s/eastern-europe"]}
           {:id "world" :level 5 :parents [] :neighbors [] :children ["r/europe"]}]})

(def n-fields
  [{:name :mu :getter :mu}
   {:name :alpha :getter :alpha}
   {:name :ybar :getter :ybar}
   {:name :lam :getter :lam}
   {:name :disp :getter :disp}
   {:name :kappa :getter :kappa}
   {:name :mu-share :getter :mu-share}
   {:name :prior :getter :prior}
   {:name :h :getter :h}
   {:name :lam-own :getter :lam-own}
   {:name :lam-ch :getter :lam-ch}
   {:name :loss-own :getter :loss-own}
   {:name :loss-ch :getter :loss-ch}
   {:name :chsum :getter :chsum}])

(defn- compare-bin [b h bin]
  (let [h-by-id (:index h)]
    ;; explicit loop over bnm nodes/fields
    (loop [nodes (:nodes b) out []]
      (if (seq nodes)
        (let [bn (first nodes)
              id (:id bn)
              hi (get h-by-id id)
              _ (when (nil? hi) (throw (ex-info "missing holon node" {:id id :ids (keys h-by-id)})))
              hn (nth (:nodes h) hi)
              res (loop [fs n-fields out []]
                    (if (seq fs)
                      (let [{:keys [name getter]} (first fs)
                            ba (get bn getter)
                            ha (get hn getter)]
                        (if (or (nil? ba) (nil? ha))
                          (recur (next fs)
                                 (conj out {:field name :node id :kind (:kind hn)
                                            :missing (if (nil? ba) :bnm (if (nil? ha) :holon :both))}))
                          (let [^doubles ba ba
                                ^doubles ha ha
                                n (min (alength ba) (alength ha))
                                m (loop [i 0 maxa 0.0 maxr 0.0 fi -1 fba 0.0 fha 0.0]
                                    (if (< i n)
                                      (let [bv (aget ba i) hv (aget ha i)
                                            ad (Math/abs (- bv hv))
                                            rd (/ ad (Math/max 1e-12 (Math/abs bv)))
                                            [maxa maxr fi fba fha]
                                            (if (> rd maxr)
                                              [(max maxa ad) rd i bv hv]
                                              [(max maxa ad) maxr fi fba fha])]
                                        (recur (inc i) maxa maxr fi fba fha))
                                      [maxa maxr fi fba fha]))]
                            (recur (next fs)
                                   (conj out {:field name :node id :kind (:kind hn)
                                              :max-abs (nth m 0) :max-rel (nth m 1)
                                              :idx (nth m 2) :bnm (nth m 3) :holon (nth m 4)})))))
                      out))]
          (recur (next nodes) (into out res)))
        out))))

(defn- finding? [c]
  (or (:missing c)
      (and (> (:max-rel c 0.0) 1e-6) (> (:max-abs c 0.0) 1e-9))))

(defn- samples-summary [^doubles xs]
  (let [n (alength xs)
        s (double-array xs)
        _ (java.util.Arrays/sort s)
        mean (/ (reduce + 0.0 (seq xs)) (double n))
        var (reduce + 0.0 (for [x (seq xs)] (let [d (- (double x) mean)] (* d d))))
        sd (Math/sqrt (/ var (double n)))]
    {:mean mean :sd sd
     :q10 (aget s (quot n 10)) :q50 (aget s (quot n 2))
     :q90 (aget s (quot (* 9 n) 10))
     :p-any (/ (double (count (filter pos? (seq xs)))) (double n))}))

(defn- compare-forecast [b h sims horizon]
  (println "== forecast parity horizon" horizon "sims" sims "==")
  (let [bf (bnm/forecast b {:horizon horizon :sims sims :seed 7})
        hf (lat/forecast h {:horizon horizon :sims sims :seed 7 :samples? true})
        ids (:ids bf)
        b-index (:index b)
        max-sample (atom 0.0)
        max-mom (atom 0.0)
        first-find (atom nil)
        nchecks (atom 0)]
    (doseq [id ids
            :let [bi (get b-index id)
                  ^doubles bt (aget ^objects (:totals bf) bi)
                  hs (get-in hf [id :samples])]
            c (range 6)
            :let [^doubles hsample (nth hs c)
                  bs (double-array (for [s (range sims)] (aget bt (+ (* s 6) c))))
                  bsum (samples-summary bs)
                  hsum (samples-summary hsample)
                  sd (reduce max 0.0
                             (map (fn [s] (Math/abs (- (aget bs s) (aget hsample s))))
                                  (range sims)))
                  md (reduce max 0.0
                             (for [k [:mean :sd :q10 :q50 :q90 :p-any]]
                               (let [bv (double (get bsum k))
                                     hv (double (get hsum k))]
                                 (/ (Math/abs (- bv hv)) (max 1e-9 (Math/abs bv))))))]]
      (swap! nchecks inc)
      (swap! max-sample max sd)
      (swap! max-mom max md)
      (when (and (nil? @first-find) (> md 1e-6))
        (reset! first-find {:id id :channel c :bnm bsum :holon hsum :max-sample sd :max-rel md})))
    (println "forecast nodes" (count ids) "checks" @nchecks
             "max-sample-abs" (double @max-sample)
             "max-moment-rel" (double @max-mom))
    (if-let [f @first-find]
      (do (println "FIRST FORECAST DIVERGENCE") (prn f))
      (println "forecast samples/moments match"))
    {:max-sample @max-sample :max-mom @max-mom :first @first-find}))

(defn- summarize [all-results bins]
  (let [flat (mapcat :comparisons all-results)
        maxes (into {}
                    (for [{:keys [name]} n-fields]
                      [name (reduce max 0.0 (keep #(when (= name (:field %)) (:max-rel %)) flat))]))
        maxabs (into {}
                     (for [{:keys [name]} n-fields]
                       [name (reduce max 0.0 (keep #(when (= name (:field %)) (:max-abs %)) flat))]))
        first (first (filter finding? flat))]
    (println "mode" (if bins "slice" "synthetic") "bins" (count all-results))
    (println "max relative diff by field:")
    (doseq [{:keys [name]} n-fields]
      (println (format "  %-8s max-rel %.3e  max-abs %.3e"
                       (clojure.core/name name) (double (get maxes name 0.0))
                       (double (get maxabs name 0.0)))))
    (if first
      (do
        (println "FIRST DIVERGENCE")
        (prn (select-keys first [:bin :node :kind :field :idx :missing
                                 :bnm :holon :max-abs :max-rel]))
        (println "finding count" (count (filter finding? flat))
                 "of" (count flat) "field-node-bin checks"))
      (println "no divergence beyond rel 1e-6 / abs 1e-9"))
    {:max-rel maxes :max-abs maxabs :first-divergence first
     :finding-count (count (filter finding? flat))}))

(defn run-synthetic [bins seed]
  (let [structure (synthetic-structure)
        hcfg (s3/holon-config bnm-config)
        bm (bnm/create structure bnm-config)
        hm (la/create-holon structure hcfg)
        r (rng/make-rng seed)
        ids (mapv :id (:nodes structure))
        C 6]
    (loop [bin 0 b bm h hm results []]
      (if (< bin bins)
        (let [obs (into {} (for [id ids]
                             [id (double-array (for [c (range C)]
                                                 (* (rng/next-double! r)
                                                    (if (= c 1) 4.0 1.0))))]))
              b' (bnm/observe! b bin obs)
              h' (lat/observe! h bin obs)
              cmp (compare-bin b' h' bin)
              res (conj results {:bin bin :comparisons cmp})
              first-bad (first (filter finding? cmp))]
          (when first-bad
            (println "bin" bin "first finding" (pr-str (select-keys first-bad
                                                                    [:node :kind :field :idx :bnm :holon :max-rel :max-abs])))
            (flush))
          (recur (inc bin) b' h' res))
        (do
          (when (= "1" (env "BNM_AB_PARITY_FORECAST" "0"))
            (compare-forecast b h
                              (env-long "BNM_AB_PARITY_SIMS" 2000)
                              (env-long "BNM_AB_PARITY_HORIZON" 13)))
          (summarize results nil))))))

(defn run-slice [data-dir bins]
  (let [[r1 s1] (live/open-stream data-dir ["gdelt"] nil)
        [vols _] (live/first-year-volumes s1 7 2023)]
    (doseq [r (vals r1)] (.close r))
    (when-not vols (throw (ex-info "no slice volumes" {:data-dir data-dir})))
    (let [structure (structure/build vols {})
          hcfg (s3/holon-config bnm-config)
          bm (bnm/create structure bnm-config)
          hm (la/create-holon structure hcfg)
          [r2 s2] (live/open-stream data-dir ["gdelt"] nil)
          stream (->> s2
                      (drop-while #(< (live/bin-year (first %) 7) 2023))
                      (take bins))]
      (try
        (loop [xs (seq stream) b bm h hm results [] n 0 period nil start nil
               last-unit 1.0]
          (if xs
            (let [[bin by-source] (first xs)
                  p (quot (long bin) 13)
                  year (live/bin-year bin 7)
                  restructure? (and period (not= p period)
                                    (not= year (live/bin-year start 7)))
                  [b h] (if restructure?
                          (let [struct (structure/build (series/volumes b) {})]
                            [(-> (bnm/restructure b struct) series/with-routes)
                             (la/restructure-holon h struct)])
                          [b h])
                  start (if (and period (not= p period)) bin start)
                  bv (-> (series/with-volumes b bin)
                         (cond-> (not (:routes b)) series/with-routes))
                  [bv obs] (series/observations bv bin by-source)
                  unit (double (bnm/unit bv))
                  b' (bnm/observe! (assoc bv :bin bin) bin obs)
                  h' (lat/observe! h bin obs {:unit unit})
                  cmp (compare-bin b' h' bin)
                  res (conj results {:bin bin :comparisons cmp})
                  first-bad (first (filter finding? cmp))]
              (when first-bad
                (println "bin" bin "first finding" (pr-str (select-keys first-bad
                                                                        [:node :kind :field :idx :bnm :holon :max-rel :max-abs])))
                (flush))
              (recur (next xs) b' h' res (inc n) p (or start bin) unit))
            (do (println "slice structure nodes" (count (:nodes structure))
                         "obs-entries first bin" n "last-unit" last-unit)
                (when (= "1" (env "BNM_AB_PARITY_FORECAST" "0"))
                  (compare-forecast b h
                                    (env-long "BNM_AB_PARITY_SIMS" 100)
                                    (env-long "BNM_AB_PARITY_HORIZON" 13)))
                (summarize results bins))))
        (finally
          (doseq [r (vals r2)] (.close ^java.io.Reader r)))))))

(defn -main [& _]
  (let [mode (env "BNM_AB_PARITY_MODE" "synthetic")
        bins (env-long "BNM_AB_PARITY_BINS" (if (= mode "slice") 52 20))
        seed (env-long "BNM_AB_PARITY_SEED" 42)
        data-dir (env "BNM_AB_DATA_DIR"
                      "/Users/yogthos/src/bayesian-news-model/data/bins")]
    (if (= mode "slice")
      (run-slice data-dir bins)
      (run-synthetic bins seed))))
