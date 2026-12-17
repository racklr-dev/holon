(ns bnm-ab.stage2d-live
  "Stage 2 D2 verification: live ingestion adapter parity with bnm.train on a
  deterministic synthetic two-source stream, plus a ~7.5k-node sparse observe
  scale check. Run from an empty work directory (run.sh stage2d-live) because
  bnm.train reads data/bins and writes data/runs relative to cwd."
  (:require [bnm-ab.live :as live]
            [bnm-ab.lattice-adapter :as la]
            [bnm.geo :as geo]
            [bnm.model :as bmodel]
            [bnm.series :as series]
            [bnm.store :as store]
            [bnm.structure :as structure]
            [bnm.train :as train]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.lattice.model :as lat]))

;; --- deterministic synthetic bnm train stream ----------------------------------------------

(defn- gdelt-records [b]
  (let [n0 (+ 1 (mod (* b 3 7) 4))
        n1 (mod b 3)
        n5 (+ 1 (mod b 5))
        n2 (+ 1 (mod b 4))]
    (cond-> []
      true (conj [b "USA" "GOV" "FRA" "GOV" "" 0 (str n0 ".0")])
      true (conj [b "USA" "GOV" "FRA" "MIL" "" 1 (str n1 ".0")])
      (zero? (mod b 2)) (conj [b "USA" "GOV" "USA" "OPP" "USA.01" 5 (str n5 ".0")])
      (zero? (mod b 3)) (conj [b "GBR" "MIL" "RUS" "GOV" "" 3 (str (mod b 2) ".0")])
      (zero? (mod b 5)) (conj [b "FRA" "MIL" "FRA" "OPP" "FRA.02" 2 (str n2 ".0")])
      (zero? (mod b 7)) (conj [b "USA" "GOV" "GBR" "GOV" "" 4 "1.0"])
      (and (>= b 60) (<= b 120))
      (conj [b "GBR" "MIL" "RUS" "GOV" "" 3 (str (+ 4 (mod b 4)) ".0")]))))

(defn- icews-records [b]
  (if (and (>= b 10) (<= b 155) (zero? (mod b 2)) (not= b 60))
    (cond-> [[b "USA" "GOV" "FRA" "GOV" "" 0 (str (+ 1 (mod b 3)) ".0")]]
      (zero? (mod b 4)) (conj [b "FRA" "MIL" "FRA" "OPP" "FRA.02" 2 (str (+ 1 (mod b 2)) ".0")])
      (zero? (mod b 10)) (conj [b "USA" "GOV" "USA" "OPP" "USA.01" 5 "1.0"]))
    []))

(defn- write-tsv! [path rows]
  (spit path (apply str (for [r rows] (str (str/join "\t" r) "\n")))))

(defn- write-fixture! []
  (let [dir (io/file "data/bins")]
    (.mkdirs dir)
    (write-tsv! (str dir "/gdelt.tsv")
                (for [b (range 164) :when (not= b 60) r (gdelt-records b)] r))
    (write-tsv! (str dir "/icews.tsv")
                (for [b (range 164) r (icews-records b)] r))))

;; --- bnm.train origin outputs and observation parity ---------------------------------------

(defn- origin-files [dir]
  (->> (.list (io/file dir))
       (filter #(str/starts-with? (.getName %) "origin-"))
       (sort-by #(.getName %))))

(defn- same-obs? [a b]
  (and (= (set (keys a)) (set (keys b)))
       (every? (fn [k]
                 (let [^doubles x (get a k) ^doubles y (get b k)]
                   (java.util.Arrays/equals x y)))
               (keys a))))

(defn- parity-pass [sources every from to]
  (let [bin-days 7
        open (fn [] (live/open-stream "data/bins" sources nil))
        [r1 s1] (open)
        [vols y0] (live/first-year-volumes s1 bin-days from)
        _ (doseq [r (vals r1)] (.close ^java.io.Reader r))
        st0 (structure/build vols {})
        bm0 (bmodel/create st0 {})
        hm0 (la/create-holon st0 {:channels 6})
        rm0 (live/routing-model st0 {})
        [r2 stream] (open)
        stream (->> stream
                    (drop-while #(< (live/bin-year (first %) bin-days) from))
                    (take-while #(<= (live/bin-year (first %) bin-days) to)))
        year-of #(live/bin-year % bin-days)
        period-of (if every #(quot (long %) (long every)) year-of)
        result
        (try
          (reduce
           (fn [st [b by-source]]
             (let [p (period-of b)
                   period (:period st)
                   start (:start st)
                   year-changed? (and start
                                      (or (not every)
                                          (not= (year-of b) (year-of start))))
                   period-changed? (and period (not= p period))
                   restructure? (and period-changed? year-changed?)
                   st (if (and period-changed? (not restructure?))
                        (assoc st :period p :start b)
                        st)
                   [st bm hm rm]
                   (if restructure?
                     (let [st-b (structure/build (series/volumes (:bm st)) {})
                           bm' (bmodel/restructure (:bm st) st-b)
                           st-h (structure/build (series/volumes (:rm st)) {})
                           hm' (la/restructure-holon (:hm st) st-h)
                           rm' (live/restructure-routing (:rm st) {})
                           ids-b (mapv :id (:nodes bm'))
                           ids-h (mapv :id (:nodes hm'))
                           ids-st (mapv :id (:nodes st-h))
                           ids-equal (and (= ids-b ids-h ids-st)
                                          (= (mapv :id (:nodes st-b)) ids-b))]
                       (when-not ids-equal
                         (println "STRUCT MISMATCH at bin" b))
                       [(-> st
                            (assoc :period p :start b)
                            (update :struct-events conj
                                    {:bin b :ids-equal ids-equal :nodes (count ids-h)}))
                        bm' hm' rm'])
                     [st (:bm st) (:hm st) (:rm st)])
                   bm (:bm st) hm (:hm st) rm (:rm st)
                   [bm' obs-b] (series/observe-bin! bm b by-source)
                   rm1 (if (get-in rm [:volumes :units]) rm
                           (assoc rm :volumes {:epoch b :units (java.util.HashMap.)}))
                   [hm' rm' obs-h] (live/observe-bin hm rm1 b by-source {:sparse? false})
                   ok (same-obs? obs-b obs-h)
                   vb (series/volumes bm')
                   vh (series/volumes rm')
                   vok (and (= (set (keys vb)) (set (keys vh)))
                            (every? (fn [k]
                                      (< (Math/abs (- (double (get vb k))
                                                      (double (get vh k)))) 1e-12))
                                    (keys vb)))]
               (when-not ok (println "OBS MISMATCH bin" b))
               (when-not vok (println "VOL MISMATCH bin" b))
               (-> st
                   (assoc :bm bm' :hm hm' :rm rm'
                          :period p :start (if period-changed? b (or start b)))
                   (update :bins inc)
                   (update :obs-ok #(if ok (inc %) %))
                   (update :obs-mismatch #(if ok % (inc %)))
                   (update :vol-ok #(if vok (inc %) %)))))
           {:bm bm0 :hm hm0 :rm rm0 :period nil :start nil
            :bins 0 :obs-ok 0 :obs-mismatch 0 :vol-ok 0 :struct-events []}
           stream)
          (finally
            (doseq [r (vals r2)] (.close ^java.io.Reader r))))]
    (assoc result
           :initial-ids (mapv :id (:nodes st0))
           :final-bnm-ids (mapv :id (:nodes (:bm result)))
           :final-hol-ids (mapv :id (:nodes (:hm result))))))

(defn- check-mode [every name]
  (let [sources ["gdelt" "icews"]
        args (cond-> {:sources "gdelt,icews" :eval-from "1970" :eval-to "1972"
                      :to "1973" :sims "8" :from "1970" :name name
                      :save-origins true}
               every (assoc :every (str every)))
        _ (binding [*out* (java.io.StringWriter.)] (train/run args))
        bnm-origins (vec (for [f (origin-files (str "data/runs/" name))]
                           (let [m (store/read-file (str "data/runs/" name "/" (.getName f)))
                                 nm (.getName f)
                                 lbl (subs nm 7 (- (count nm) 4))]
                             {:period lbl
                              :ids (mapv :id (:nodes (:structure m)))
                              :nodes (count (:nodes m))})))
        hol (live/run-train-stream
             {:data-dir "data/bins" :sources sources
              :from 1970 :to 1973 :eval-from 1970 :eval-to 1972
              :every (some-> every str) :sims 8 :forecast? true
              :store-forecast? false :capture-ids? true :sparse? false
              :holon-config {:channels 6}})
        hol-origins (:origins hol)]
    {:origins-bnm (count bnm-origins)
     :origins-hol (count hol-origins)
     :periods-ids-equal (= (mapv (juxt :period :ids) bnm-origins)
                           (mapv (juxt :period :ids) hol-origins))
     :bnm-origin-nodes (mapv (juxt :period :nodes) bnm-origins)
     :hol-origin-summary (mapv (juxt :period :bin :horizon :nodes) hol-origins)
     :restructures (:restructures hol)
     :initial-nodes (:initial-nodes hol)
     :bins-observed (:bins-observed hol)
     :obs-entries (:obs-entries hol)
     :forecasts (:origin-forecasts hol)}))

;; --- ~7.5k node sparse observe scale check ------------------------------------------------

(defn- scale-volumes []
  (let [countries (->> (:countries @geo/registry) (map :iso3) sort vec)
        n (count countries)
        sectors (->> geo/sectors keys sort vec)
        dyad-pairs (vec (for [i (range n) j (range (inc i) n)] [i j]))
        actors (vec (for [c countries s sectors] (geo/actor c s)))
        pairs (vec (for [c countries
                         i (range (count sectors))
                         j (range (inc i) (count sectors))]
                     (geo/dyad (geo/actor c (nth sectors i))
                               (geo/actor c (nth sectors j)))))
        provs (vec (for [c countries k (range 1 10)] (str c ".A" k)))
        v (transient {})
        v (reduce (fn [v c] (assoc! v c 10000.0)) v countries)
        v (reduce (fn [v [i j]]
                    (let [a (nth countries i) b (nth countries j)]
                      (assoc! v (geo/dyad a b)
                              (+ 50.0 (double (- 2500 (mod (+ (* i 37) (* j 101)) 2500)))))))
                  v (take 2500 dyad-pairs))
        v (reduce (fn [v [i a]]
                    (assoc! v a (+ 50.0 (double (- 1500 (mod (* i 13) 1500))))))
                  v (map-indexed vector (take 1500 actors)))
        v (reduce (fn [v [i p]]
                    (assoc! v p (+ 50.0 (double (- 1500 (mod (* i 29) 1500))))))
                  v (map-indexed vector (take 1500 pairs)))
        v (reduce (fn [v [i p]]
                    (assoc! v p (+ 50.0 (double (- 1500 (mod (* i 17) 1500))))))
                  v (map-indexed vector (take 1500 provs)))]
    (persistent! v)))

(defn- closure-count [nodes index active]
  (let [n (count nodes)
        seen (long-array n)
        chs (mapv (fn [nd] (mapv #(index %) (:children nd))) nodes)]
    (loop [stack (mapv #(long (index %)) active) c 0]
      (if (seq stack)
        (let [i (long (peek stack)) st (pop stack)]
          (if (pos? (aget seen i))
            (recur st c)
            (do (aset seen i 1)
                (recur (into st (nth chs i)) (inc c)))))
        c))))

(defn- bench-ms [f warm n]
  (dotimes [_ warm] (f))
  (let [ts (vec (for [_ (range n)]
                  (let [t0 (System/nanoTime)]
                    (f)
                    (/ (double (- (System/nanoTime) t0)) 1e6))))
        s (vec (sort ts))]
    {:min (first s)
     :median (nth s (quot (count s) 2))
     :mean (/ (reduce + s) (double (count s)))
     :n n}))

(defn- array-bytes [node]
  (let [dcls (Class/forName "[D")
        icls (Class/forName "[I")
        lcls (Class/forName "[J")]
    (reduce (fn [acc [_ v]]
              (cond
                (instance? dcls v) (+ acc (* 8 (alength ^doubles v)))
                (instance? icls v) (+ acc (* 4 (alength ^ints v)))
                (instance? lcls v) (+ acc (* 8 (alength ^longs v)))
                :else acc))
            0 node)))

(defn- model-array-mb [model]
  (/ (reduce + (map array-bytes (:nodes model))) 1048576.0))

(defn- scale-check []
  (let [t0 (System/nanoTime)
        st (structure/build (scale-volumes))
        build-ms (/ (double (- (System/nanoTime) t0)) 1e6)
        nodes (:nodes st)
        ids (mapv :id nodes)
        t1 (System/nanoTime)
        m0 (la/create-holon st {:channels 6})
        create-ms (/ (double (- (System/nanoTime) t1)) 1e6)
        leaves (filter #(re-find #"\|" %) ids)
        countries (filter #(re-matches #"[A-Z]{3}" %) ids)
        actors (filter #(re-matches #"[A-Z]{3}:[A-Z]{3}" %) ids)
        provs (filter #(re-matches #"[A-Z]{3}\.\S+" %) ids)
        active-small (vec (take 64 leaves))
        active-world (vec (concat ["world"] (take 20 countries) (take 30 leaves)
                                  (take 10 actors) (take 10 provs)))
        mk-obs (fn [active]
                 (into {} (for [id active]
                            [id (double-array
                                 (for [c (range 6)]
                                   (+ 0.5 (double (mod (+ (count id) c) 4)))))])))
        obs-s (mk-obs active-small)
        obs-w (mk-obs active-world)
        index (:index m0)
        r-s (bench-ms #(lat/observe! m0 1 obs-s {:active active-small}) 2 15)
        mw (la/create-holon st {:channels 6})
        r-w (bench-ms #(lat/observe! mw 1 obs-w {:active active-world}) 1 4)
        full-obs (into {} (for [id ids]
                            [id (double-array [1.0 0.5 0.2 0.1 0.0 0.0])]))
        md (la/create-holon st {:channels 6})
        r-d (bench-ms #(lat/observe! md 1 full-obs) 1 3)]
    {:nodes (count nodes)
     :build-ms build-ms
     :create-ms create-ms
     :array-mb (model-array-mb m0)
     :active-small (count active-small)
     :closure-small (closure-count nodes index active-small)
     :active-world (count active-world)
     :closure-world (closure-count nodes index active-world)
     :sparse-small r-s
     :sparse-world r-w
     :dense r-d
     :reasonable (and (< (:min r-s) 100.0)
                      (< (:min r-w) 3000.0)
                      (< (:min r-d) 3000.0)
                      (< (model-array-mb m0) 500.0))}))

(defn -main [& _]
  (let [t0 (System/currentTimeMillis)
        _ (write-fixture!)
        pc (check-mode 13 "ref-q")
        py (check-mode nil "ref-y")
        pp (parity-pass ["gdelt" "icews"] 13 1970 1972)
        sc (scale-check)]
    (println "=== stage2d live parity ===")
    (println "every 13 origins bnm" (:origins-bnm pc) "holon" (:origins-hol pc)
             "periods+ids equal" (:periods-ids-equal pc))
    (println "bnm origins (period nodes)" (pr-str (:bnm-origin-nodes pc)))
    (println "hol origins (period bin horizon nodes)" (pr-str (:hol-origin-summary pc)))
    (println "every 13 restructures" (pr-str (:restructures pc)))
    (println "calendar-year origins bnm" (:origins-bnm py) "holon" (:origins-hol py)
             "periods+ids equal" (:periods-ids-equal py))
    (println "calendar-year restructures" (pr-str (:restructures py)))
    (println "parity pass bins" (:bins pp)
             "obs exact" (:obs-ok pp) "obs mismatch" (:obs-mismatch pp)
             "volumes/exposure exact" (:vol-ok pp)
             "restructure checks" (pr-str (:struct-events pp)))
    (println "holon every-13 initial nodes" (:initial-nodes pc)
             "bins observed" (:bins-observed pc) "obs entries" (:obs-entries pc)
             "forecasts" (count (:forecasts pc)))
    (println "=== stage2d scale (~7.5k nodes) ===")
    (println "nodes" (:nodes sc) "structure build ms" (:build-ms sc)
             "holon create ms" (:create-ms sc)
             "model node arrays MB" (:array-mb sc))
    (println "sparse active 64 (closure" (:closure-small sc) "):"
             (pr-str (:sparse-small sc)))
    (println "sparse realistic active" (:active-world sc)
             "(closure" (:closure-world sc) "):" (pr-str (:sparse-world sc)))
    (println "dense all nodes:" (pr-str (:dense sc)))
    (println "reasonable" (:reasonable sc))
    (println "ms" (- (System/currentTimeMillis) t0))))
