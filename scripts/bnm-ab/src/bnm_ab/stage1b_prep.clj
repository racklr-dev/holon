(ns bnm-ab.stage1b-prep
  "Builds the fixed GDELT early subset structure and observation tensors
  (raw weekly counts and bnm.series-normalized counts: events per 1000 source
  events with source exposure EMA rate 0.08) for bins 469..768."
  (:require [bnm.events :as ev]
            [bnm.geo :as geo]
            [bnm.series :as series]
            [bnm.structure :as structure]
            [clojure.java.io :as io]
            [clojure.string :as str]))

(def bin-start 469)
(def bin-end 768)
(def burn-bins 200) ; 469..668
(def vol-start 469)
(def vol-end 520) ; first 52 bins for structure volumes
(def scale 1000.0)

(def structure-opts
  {:max-dyads 80 :min-dyad-volume 500.0
   :max-actors 20 :min-actor-volume 500.0
   :max-pairs 10 :min-pair-volume 500.0
   :max-provinces 0 :min-province-volume 1e9
   :min-country-volume 1000.0 :neighbors 3})

(defn parse-bin [line]
  (let [[b a1 s1 a2 s2 adm c n] (str/split line #"\t" -1)]
    [(parse-long b) (not-empty a1) (not-empty s1) (not-empty a2) (not-empty s2)
     (not-empty adm) (parse-long c) (parse-double n)]))

(defn build-structure [path]
  (let [vols
        (with-open [r (io/reader path)]
          (reduce (fn [vols line]
                    (let [[b a1 s1 a2 s2 adm c n] (parse-bin line)]
                      (if (and (>= b vol-start) (<= b vol-end))
                        (structure/tally vols a1 s1 a2 s2 adm n)
                        vols)))
                  (structure/volumes)
                  (line-seq r)))]
    (structure/build vols structure-opts)))

(defn- route-cache [structure]
  (let [ids (mapv :id (:nodes structure))
        index (into {} (map-indexed (fn [i id] [id i]) ids))
        tracked (:tracked structure)
        cache (java.util.HashMap.)]
    (fn route [a1 s1 a2 s2 adm]
      (let [k (str a1 "\t" s1 "\t" a2 "\t" s2 "\t" adm)]
        (or (.get cache k)
            (let [ns (ev/nodes a1 s1 a2 s2 adm tracked)
                  idxs (int-array (keep index ns))]
              (.put cache k idxs)
              idxs))))))

(defn- write-bin!
  [^java.io.Writer raw-w ^java.io.Writer norm-w
   bin bin-ids counts ^long n ^long C ^double exposure]
  (let [f (/ scale exposure)
        nz (volatile! 0)]
    (doseq [i (range n)
            :let [^doubles arr (aget counts i)
                  id (nth bin-ids i)]]
      (dotimes [c C]
        (let [v (aget arr c)]
          (when (> v 0.0)
            (.write raw-w (str bin "\t" id "\t" c "\t" v "\n"))
            (.write norm-w (str bin "\t" id "\t" c "\t" (* v f) "\n"))
            (vswap! nz inc)))))
    (long @nz)))

(defn prep-observations [path structure raw-path norm-path manifest-path]
  (let [bin-ids (mapv :id (:nodes structure))
        n (count bin-ids)
        C 6
        route (route-cache structure)
        zero-bin (fn [] (object-array (repeatedly n #(double-array C))))]
    (io/make-parents raw-path)
    (with-open [raw-w (io/writer raw-path)
                norm-w (io/writer norm-path)
                r (io/reader path)]
      (loop [lines (line-seq r)
             cur-bin nil
             counts (zero-bin)
             total 0.0
             exposure nil
             stats []
             rows 0]
        (if-let [line (first lines)]
          (let [[b a1 s1 a2 s2 adm c nval] (parse-bin line)
                _ (when (or (< b bin-start) (> b bin-end))
                    (throw (ex-info "unexpected bin in early file" {:bin b})))
                _ (when-not (<= 0 c 5)
                    (throw (ex-info "unexpected channel" {:channel c})))
                idxs (route a1 s1 a2 s2 adm)]
            (if (or (nil? cur-bin) (= b cur-bin))
              (let [cs counts
                    cb (or cur-bin b)]
                (doseq [i (range (alength idxs))]
                  (let [^doubles arr (aget cs (aget idxs i))]
                    (aset arr c (+ (aget arr c) (double nval)))))
                (recur (rest lines) cb cs (+ (double total) (double nval))
                       exposure stats (inc rows)))
              (let [exposure' (series/update-exposure exposure total)
                    nz (write-bin! raw-w norm-w cur-bin bin-ids counts n C exposure')
                    stats' (conj stats {:bin cur-bin :total total
                                        :exposure exposure' :nonzero nz})
                    cs (zero-bin)]
                (doseq [i (range (alength idxs))]
                  (let [^doubles arr (aget cs (aget idxs i))]
                    (aset arr c (+ (aget arr c) (double nval)))))
                (recur (rest lines) b cs (double nval) exposure' stats' (inc rows)))))
          (let [[stats' exposure']
                (if cur-bin
                  (let [exposure' (series/update-exposure exposure total)
                        nz (write-bin! raw-w norm-w cur-bin bin-ids counts n C exposure')]
                    [(conj stats {:bin cur-bin :total total
                                  :exposure exposure' :nonzero nz})
                     exposure'])
                  [stats exposure])]
            (spit manifest-path
                  (pr-str {:structure structure
                           :structure-opts structure-opts
                           :bin-range [bin-start bin-end]
                           :volume-bin-range [vol-start vol-end]
                           :burn-in burn-bins
                           :normalization {:raw "raw events per weekly bin per node/channel"
                                           :normalized (str "events per " scale " source events; series/update-exposure rate " series/exposure-rate)
                                           :scale scale
                                           :exposure-rate series/exposure-rate}
                           :rows rows
                           :nonzero-rows (reduce + (map :nonzero stats'))
                           :bins stats'}))
            (println "prep done nodes" n "rows" rows
                     "nonzero" (reduce + (map :nonzero stats'))
                     "bins" (count stats'))))))))

(defn -main [& _]
  (let [base (or (System/getenv "BNM_AB_WORK") "stage1b")
        early (str base "/gdelt-469-768.tsv")
        structure (build-structure early)]
    (spit (str base "/subset-structure.edn")
          (pr-str {:structure structure :opts structure-opts
                   :vol-bins [vol-start vol-end]}))
    (println "structure nodes" (count (:nodes structure))
             (frequencies (map (comp geo/kind :id) (:nodes structure)))
             "tracked" (into {} (map (fn [[k v]] [k (count v)]) (:tracked structure))))
    (prep-observations early structure
                       (str base "/subset.raw.tsv")
                       (str base "/subset.norm.tsv")
                       (str base "/subset-manifest.edn"))))
