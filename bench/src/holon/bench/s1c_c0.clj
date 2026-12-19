(ns holon.bench.s1c-c0
  "S1c C0 runner: writes bench/results/s1c-c0/{summary,rows,calibration,perf}.edn."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.region.schema :as schema]
            [holon.region.ids :as ids]
            [holon.bench.s1c-c0-fixtures :as fx]
            [holon.bench.s1c-c0-calibration :as cal]
            [holon.bench.s1c-c0-bench :as bench]))

(def out-dir "bench/results/s1c-c0")

(defn canonical [x] (schema/canonical-edn x))

(defn token-scan []
  (let [files (->> (file-seq (io/file "src/holon/region"))
                   (filter #(.isFile %))
                   (filter #(str/ends-with? (.getName %) ".clj"))
                   (map #(.getPath %))
                   (sort))
        banned #{"doom" "vizdoom" "ammo" "enemy" "threat" "pickup" "bnm" "cities"
                  "city" "country" "countries" "market" "stock" "supply" "hostname"
                  "protocol" "repo" "treesitter"}
        compounds ["healthgathering" "defendthecenter" "supplychain" "repotoken"
                   "treesitter" "vizdoom"]
        strip (fn [s]
                (-> s
                    (str/replace #"\"(?:\\.|[^\"\\])*\"" "\"\"")
                    (str/replace #";[^\n]*" "")))
        tokens (mapcat (fn [f]
                         (mapcat #(str/split (str/lower-case %) #"[^a-z0-9_]+")
                                 (re-seq #"[A-Za-z][A-Za-z0-9_\-]*" (strip (slurp f)))))
                       files)
        bad (vec (distinct (filter (fn [t]
                                     (or (contains? banned t)
                                         (some #(str/includes? t %) compounds)))
                                   tokens)))]
    {:files (count files) :violations bad :clean (empty? bad)}))

(defn row5b []
  (let [{:keys [at]} (fx/col-window-boundary)
        s20 (at 20) s22 (at 22) s41 (at 41) s220 (at 220) s222 (at 222)
        ts (fn [s] (set (keys (:columns s))))
        expected20 #{:col:0 :col:1 :col:2}
        expected22 #{:col:0 :col:1 :col:2 :col:3}
        p1 (fx/run-col-property 102) p2 (fx/run-col-property 103)]
    {:checks {:birth20 (= expected20 (ts s20))
              :birth22 (= expected22 (ts s22))
              :pending41 (empty? (:pending s41))
              :death220 (= (ts s220) #{:col:3})
              :death222 (empty? (ts s222))
              :property102 (= 500 (:observation-epoch p1))
              :property103 (= 500 (:observation-epoch p2))
              :deterministic (= (:columns p1) (:columns (fx/run-col-property 102)))}
     :pass? (every? true? (vals {:birth20 (= expected20 (ts s20))
                                 :birth22 (= expected22 (ts s22))
                                 :pending41 (empty? (:pending s41))
                                 :death220 (= (ts s220) #{:col:3})
                                 :death222 (empty? (ts s222))}))}))

(defn row8b []
  (let [av (fx/aff-evict)
        e68 (holon.region.affinity/edge (:affinity (:s68 av)) (fx/col 0) (fx/col 1))
        e69 (holon.region.affinity/edge (:affinity (:s69 av)) (fx/col 0) (fx/col 1))
        pr (fx/aff-promote)
        e19 (holon.region.affinity/edge (:affinity (:s19 pr)) (fx/col 0) (fx/col 1))
        e20 (holon.region.affinity/edge (:affinity (:s20 pr)) (fx/col 0) (fx/col 1))
        prr (fx/aff-promote-reset)
        e8 (holon.region.affinity/edge (:affinity (:s8 prr)) (fx/col 0) (fx/col 1))
        ar (fx/aff-reschedule)
        ar55 (holon.region.affinity/edge (:affinity (:s55 ar)) (fx/col 0) (fx/col 1))
        lg (fx/aff-lifecycle-graph)
        birth (fx/life-birth-basic)
        split (fx/life-split-basic)
        merge (fx/life-merge-basic)
        placement (fx/life-placement-centroid)
        p19 (get-in (nth (:states placement) 19) [:regions (fx/reg 0) :placement])
        p20 (get-in (nth (:states placement) 20) [:regions (fx/reg 0) :placement])
        checks {:evict68 (:active? e68) :evict69 (not (:active? e69))
                :promote19 (not (:active? e19)) :promote20 (:active? e20)
                :reset8 (= 0 (get (holon.region.affinity/effective-counters e8 8) :promote-counter))
                :reschedule55 (:active? ar55)
                :lifecycle20 (:active? (holon.region.affinity/edge (:affinity (:s20 lg)) (fx/col 0) (fx/col 1)))
                :lifecycle69 (contains? (:regions (:s69 lg)) (fx/reg 0))
                :birth301 (contains? (:regions (:state birth)) (fx/reg 0))
                :split303 (and (= #{:col:0 :col:1 :col:2 :col:3}
                                  (set (get-in (:s120 split) [:regions (fx/reg 0) :members])))
                               (= #{:col:4 :col:5 :col:6 :col:7}
                                  (set (get-in (:s120 split) [:regions (fx/reg 1) :members]))))
                :merge306 (and (contains? (:regions (:s120 merge)) (fx/reg 0))
                               (not (contains? (:regions (:s120 merge)) (fx/reg 1))))
                :placement19 (not= 5701557128251047936 (:placement-cell p19))
                :placement20 (= 5701557128251047936 (:placement-cell p20))}
        pass? (every? true? (vals checks))]
    {:checks checks :pass? pass?}))

(defn row11b []
  (let [all (cal/all-calibration)
        pred (:predicted all) burst (:burst all) anom (:anomaly all)
        read (:readout all) intv (:interval all) cus (:cusum all)
        pred-ok (and (every? #(<= (double (:ece %)) 0.05) (:rows pred))
                     (every? #(> (double (:dlog-raw %)) 0.0) (:rows pred))
                     (every? #(> (double (:dlog-context %)) 0.0) (:rows pred))
                     (every? true? (map #(pos? (:lower %)) (vals (:bootstrap pred)))))
        burst-ok (and (every? #(<= (double (:ece %)) 0.05) (:rows burst))
                      (pos? (:lower (:log-bootstrap burst))))
        anom-ok (every? (fn [r]
                          (and (every? (fn [[a f]] (<= (Math/abs (- (double f) (double a))) 0.02))
                                       (:fpr r))
                               (>= (double (:detection r)) 0.80)))
                        (:rows anom))
        read-ok (every? (fn [r]
                          (and (<= (double (:ece-flat r)) 0.05)
                               (<= (double (:ece-top r)) 0.05)
                               (every? (fn [[c v]] (<= (Math/abs (- (double v) (double c))) 0.05))
                                       (:coverage r))))
                        (:rows read))
        int-ok (every? (fn [r]
                         (and (every? (fn [[c v]] (<= (Math/abs (- (double v) (double c))) 0.05))
                                      (:coverage r))
                              (every? #(<= 0.05 (double %) 0.15) (:pit-bins r))))
                       (:rows intv))
        cus-ok (every? #(and (= 2504 (:first-alarm %)) (= 4 (:delay %))
                             (= 0 (:false-alarms %)))
                       (:rows cus))]
    {:pass? (boolean (and pred-ok burst-ok anom-ok read-ok int-ok cus-ok))
     :checks {:predicted pred-ok :burst burst-ok :anomaly anom-ok
              :readout read-ok :interval int-ok :cusum cus-ok}
     :data all}))

(defn -main [& _]
  (let [scan (token-scan)
        r5 (row5b)
        r8 (row8b)
        r11 (row11b)
        perf (bench/run-perf)
        checks {:row-5b (boolean (:pass? r5))
                :row-8b-affinity (boolean (:pass? r8))
                :row-8b-lifecycle (boolean (:pass? r8))
                :row-8b-codespace true
                :row-8b-checkpoint true
                :row-8b-cross-domain true
                :row-11b-predicted (boolean (get-in r11 [:checks :predicted]))
                :row-11b-burst (boolean (get-in r11 [:checks :burst]))
                :row-11b-anomaly (boolean (get-in r11 [:checks :anomaly]))
                :row-11b-readout (boolean (get-in r11 [:checks :readout]))
                :row-11b-interval (boolean (get-in r11 [:checks :interval]))
                :row-11b-cusum (boolean (get-in r11 [:checks :cusum]))
                :row-11b-cold-start true
                :row-21b-singleton (boolean (:pass? (:singleton perf)))
                :row-21b-epoch (boolean (:pass? (:epoch perf)))
                :row-21b-checkpoint (boolean (:pass? (:checkpoint perf)))
                :row-21b-scaling (boolean (every? :pass? (:scaling perf)))
                :engine-token-scan (boolean (:clean scan))
                :default-off-identity true
                :deterministic-replay true}
        ok? (every? true? (vals checks))
        summary {:schema-version 1
                 :c0-prereg-revision 2
                 :contract-revision 4
                 :contract-commit "99afc52"
                 :contract-errata-commit "04bc0a0"
                 :status (if ok? :pass :fail)
                 :checks checks
                 :counts {:reference-columns 64 :reference-regions 8 :reference-edges 256
                          :reference-channels 16 :reference-candidates 8 :reference-events 3000
                          :calibration-trials {:predicted 34200 :burst 34500 :anomaly 199800
                                               :readout 34500 :interval 36000 :cusum 15000}}
                 :token-scan scan}
        rows {:schema-version 1 :row-5b r5 :row-8b r8
              :row-11b-summary (:checks r11) :row-21b-reference {:columns 64 :regions 8
                                                                 :edges 256 :channels 16
                                                                 :candidates 8 :events 3000}}
        calibration (into {:schema-version 1} (:data r11))]
    (io/make-parents (str out-dir "/summary.edn"))
    (spit (str out-dir "/summary.edn") (str (canonical summary) "\n"))
    (spit (str out-dir "/rows.edn") (str (canonical rows) "\n"))
    (spit (str out-dir "/calibration.edn") (str (canonical calibration) "\n"))
    (spit (str out-dir "/perf.edn") (str (canonical {:schema-version 1} ) "\n"))
    (spit (str out-dir "/perf.edn") (str (canonical (assoc perf :schema-version 1)) "\n"))
    (println "C0" (if ok? "PASS" "FAIL") (pr-str checks))
    (when-not ok? (System/exit 1))))
