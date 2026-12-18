(ns bnm-ab.lattice-adapter-test
  "Concrete bnm adapter checks: bnm.geo kind mapping, explicit :kind
  annotation, wrapper pooling/restructure and bnm share defaults."
  (:require [bnm-ab.lattice-adapter :as la]
            [bnm-ab.live :as live]
            [bnm.model :as bnm]
            [clojure.test :as t :refer [deftest is testing]]
            [clojure.java.io :as io]
            [holon.lattice.model :as lat]
            [holon.lattice.track :as tr]
            [holon.store :as store]))

(deftest bnm-geo-kind-mapping
  (doseq [[id kind] [["world" :world]
                     ["r/asia" :region]
                     ["s/western-asia" :subregion]
                     ["USA|FRA" :dyad]
                     ["USA:GOV|USA:OPP" :pair]
                     ["USA:*" :rest]
                     ["USA:GOV" :actor]
                     ["USA.12" :province]
                     ["USA" :country]]]
    (is (= kind (la/kind-of id)) (str id " -> " (la/kind-of id)))
    (is (= kind (:kind (la/annotate-node {:id id :level 0}))))))

(deftest structure-annotation-preserves-fields-and-explicit-kind
  (let [st {:tracked {:dyads #{"USA|FRA"}}
            :nodes [{:id "USA" :level 2 :parents ["s/northern-america"]
                     :neighbors ["FRA"] :children ["USA:*"]}
                    {:id "USA|FRA" :level 0 :kind :custom :parents ["USA" "FRA"]
                     :neighbors [] :children []}]}
        a (la/annotate-structure st)]
    (is (= (:tracked st) (:tracked a)))
    (is (= :country (:kind (first (:nodes a)))))
    (is (= :custom (:kind (second (:nodes a))) ) "existing explicit :kind wins")
    (is (= ["s/northern-america"] (:parents (first (:nodes a)))))
    (is (= (first (:nodes st)) (dissoc (first (:nodes a)) :kind)))
    (is (= (second (:nodes st)) (second (:nodes a))))))

(deftest create-restructure-pooling-wrappers
  (is (= (:share bnm/defaults) la/bnm-share))
  (is (= 6 (:channels la/default-config)))
  (let [s0 {:nodes [{:id "USA" :level 2 :neighbors ["FRA"]}
                    {:id "FRA" :level 2 :neighbors ["USA"]}]}
        m0 (la/create-holon s0 {})
        obs (fn [t]
              {"USA" (double-array (for [c (range 6)] (+ 0.5 (double (mod (+ t c) 3)))))
               "FRA" (double-array (for [c (range 6)] (+ 0.2 (double (mod (+ t c 2) 2)))))})
        m (reduce (fn [mm t] (lat/observe! mm t (obs t))) m0 (range 30))
        pool (la/learn-pool m)]
    (is (= :country (:kind (lat/node m "USA"))))
    (is (= :country (:kind (lat/node m "FRA"))))
    (is (contains? (:mu pool) :country))
    (is (contains? (:shares pool) [:country :neighbor]))
    (is (= (:mu pool) (:mu (la/learn-pool m))))
    (is (= (set (keys (:shares pool)))
           (set (keys (:shares (la/learn-pool m))))))
    (let [s1 {:nodes [{:id "USA" :level 2 :neighbors ["FRA"]}
                      {:id "FRA" :level 2 :neighbors ["USA"]}
                      {:id "USA|FRA" :level 0 :parents ["USA" "FRA"]}]}
          m1 (la/restructure-holon m s1)
          new-node (lat/node m1 "USA|FRA")]
      (is (= :dyad (:kind new-node)))
      (is (= #{"USA" "FRA"} (set (:parents new-node))))
      (is (= [:self :parent :parent] (vec (:kinds new-node))))
      (is (every? #(< (Math/abs (- (double %) 0.8)) 1e-12) (vec (:mu-share new-node)))
          "new dyad kind falls back to hand-set mu share")
      (is (every? zero? (vec (:sa new-node))))
      (is (every? zero? (vec (:ta new-node))))
      (is (pos? (reduce + (vec (:ybar (lat/node m1 "USA")))))))))

(deftest core-kind-resolution-is-generic
  (let [plain (lat/create {:nodes [{:id "r/asia" :level 0}
                                   {:id "USA.12" :level 0}
                                   {:id "USA:GOV" :level 0}]} {:channels 1})]
    (is (every? #(= :default (:kind (lat/node plain %)))
                ["r/asia" "USA.12" "USA:GOV"])
        "core has no bnm id-pattern classification")
    (is (nil? (resolve 'holon.lattice.model/kind-of-id))))
  (let [m (lat/create {:nodes [{:id "x" :level 0}]}
                      {:channels 1 :kind-fn (fn [id] (if (= id "x") :thing :other))})]
    (is (= :thing (:kind (lat/node m "x"))))))

(deftest state-save-load-round-trip
  (let [s0 {:nodes [{:id "USA" :level 2 :kind :country}
                    {:id "USA|FRA" :level 0 :kind :dyad :parents ["USA" "FRA"]}]}
        s1 {:nodes [{:id "USA" :level 2 :kind :country}
                    {:id "USA|FRA" :level 0 :kind :dyad :parents ["USA" "FRA"]}]}
        m0 (la/create-holon s0 {:channels 6 :period-bins 2})
        m (reduce (fn [mm t]
                    (let [a (double-array (for [c (range 6)] (+ 0.2 (double (mod (+ t c) 3)))))
                          b (double-array (for [c (range 6)] (if (= c 5) (double (+ 1 (mod t 4))) 0.0)))]
                      (lat/observe! mm t {"USA" a "USA|FRA" b})))
                  m0 (range 12))
        rows [{:node "USA" :channel :violence :p-escalate 0.4 :sims 8
               :p-cal 0.35 :p-hist 0.3 :p-clim 0.2 :stratum :active
               :last 10.0 :low 5.0 :median 10.0 :high 15.0
               :bin 1 :horizon 2}]
        st0 (la/eval-state m {:calibration {:k {:pos [0.0] :n [1.0]}}
                              :spread {[:country :violence :active] {:k 1.2}}
                              :spread-mode :coverage
                              :track {:hist {"USA" [(double-array [0 0 0 0 0 4.0])]}
                                      :clim {[:country :violence :active] [1.5 2.0]}}})
        st (-> st0 (assoc :model (assoc m :bin 1))
               (tr/register rows)
               (tr/observe 2 {"USA|FRA" (doto (double-array 6) (aset 5 8.0))})
               (tr/observe 4 {"USA|FRA" (double-array 6)}))
        s (store/memory-store)
        _ (la/save-state! s st)
        back (la/load-state s)]
    (is (some? back))
    (is (= :coverage (:spread-mode back)))
    (is (= (:calibration st) (:calibration back)))
    (is (= (:spread st) (:spread back)))
    (is (= (tr/->part (:track st)) (tr/->part (:track back))))
    (is (= (mapv :id (:nodes (:model back)))
           (mapv :id (:nodes (:model st)))))
    (let [fa (lat/forecast (:model st) {:sims 16 :seed 3 :horizon 2 :samples? true})
          fb (lat/forecast (:model back) {:sims 16 :seed 3 :horizon 2 :samples? true})]
      (is (= (set (keys fa)) (set (keys fb))))
      (doseq [id (keys fa) c (range 6)]
        (is (= (vec (get-in fa [id :samples c]))
               (vec (get-in fb [id :samples c]))))))
    ;; continue after load matches continuing the original
    (let [obs (doto (double-array 6) (aset 5 3.0))
          st2 (update st :model lat/observe! 16 {"USA" obs "USA|FRA" obs})
          back2 (assoc back :model (lat/observe! (:model back) 16 {"USA" obs "USA|FRA" obs}))]
      (is (= (tr/->part (:track st2)) (tr/->part (:track back2))))
      (is (= (aget ^doubles (:lam (lat/node (:model st2) "USA")) 5)
             (aget ^doubles (:lam (lat/node (:model back2) "USA")) 5)))))
  (let [path (str (System/getProperty "java.io.tmpdir") "/holon-adapter-state-test.bin")
        _ (io/delete-file path true)]
    (try
      (let [st (la/eval-state (la/create-holon {:nodes [{:id "USA" :level 2 :kind :country}]}
                                               {:channels 6}))
            _ (la/save-state! (store/file-store path) st)
            back (la/load-state (store/file-store path))]
        (is (some? back))
        (is (= :country (:kind (lat/node (:model back) "USA")))))
      (finally (io/delete-file path true)
               (io/delete-file (str path ".part") true)))))

(defn -main [& _]
  (let [r (t/run-tests 'bnm-ab.lattice-adapter-test)]
    (System/exit (if (zero? (+ (:fail r) (:error r))) 0 1))))

(deftest run-train-stream-returns-initial-structure-info
  (let [dir (str (System/getProperty "java.io.tmpdir") "/bnm-ab-live-test-" (System/nanoTime))
        bins-dir (str dir "/data/bins")
        f (io/file bins-dir "gdelt.tsv")]
    (.mkdirs (io/file bins-dir))
    (try
      (spit f (apply str (for [b (range 0 6)
                               [a1 s1 a2 s2 adm c n]
                               [["USA" "GOV" "FRA" "GOV" "" 0 "1.0"]
                                ["USA" "GOV" "USA" "OPP" "USA.01" 5 "2.0"]]]
                           (str b "\t" a1 "\t" s1 "\t" a2 "\t" s2 "\t" adm "\t" c "\t" n "\n"))))
      (let [res (live/run-train-stream
                 {:data-dir (str dir "/data/bins") :sources ["gdelt"]
                  :from 1970 :to 1970 :every nil :bins-observed? true})]
        (is (= 1970 (:initial-year res)))
        (is (pos? (long (:initial-nodes res))))
        (is (= 6 (:bins-observed res)))
        (is (seq (:nodes (:model res)))))
      (finally
        (doseq [file (reverse (file-seq (io/file dir)))]
          (.delete ^java.io.File file))))))
