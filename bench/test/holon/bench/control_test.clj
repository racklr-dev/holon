(ns holon.bench.control-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.bench.control :as bench]
            [holon.canonical :as canon]))

(deftest control-benchmark-deterministic-and-complete
  (let [s1 (bench/run-all)
        s2 (bench/run-all)]
    (is (= s1 s2) "control benchmark is deterministic")
    (is (= 1 (:schema-version s1)))
    (is (= :control-channel (:benchmark s1)))
    (is (= #{:sticky-trap :wide-navigation :delayed-cue}
           (set (keys (:scenarios s1)))))
    (doseq [kind [:sticky-trap :wide-navigation :delayed-cue]
            arm bench/arms]
      (let [m (get-in s1 [:scenarios kind :arms arm])]
        (is (map? m) (str kind " " arm))
        (is (<= 0.0 (double (:mean-score m)) 1.0))
        (is (<= 0.0 (double (:success-rate m)) 1.0))
        (is (= (count bench/seeds) (count (:per-seed m))))))
    (testing "canonical summary round-trips"
      (is (= s1 (edn/read-string (canon/canonical-edn s1)))))))

(deftest sticky-trap-wide-navigation-delayed-cue-and-ablations
  (let [s (bench/run-all)
        trap (get-in s [:scenarios :sticky-trap])
        wide (get-in s [:scenarios :wide-navigation])
        cue (get-in s [:scenarios :delayed-cue])]
    (testing "6-step sticky trap beyond horizon requires goal projection"
      (let [new (get-in trap [:arms :new-inference])
            cfg (get-in trap [:config])]
        (is (= 1.0 (double (:success-rate new))))
        (is (<= 6.0 (double (:mean-steps new)) 10.0))
        (is (> (long (:target cfg)) (long (:horizon cfg)))
            "target lies beyond EFE horizon")
        (is (some? (:sticky cfg))))
      (doseq [arm [:legacy-efe :current-hierarchy :shuffled-G :clamped-Pi]]
        (let [c (get-in trap [:contrasts arm])]
          (is (> (double (:lo c)) 0.0)
              (str "new inference beats " arm " in sticky trap"))
          (is (zero? (double (get-in trap [:arms arm :success-rate])))))))
    (testing "wide multi-room navigation with basin diameter > horizon"
      (let [new (get-in wide [:arms :new-inference])
            cfg (get-in wide [:config])]
        (is (= 1.0 (double (:success-rate new))))
        (is (= 9.0 (double (:mean-steps new))))
        (is (> (dec (long (:states cfg))) (long (:horizon cfg))))
        (is (>= (dec (long (:states cfg))) (long (:diffusion-steps cfg)))))
      (doseq [arm [:legacy-efe :current-hierarchy :shuffled-G :clamped-Pi]]
        (is (> (double (get-in wide [:contrasts arm :lo])) 0.0)))
      (is (> (double (get-in wide [:contrasts :random-exploration :lo])) 0.0)
          "new control reaches goal faster than random exploration"))
    (testing "delayed-cue tracks cued target beyond horizon"
      (let [new (get-in cue [:arms :new-inference])]
        (is (= 1.0 (double (:success-rate new))))
        (is (= [3 4] (get-in cue [:config :targets])))
        (is (= #{3 4} (set (map :target (:per-seed new))))))
      (doseq [arm [:legacy-efe :current-hierarchy :shuffled-G :clamped-Pi]]
        (is (> (double (get-in cue [:contrasts arm :lo])) 0.0)))
      (is (> (double (get-in cue [:contrasts :random-exploration :lo])) 0.0)))
    (testing "paired bootstrap contrasts carry mean/lo/hi"
      (doseq [kind [:sticky-trap :wide-navigation :delayed-cue]
              arm [:legacy-efe :random-exploration]
              :let [c (get-in s [:scenarios kind :contrasts arm])]]
        (is (<= (double (:lo c)) (double (:mean c)) (double (:hi c))))
        (is (= bench/seeds
               (mapv :seed (get-in s [:scenarios kind :arms :new-inference :per-seed]))))))))

(deftest write-control-summary-roundtrip
  (let [dir (str "target/control-test-" (System/nanoTime))
        summary (bench/run-all)]
    (bench/run-and-write! dir summary)
    (let [text (slurp (str dir "/summary.edn"))]
      (is (= text (str (canon/canonical-edn summary) "\n")))
      (is (= summary (edn/read-string text))))))
