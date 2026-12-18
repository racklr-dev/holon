(ns doom.scenarios-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.env :as denv]
            [doom.scenarios :as sc]))

(deftest basic-scenarios-use-raw-plus-shaping-reward
  (doseq [id [:basic :basic_pixels]]
    (let [s (sc/load-scenario id)]
      (testing (str (name id) " does not drop raw reward")
        (is (not= :shaped-only (:reward-mode s)))
        (is (nil? (:reward-mode s)))))))

(deftest reward-for-includes-raw-and-event-shaping
  (let [basic (sc/load-scenario :basic)
        pix (sc/load-scenario :basic_pixels)
        health (sc/load-scenario :health_gathering)]
    (doseq [c [basic pix]]
      (testing "wandering step carries the raw living cost"
        (is (= -4.0 (denv/reward-for c -4.0 #{}))))
      (testing "kill step adds raw reward and event shaping"
        (is (= 103.0 (denv/reward-for c 97.0 #{:hit :kill :damage-dealt}))))
      (testing "shaping-only remains an explicit opt-in mode"
        (is (= 6.0 (denv/reward-for (assoc c :reward-mode :shaped-only)
                                    97.0 #{:hit :kill :damage-dealt})))))
    (testing "health_gathering already used raw+shaping"
      (is (= 4.0 (denv/reward-for health 4.0 #{}))))))
