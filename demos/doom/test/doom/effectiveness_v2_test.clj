(ns doom.effectiveness-v2-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.effectiveness-v2 :as v2]
            [doom.scenarios :as sc]))

(deftest arm-scenario-overrides-are-exact-and-official-files-unchanged
  (is (= ["channel-norm-a5" "critic-alpha0.01" "critic-c1"
          "critic-c1+alpha0.01" "default" "env-only"
          "explore-eps0.1" "tm-off"]
         (v2/arm-names)))
  (testing "default leaves official scenario untouched"
    (let [s0 (sc/load-scenario :health_gathering)]
      (is (= s0 (v2/arm-scenario :health_gathering "default")))
      (is (= "fnv1a32-e3db6126" (:config-hash (v2/arm-scenario :health_gathering "default"))))))
  (testing "each mechanism arm changes only its fixed opt-in values"
    (let [base (sc/load-scenario :basic)]
      (is (= 0.1 (get-in (v2/arm-scenario :basic "explore-eps0.1")
                         [:policy :epsilon])))
      (is (= 0.8 (get-in (v2/arm-scenario :basic "critic-c1")
                         [:critic :lambda])))
      (is (= 0.01 (get-in (v2/arm-scenario :basic "critic-alpha0.01")
                          [:critic :alpha])))
      (let [pair (v2/arm-scenario :basic "critic-c1+alpha0.01")]
        (is (= 0.8 (get-in pair [:critic :lambda])))
        (is (= 0.01 (get-in pair [:critic :alpha])))
        (is (= (:needs base) (:needs pair))))
      (is (true? (get-in (v2/arm-scenario :basic "channel-norm-a5")
                         [:credit :channel-normalize])))
      (is (= [0.0 1.0 0.0]
             (let [c (:credit (v2/arm-scenario :basic "env-only"))]
               [(:w-drive c) (:w-env c) (:w-feedback c)])))
      (is (= false (:tm? (v2/arm-agent-opts "tm-off" 1))))
      (is (= true (:tm? (v2/arm-agent-opts "default" 1))))
      (is (= (:needs base) (:needs (v2/arm-scenario :basic "explore-eps0.1"))))))
  (testing "threshold check matches scenario ops"
    (let [h (sc/load-scenario :health_gathering)]
      (is (true? (v2/threshold-hit? h 450.0)))
      (is (false? (v2/threshold-hit? h 449.9))))))

(deftest aggregation-and-calibration-math
  (testing "block means by 12 episodes"
    (let [rows (vec (for [i (range 24)]
                      {:episode i :block (* 12 (quot i 12))
                       :reward (if (< i 12) 1.0 3.0)}))
          bm (v2/block-means rows :block 12 24)]
      (is (= {0 1.0 12 3.0} bm))))
  (testing "bootstrap deterministic and sign-aware"
    (let [r1 (v2/paired-bootstrap [1.0 2.0 3.0 4.0 5.0])
          r2 (v2/paired-bootstrap [1.0 2.0 3.0 4.0 5.0])
          neg (v2/paired-bootstrap [-1.0 -2.0 -3.0 -4.0 -5.0])]
      (is (= r1 r2))
      (is (> (double (:lo r1)) 0.0))
      (is (< (double (:hi neg)) 0.0))))
  (testing "V calibration all states and aligned subset, outcome-independent"
    (let [rows [{:v 1.0 :g 2.0 :aligned? true}
                {:v 3.0 :g 2.0 :aligned? false}
                {:v 4.0 :g 6.0 :aligned? true}]
          st (v2/v-calibration-stats rows)]
      (is (= 3 (get-in st [:all-states :n])))
      (is (= 2 (get-in st [:aligned-current-observation :n])))
      (is (< (Math/abs (+ (/ 2.0 3.0) (double (get-in st [:all-states :bias])))) 1e-9))
      (is (> (double (get-in st [:all-states :rmse])) 0.0))
      (is (< (Math/abs (+ 1.5 (double (get-in st [:aligned-current-observation :bias])))) 1e-9)))))

(deftest adoption-gate-logic-synthetic
  (let [mk-policy (fn [m r] {:mean-reward m :reached r :n 300
                             :per-seed {1 {:mean-reward m} 2 {:mean-reward m}
                                        3 {:mean-reward m} 4 {:mean-reward m}
                                        5 {:mean-reward m}}})
        long {:basic {:agent (mk-policy 10.0 250)
                      :linear-q (mk-policy 0.0 50)
                      :scripted (mk-policy 50.0 290)
                      :random (mk-policy -100.0 20)}
              :health_gathering {:agent (mk-policy 500.0 200)
                                 :linear-q (mk-policy 520.0 180)
                                 :scripted (mk-policy 450.0 100)
                                 :random (mk-policy 370.0 35)}
              :defend_the_center {:agent (mk-policy 3.0 200)
                                  :linear-q (mk-policy 3.0 200)
                                  :scripted (mk-policy 1.0 95)
                                  :random (mk-policy 0.5 65)}}
        arms-sum
        {"default" {:basic (mk-policy 10.0 250)
                    :health_gathering (mk-policy 500.0 200)
                    :defend_the_center (mk-policy 3.0 200)}
         "good" {:basic (mk-policy 10.0 250)
                 :health_gathering (mk-policy 560.0 240)
                 :defend_the_center (mk-policy 3.0 200)}
         "bad-basic" {:basic (mk-policy 1.0 240)
                      :health_gathering (mk-policy 560.0 240)
                      :defend_the_center (mk-policy 3.0 200)}
         "bad-health" {:basic (mk-policy 10.0 250)
                       :health_gathering (mk-policy 510.0 200)
                       :defend_the_center (mk-policy 3.0 200)}}
        ad (v2/adoption long arms-sum {})]
    (is (= :linear-q (get-in ad [:strongest-baseline :health-policy])))
    (is (true? (get-in ad [:arms "good" :adopt?])))
    (is (false? (get-in ad [:arms "bad-basic" :adopt?])))
    (is (false? (get-in ad [:arms "bad-health" :adopt?])))
    (is (= ["good"] (:adopted-arms ad)))))
