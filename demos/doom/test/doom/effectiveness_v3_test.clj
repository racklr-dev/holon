(ns doom.effectiveness-v3-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.agent :as agent]
            [doom.effectiveness-v3 :as v3]
            [doom.env :as denv]
            [doom.scenarios :as sc]
            [holon.agent.loop :as loop]))

(deftest v3-arm-scenarios-are-copies-with-fixed-values-and-official-hashes-unchanged
  (is (= ["eps-0.1-eta-0.01" "joint-action-group"
          "policy-eta-0.01" "policy-tau-0.5"]
         (v3/arm-names)))
  (let [official (sc/load-scenario :defend_the_center)]
    (is (= "fnv1a32-42f1f773" (:config-hash official)))
    (is (= official (v3/arm-scenario :defend_the_center "default")))
    (is (= 0.01 (get-in (v3/arm-scenario :defend_the_center "policy-eta-0.01")
                        [:policy :eta])))
    (is (= 0.5 (get-in (v3/arm-scenario :defend_the_center "policy-tau-0.5")
                       [:policy :tau])))
    (let [combo (v3/arm-scenario :defend_the_center "eps-0.1-eta-0.01")]
      (is (= 0.1 (get-in combo [:policy :epsilon])))
      (is (= 0.01 (get-in combo [:policy :eta])))
      (is (= (:needs official) (:needs combo)))
      (is (= (:threshold official) (:threshold combo))))
    (testing "official files/scenarios untouched"
      (is (= "fnv1a32-42f1f773" (:config-hash (sc/load-scenario :defend_the_center))))
      (is (= :turn (:id (first (:action-groups official)))))))
  (testing "joint action group is one 6-way product group in official order"
    (let [d (v3/arm-scenario :defend_the_center "joint-action-group")
          h (v3/arm-scenario :health_gathering "joint-action-group")
          gd (first (:action-groups d))
          gh (first (:action-groups h))]
      (is (= 1 (count (:action-groups d))))
      (is (= :compound (:id gd)))
      (is (= [:turn :fire] (:components gd)))
      (is (= 6 (count (:actions gd))))
      (is (= [[:left :off] [:left :on] [:still :off] [:still :on]
              [:right :off] [:right :on]]
             (vec (:actions gd))))
      (is (= [:turn :move] (:components gh)))
      (is (= [[:left :still] [:left :forward] [:still :still]
              [:still :forward] [:right :still] [:right :forward]]
             (vec (:actions gh)))))))

(deftest joint-action-group-shares-credit-through-single-policy-group
  (let [scenario (v3/arm-scenario :basic "joint-action-group")
        env (denv/toy-env scenario)
        {:keys [agent]} (agent/make-agent env scenario
                                         {:seed 3 :attention? false :tm? false})
        [agent1 info] (loop/step! agent true)
        pol (:policy agent1)]
    (is (= 1 (count (:groups pol))) "one compound policy group")
    (is (= 6 (:actions (first (:groups pol)))))
    (is (= 1 (count (:actions info))))
    (is (contains? (:group-stats info) :compound))
    (is (not (contains? (:group-stats info) :turn)))
    (let [amap (get-in info [:env-info :actions-map])]
      (is (contains? amap :turn))
      (is (contains? amap :fire)))))

(deftest v3-adoption-rule-branches-and-floors-synthetic
  (let [mk (fn [m r] {:mean-reward m :reached r :n 300
                      :per-seed (into {} (for [s [1 2 3 4 5]]
                                           [s {:mean-reward m :reached (/ r 5)}]))})
        v2sum {:long {:summary
                      {:basic {:scripted (mk 57.0 287) :linear-q (mk -72 164) :random (mk -142 108)}
                       :health_gathering {:linear-q (mk 516 194) :scripted (mk 457 105) :random (mk 396 67)}
                       :defend_the_center {:linear-q (mk 5.873 251) :scripted (mk 0.977 79) :random (mk 0.58 52)}}}}
        arms {"floor-pass-noni" {:basic (mk 50.0 260)
                                 :health_gathering (mk 516.0 180)
                                 :defend_the_center (mk 5.9 260)}
              "superior-no-floors" {:basic (mk 100.0 290)
                                    :health_gathering (mk 520.0 170)
                                    :defend_the_center (mk 5.9 260)}
              "floor-fail-no-sup" {:basic (mk 50.0 250)
                                   :health_gathering (mk 480.0 170)
                                   :defend_the_center (mk 5.9 260)}
              "regress-and-sup" {:basic (mk 100.0 290)
                                 :health_gathering (mk 450.0 100)
                                 :defend_the_center (mk 1.0 60)}}
        res (v3/v3-adoption arms v2sum)]
    (is (true? (get-in res [:arms "floor-pass-noni" :branch-a?])))
    (is (true? (get-in res [:arms "floor-pass-noni" :adopt?])))
    (testing "branch B superiority with no regression, floors reported not required"
      (is (false? (get-in res [:arms "superior-no-floors" :floors-met?])))
      (is (true? (get-in res [:arms "superior-no-floors" :branch-b?])))
      (is (true? (get-in res [:arms "superior-no-floors" :adopt?]))))
    (testing "no floor and no superiority -> not adopted"
      (is (false? (get-in res [:arms "floor-fail-no-sup" :adopt?]))))
    (testing "superiority on one but regression on another -> not adopted"
      (is (false? (get-in res [:arms "regress-and-sup" :non-inferior-all?])))
      (is (false? (get-in res [:arms "regress-and-sup" :adopt?]))))
    (testing "selection tie rule picks passing arm"
      (is (some? (:adopted-arm res))))))
