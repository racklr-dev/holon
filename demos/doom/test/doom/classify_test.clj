(ns doom.classify-test
  (:require [clojure.set :as set]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [doom.classify :as c]
            [doom.scenarios :as sc]
            [doom.test-util :as tu]))

(deftest entity-classification-table
  (is (= :enemy (:category (c/entity-info "Cacodemon" {}))))
  (is (= 0.9 (:danger (c/entity-info "Cacodemon" {}))))
  (is (= :enemy (:category (c/entity-info "Imp" {}))))
  (is (= :health (:category (c/entity-info "Medikit" {}))))
  (is (= 25.0 (:value (c/entity-info "Medikit" {}))))
  (is (= :armor (:category (c/entity-info "GreenArmor" {}))))
  (is (= :ammo (:category (c/entity-info "Clip" {}))))
  (is (= :weapon (:category (c/entity-info "Shotgun" {}))))
  (is (= :projectile (:category (c/entity-info "Fireball" {}))))
  (is (= :effect (:category (c/entity-info "BulletPuff" {}))))
  (is (= :self (:category (c/entity-info "DoomPlayer" {}))))
  (testing "pattern fallback for unseen labels"
    (is (= :self (:category (c/entity-info "SomePlayer" {}))))
    (is (= :effect (:category (c/entity-info "BloodSplat" {}))))
    (is (= :health (:category (c/entity-info "MegaHealth" {}))))
    (is (= :ammo (:category (c/entity-info "ClipBox2" {}))))
    (is (= :enemy (:category (c/entity-info "ZombieMan2" {}))))
    (is (= :other (:category (c/entity-info "Torch" {})))))
  (testing "scenario table overrides"
    (is (= :enemy (:category (c/entity-info "CustomThing"
                                            {:entity-table {"CustomThing" {:category :enemy :danger 0.4}}}))))))

(deftest item-sdr-codes-overlap-by-similarity
  (let [a (c/item-code :enemy :left :near)
        b (c/item-code :enemy :center :near)
        c2 (c/item-code :health :left :far)
        sa (set a) sb (set b) sc (set c2)]
    (is (= 12 (count a)) "4 class + 4 sector + 4 distance bits")
    (is (every? #(<= 0 % 255) a))
    (is (= (vec (sort (distinct a))) (vec a)))
    (is (= 8 (count (set/intersection sa sb)))
        "same enemy class and near distance share 8 bits across sectors")
    (is (< (count (set/intersection sa sb)) (count sa)))
    (is (= 4 (count (set/intersection sa sc)))
        "same sector shares only the sector bits")
    (is (zero? (count (set/intersection sa
                                        (set (c/item-code :health :right :far))))))))

(deftest geometry-sector-and-distance
  (let [cfg (assoc (sc/load-scenario :basic)
                   :screen-width 320.0 :screen-height 240.0
                   :distance-thresholds [30.0 16.0])]
    (testing "bearing uses screen center when no self label is rendered"
      (let [proj (c/project-state
                  {:labels [{:name "Cacodemon" :x 176 :y 110 :w 26 :h 32}]
                   :objects []} cfg)
            e (first (:entities proj))]
        (is (= :enemy (:category e)))
        (is (= :right (:sector e)))
        (is (= :near (:distance e)))
        (is (< (Math/abs (- (:bearing e) 0.18125)) 1e-9))))
    (testing "center band uses the configured sector threshold"
      (let [proj (c/project-state
                  {:labels [{:name "Cacodemon" :x 138 :y 110 :w 26 :h 32}]} cfg)]
        (is (= :center (:sector (first (:entities proj)))))))
    (testing "distance buckets by label size"
      (doseq [[w h dist] [[44 37 :near] [20 20 :mid] [8 8 :far]]]
        (let [proj (c/project-state
                    {:labels [{:name "Medikit" :x 10 :y 10 :w w :h h}]} cfg)]
          (is (= dist (:distance (first (:entities proj))))))))))

(deftest nearest-health-and-ammo-by-distance-then-bearing
  (let [cfg (assoc (sc/load-scenario :basic)
                   :screen-width 160.0 :screen-height 120.0
                   :distance-thresholds [15.0 8.0])
        lbl (fn [name x y w h] {:name name :x x :y y :w w :h h})
        raw {:labels [(lbl "Medikit" 100 10 6 6)       ; far, bearing +0.3
                      (lbl "Stimpack" 30 50 20 20)     ; near, bearing -0.5
                      (lbl "Clip" 130 10 6 6)          ; far, bearing +0.7
                      (lbl "Shell" 105 70 20 20)]      ; near, bearing +0.4375
             :objects []}
        proj (c/project-state raw cfg)
        nh (:nearest-health proj)
        na (:nearest-ammo proj)]
    (is (= "Stimpack" (:name nh)))
    (is (= :health (:category nh)))
    (is (= :near (:distance nh)))
    (is (< (Math/abs (- (double (:bearing nh)) -0.5)) 1e-9))
    (is (= "Shell" (:name na)))
    (is (= :ammo (:category na)))
    (is (= :near (:distance na)))
    (is (< (Math/abs (- (double (:bearing na)) 0.4375)) 1e-9))
    (testing "same distance bucket breaks ties by absolute bearing"
      (let [raw2 {:labels [(lbl "Medikit" 130 10 20 20)   ; near, bearing +0.75
                           (lbl "Medikit" 10 50 20 20)    ; near, bearing -0.75
                           (lbl "ClipBox" 130 90 20 20)   ; near, bearing +0.75
                           (lbl "Shell" 10 90 20 20)]     ; near, bearing -0.75
                   :objects []}
            nh2 (:nearest-health (c/project-state raw2 cfg))
            na2 (:nearest-ammo (c/project-state raw2 cfg))]
        (is (= "Medikit" (:name nh2)))
        (is (< (Math/abs (- (double (:bearing nh2)) 0.75)) 1e-9)
            "closer to center (abs 0.75) wins the tie (stable by label order)")
        (is (= "ClipBox" (:name na2)))
        (is (< (Math/abs (- (double (:bearing na2)) 0.75)) 1e-9))
        (is (= :ammo (:category na2))
            "health entities are not ammo candidates")))
    (testing "enemy ordering uses the same distance-then-abs-bearing helper"
      (let [raw3 {:labels [(lbl "Imp" 130 10 20 20)    ; near, +0.75
                           (lbl "Demon" 40 80 20 20)] ; near, -0.375
                   :objects []}
            ne (:nearest-enemy (c/project-state raw3 cfg))]
        (is (= "Demon" (:name ne)))
        (is (< (Math/abs (- (double (:bearing ne)) -0.375)) 1e-9))))))

(deftest recorded-basic-states
  (let [states (tu/fixture-states "basic_states.jsonl")
        cfg (sc/load-scenario :basic)
        obs (mapv #(c/observe % cfg) states)
        last-obs (last obs)]
    (is (= 6 (count states)))
    (testing "reset state classification"
      (let [o (first obs)]
        (is (= #{:episode-start} (:events o)))
        (is (= #{:enemy-right-near} (set (keys (:items o)))))
        (is (= :enemy (:category (get-in o [:items :enemy-right-near]))))
        (is (= :right (get-in o [:items :enemy-right-near :sector])))
        (is (= :near (get-in o [:items :enemy-right-near :distance])))
        (is (= 50.0 (get-in o [:scalars :ammo])))
        (is (= 1.0 (get-in o [:scalars :ammo-frac])))
        (is (= 1 (get-in o [:scalars :threat])))
        (is (= :combat (:phase o)))
        (is (= 1.0 (get-in o [:need-values :threat])))
        (is (< (Math/abs (- (get-in o [:targets :enemy-bearing]) 0.18125)) 1e-9))))
    (testing "kill event and threat drive drop on the recorded kill state"
      (let [prev (c/record-observation (nth obs 4))
            o5 (c/observe (nth states 5) cfg prev)]
        (is (contains? (:events o5) :kill))
        (is (contains? (:events o5) :hit))
        (is (contains? (:events o5) :damage-dealt))
        (is (zero? (get-in o5 [:scalars :threat])))
        (is (zero? (get-in o5 [:need-values :threat])))
        (is (zero? (get-in o5 [:need-values :aim])))
        (is (= :explore (:phase o5)))))
    (testing "terminal carried labels never fabricate a new sighting after a kill"
      (let [o5 (c/observe (nth states 5) cfg (c/record-observation (nth obs 4)))
            o5b (c/observe (nth states 5) cfg (c/record-observation o5))]
        (is (not (contains? (:events o5b) :enemy-sighted)))
        (is (zero? (get-in o5b [:scalars :threat])))))))

(deftest recorded-defend-states
  (let [states (tu/fixture-states "defend_states.jsonl")
        cfg (sc/load-scenario :defend_the_center)
        obs (mapv #(c/observe % cfg) states)]
    (testing "multiple enemy objects and labels classify"
      (let [o0 (first obs)]
        (is (= 26.0 (get-in o0 [:scalars :ammo])))
        (is (= 100.0 (get-in o0 [:scalars :health])))
        (is (= 5 (get-in o0 [:scalars :threat])) "2 Demons + 3 MarineChainsawVzd objects")
        (is (= :combat (:phase o0)))
        (is (contains? (:items o0) :enemy-center-far))))
    (testing "kill delta and fresh label drop do not double subtract threat"
      (let [o2 (nth obs 2)
            o3 (c/observe (nth states 3) cfg (c/record-observation o2))]
        (is (contains? (:events o3) :kill))
        (is (contains? (:events o3) :hit))
        (is (= 4 (get-in o3 [:scalars :threat])))))
    (testing "later visible Demon uses geometry and object count"
      (let [o6 (nth obs 6)]
        (is (contains? (:items o6) :enemy-left-mid))
        (is (= 4 (get-in o6 [:scalars :threat])))))))

(deftest recorded-health-states
  (let [states (tu/fixture-states "health_states.jsonl")
        cfg (sc/load-scenario :health_gathering)
        o0 (c/observe (first states) cfg)]
    (is (= 92.0 (get-in o0 [:scalars :health])))
    (is (= 0 (get-in o0 [:scalars :threat])))
    (is (= 0.0 (get-in o0 [:need-values :aim])))
    (is (= :explore (:phase o0)))
    (is (every? #(= :health (:category %)) (vals (:items o0))))
    (is (some #(str/starts-with? (name %) "health-") (keys (:items o0))))
    (is (= 0 (count (filter #(= :enemy (:category %)) (vals (:items o0))))))))

(deftest event-deltas-and-needs
  (let [cfg (sc/load-scenario :defend_the_center)
        base (c/observe (first (tu/fixture-states "defend_states.jsonl")) cfg)
        prev (c/record-observation base)
        scal (get base :scalars)
        mk (fn [scalars] {:scalars scalars :need-values {} :phase :explore :targets {}})]
    (testing "damage, pickup, shot and ammo pickup deltas"
      (is (contains? (c/detect-events (mk (assoc scal :health 100.0))
                                      (mk (assoc scal :health 80.0)))
                     :damage-taken))
      (is (contains? (c/detect-events (mk (assoc scal :health 60.0))
                                      (mk (assoc scal :health 85.0)))
                     :health-pickup))
      (is (contains? (c/detect-events (mk (assoc scal :ammo 20.0))
                                      (mk (assoc scal :ammo 19.0)))
                     :shot))
      (is (contains? (c/detect-events (mk (assoc scal :ammo 20.0))
                                      (mk (assoc scal :ammo 30.0)))
                     :ammo-pickup)))
    (testing "threat sighting/loss and death events"
      (is (contains? (c/detect-events (mk (assoc scal :threat 1))
                                      (mk (assoc scal :threat 2)))
                     :enemy-sighted))
      (is (contains? (c/detect-events (mk (assoc scal :threat 2))
                                      (mk (assoc scal :threat 1)))
                     :enemy-lost))
      (is (contains? (c/detect-events prev
                                      (assoc (mk scal) :done-reason :death))
                     :death)))
    (testing "phase thresholds"
      (is (= :retreat (c/phase-for {:health 20.0 :threat 0})))
      (is (= :combat (c/phase-for {:health 90.0 :threat 2})))
      (is (= :explore (c/phase-for {:health 90.0 :threat 0}))))))
