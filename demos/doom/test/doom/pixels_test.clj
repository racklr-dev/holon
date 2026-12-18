(ns doom.pixels-test
  (:require [clojure.set :as set]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [doom.classify :as classify]
            [doom.pixels :as pixels]
            [doom.scenarios :as sc]
            [doom.test-util :as tu]))

(defn- frame [f]
  (vec (for [r (range pixels/rows) c (range pixels/cols)]
         (f r c))))

(deftest tile-code-layout
  (let [c1 (pixels/tile-code :bright 0)
        c2 (pixels/tile-code :bright 1)
        c3 (pixels/tile-code :motion 0)]
    (is (= 8 (count c1)))
    (is (every? #(<= 0 % 255) c1))
    (is (= (vec (sort (distinct c1))) (vec c1)))
    (is (= 4 (count (set/intersection (set c1) (set c2))))
        "same class different position shares the class bits")
    (is (= 4 (count (set/intersection (set c1) (set c3))))
        "same position different class shares the position bits")
    (is (zero? (count (set/intersection (set c2) (set c3)))))))

(deftest tile-saliency-and-classes
  (let [dark (frame (fn [r c] 40.0))
        bright (assoc dark (+ (* 2 pixels/cols) 3) 130.0)
        classified (pixels/classify-tiles bright nil {:health 100 :ammo-frac 1.0 :threat 0})
        tile-center (nth classified (+ (* 2 pixels/cols) 3))]
    (testing "bright outlier is classified bright and salient"
      (is (contains? (:classes tile-center) :bright))
      (is (> (:contrast tile-center) 50.0)))
    (testing "attended top-k picks the bright outlier first"
      (let [top (pixels/attended classified 3)]
        (is (= 3 (count top)))
        (is (= (:index tile-center) (:index (first top))))))
    (testing "motion between frames is classified :motion"
      (let [prev (frame (fn [r c] 60.0))
            cur (assoc prev 10 140.0)
            cls (pixels/classify-tiles cur prev {:health 100 :ammo-frac 1.0 :threat 0})
            t (nth cls 10)]
        (is (contains? (:classes t) :motion))
        (is (> (:motion t) 50.0))))
    (testing "edges around a strong step classify :edge"
      (let [stepframe (frame (fn [r c] (if (< c 4) 30.0 120.0)))
            cls (pixels/classify-tiles stepframe nil {:health 100 :ammo-frac 1.0 :threat 0})
            edge-tile (nth cls (+ (* 3 pixels/cols) 3))]
        (is (> (:edge edge-tile) 20.0))
        (is (contains? (:classes edge-tile) :edge))))
    (testing "goal weighting raises bright-tile priority when health is low"
      (let [normal (pixels/classify-tiles bright nil {:health 100 :ammo-frac 1.0 :threat 0})
            low (pixels/classify-tiles bright nil {:health 40 :ammo-frac 1.0 :threat 0})
            idx (+ (* 2 pixels/cols) 3)]
        (is (> (:priority (nth low idx)) (:priority (nth normal idx))))))))

(deftest pixel-items-and-observation
  (let [states (tu/fixture-states "pixels_states.jsonl")
        cfg (sc/load-scenario :basic_pixels)
        o0 (classify/observe (first states) cfg)
        o1 (classify/observe (second states) cfg (classify/record-observation o0))]
    (is (= 48 (count (get-in o0 [:tiles]))))
    (is (<= 1 (count (:items o0)) (:pixel-attended cfg)))
    (is (every? #(str/starts-with? (name %) "tile-") (keys (:items o0))))
    (is (every? #(= :tile (:category %)) (vals (:items o0))))
    (is (every? #(= 8 (count (:code %))) (vals (:items o0))))
    (is (= 1 (get-in o0 [:scalars :threat])))
    (is (= :combat (:phase o0)))
    (is (= :episode-start (first (:events o0))))
    (is (map? (:items o1)))
    (is (seq (:items o1)))
    (testing "pixel mode uses no label items"
      (is (not-any? #(str/starts-with? (name %) "enemy-") (keys (:items o0)))))))

(deftest label-overlap-metrics
  (testing "label bbox centers map to tile indices"
    (is (= 0 (pixels/label-tile {:x 0 :y 0 :w 10 :h 10} 320 240)))
    (is (= (+ (* 5 pixels/cols) 7) (pixels/label-tile {:x 305 :y 230 :w 20 :h 20} 320 240))))
  (testing "precision/recall/chance over attended vs labeled tiles"
    (let [m (pixels/overlap-metrics [1 2 3] [2 3 4])]
      (is (= 2 (:hits m)))
      (is (< (Math/abs (- (:precision m) (/ 2.0 3.0))) 1e-9))
      (is (< (Math/abs (- (:recall m) (/ 2.0 3.0))) 1e-9))
      (is (< (Math/abs (- (:chance-hits m) (/ 9.0 pixels/tile-count))) 1e-9)))))
