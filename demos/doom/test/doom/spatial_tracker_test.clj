(ns doom.spatial-tracker-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.spatial-tracker :as st]
            [holon.spatial :as spatial]))

(defn- approx? [a b] (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest heading-integration-and-calibration
  (testing "heading integrator uses measured turn rate and tics"
    (let [tr (st/make-tracker {:turn-rate 1.23})
          tr1 (st/integrate-heading tr :right 4)
          tr2 (st/integrate-heading tr1 :left 4)
          tr3 (st/integrate-heading tr2 :still 4)]
      (is (approx? 0.0 (double (:yaw-deg tr))))
      (is (approx? (* 1.23 4.0) (double (:yaw-deg tr1))))
      (is (approx? 0.0 (double (:yaw-deg tr2))))
      (is (approx? 0.0 (double (:yaw-deg tr3))))))
  (testing "egocentric-only tracker does not integrate heading"
    (let [tr (st/make-tracker {:turn-rate 1.23 :heading-integration? false})
          tr1 (st/integrate-heading tr :right 4)]
      (is (approx? 0.0 (double (:yaw-deg tr1))))))
  (testing "turn-rate calibration protocol: median |delta bearing|/tics, n reported"
    (let [obs [{:turn :left :delta-bearing-deg -4.8 :tics 4}
               {:turn :left :delta-bearing-deg -5.2 :tics 4}
               {:turn :left :delta-bearing-deg -5.0 :tics 4}
               {:turn :right :delta-bearing-deg 4.9 :tics 4}
               {:turn :right :delta-bearing-deg 5.1 :tics 4}
               {:turn :right :delta-bearing-deg 5.0 :tics 4}]
          r (st/turn-rate-from-observations obs)]
      (is (true? (:ok r)))
      (is (= 6 (:n r)))
      (is (approx? 1.25 (double (:turn-rate r))))
      (is (approx? 1.25 (double (:left-median r))))
      (is (approx? 1.25 (double (:right-median r))))
      (is (number? (:iqr r))))
    (testing "insufficient valid observations reported, no prior substitution"
      (let [r (st/turn-rate-from-observations
               [{:turn :left :delta-bearing-deg -5.0 :tics 4}])]
        (is (false? (:ok r)))
        (is (= 1 (:n r)))
        (is (nil? (:turn-rate r)))))))

(deftest coordinate-addressing-and-allocentric-detections
  (testing "fixed Doom scale maps res22/23 cells to ~1-2 m and address projection is deterministic"
    (let [lon-lat (st/metres->lon-lat 2.0 2.0)
          cell (spatial/lon-lat->cell lon-lat st/map-resolution)
          [lon lat] (st/metres->lon-lat 5.0 0.0)]
      (is (= st/map-resolution 23))
      (is (= st/deg-per-metre 5.0e-6))
      (is (approx? 0.000025 lon))
      (is (approx? 0.0 lat))
      (is (integer? cell))
      (is (= cell (spatial/lon-lat->cell (st/metres->lon-lat 2.0 2.0)
                                         st/map-resolution)))))
  (testing "detection conversion uses heading, 45deg half-FOV, fixed bucket distances"
    (let [tr (st/make-tracker {:turn-rate 1.25})
          tr (st/integrate-heading tr :right 4) ; yaw 5 deg
          det {:class :enemy :bearing 0.0 :distance :near}
          alloc (st/detection->allocentric tr det)
          expected-angle (Math/toRadians 5.0)
          expected-x (* 2.0 (Math/sin expected-angle))
          expected-y (* 2.0 (Math/cos expected-angle))]
      (is (approx? expected-x (double (:x alloc))))
      (is (approx? expected-y (double (:y alloc))))
      (is (= :enemy (:class alloc)))
      (is (integer? (:address alloc)))
      (is (= (:address alloc)
             (spatial/lon-lat->cell
              (st/metres->lon-lat (:x alloc) (:y alloc))
              st/map-resolution)))
      (let [left (st/detection->allocentric
                  (st/make-tracker {:turn-rate 0.0})
                  {:class :enemy :bearing -1.0 :distance :far})]
        (is (< (double (:x left)) 0.0) "left bearing -> negative east x")
        (is (approx? (* 9.0 (Math/sqrt 0.5)) (double (:y left))))))))

(deftest track-association-occlusion-decay-and-bounds
  (let [tr0 (st/make-tracker {:turn-rate 1.25})
        d1 {:class :enemy :bearing 0.0 :distance :near}
        tr1 (st/track-step tr0 {:turn :still :tics 4} [d1]) ; id1 at (0,2)
        id1 (:id (first (:tracks tr1)))
        tr2 (st/track-step tr1 {:turn :still :tics 4}
                           [{:class :enemy :bearing 0.0 :distance :near}])
        id2 (:id (first (:tracks tr2)))]
    (testing "nearest-position association keeps same identity"
      (is (= 1 (count (:tracks tr1))))
      (is (= id1 id2))
      (is (>= (double (:confidence (first (:tracks tr2)))) 1.0)))
    (testing "occlusion decays confidence and track survives briefly, then drops"
      (let [tr3 (st/track-step tr2 {:turn :still :tics 4} [])
            c3 (double (:confidence (first (:tracks tr3))))
            tr-many (reduce (fn [tr _]
                              (st/track-step tr {:turn :still :tics 4} []))
                            tr2 (range 30))]
        (is (< c3 1.0))
        (is (approx? (* 0.85 1.0) c3))
        (is (empty? (:tracks tr-many)) "unseen track decays/drops")
        ;; reappearance after mild occlusion re-associates same id
        (let [tr-short (st/track-step tr2 {:turn :still :tics 4} [])
              tr-back (st/track-step tr-short {:turn :still :tics 4}
                                     [{:class :enemy :bearing 0.0 :distance :near}])]
          (is (= id1 (:id (first (:tracks tr-back))))))))
    (testing "far detection creates new track, bounded list size 8, shuffle control"
      (let [tr-far (st/track-step tr2 {:turn :still :tics 4}
                                  [{:class :enemy :bearing 0.8 :distance :far}])
            many (reduce (fn [tr i]
                           (st/track-step tr {:turn :still :tics 4}
                                          (for [_ (range 3)]
                                            {:class :enemy
                                             :bearing (mod (* i 0.3) 1.0)
                                             :distance :far})))
                         tr0 (range 20))]
        (is (= 2 (count (:tracks tr-far))))
        (is (<= (count (:tracks many)) st/max-tracks-per-class))
        (is (every? #(<= 0.0 (double (:confidence %)) 1.0) (:tracks many)))))))

(deftest tracker-where-block-offsets-and-shuffled-control
  (let [tr0 (st/make-tracker {:turn-rate 1.25})
        tr (-> tr0
               (st/integrate-heading :right 4) ; yaw 5 deg -> sector 0
               (st/track-step {:turn :still :tics 4}
                              [{:class :enemy :bearing 0.0 :distance :near}
                               {:class :enemy :bearing 1.0 :distance :near}
                               {:class :health :bearing -0.5 :distance :mid}]))
        wb (st/where-block tr)
        wb-shuf (st/where-block tr {:shuffled-cells? true :seed 20261219})
        base (long-array [0 2 5 255 626])
        ext (st/append-where-block base tr)
        ext-eg (st/append-where-block base (assoc tr :heading-integration? false))]
    (testing "where-block width 200: 8 heading bits + 3 classes x 64 coarse bins"
      (is (= 200 (:width wb)))
      (is (= 200 st/where-width))
      (is (some #(<= 0 (long (first %)) 7) (:support wb))
          (str "heading sector bit present: " (:support wb)))
      (is (every? (fn [[idx _]] (<= 0 (long idx) 199)) (:support wb)))
      (is (pos? (:support-size wb))))
    (testing "offsets [627, 827), base/token bits unchanged"
      (let [v (vec ext)]
        (is (= (vec base) (subvec v 0 (count base))))
        (is (every? #(<= 627 % 826) (subvec v (count base))))
        (is (= (sort (distinct (concat (vec base)
                                       (map #(+ 627 %) (st/where-bits tr)))))
               v))))
    (testing "shuffled tracker positions control deterministic and differs"
      (is (= wb-shuf (st/where-block tr {:shuffled-cells? true :seed 20261219})))
      (is (not= (:support wb) (:support wb-shuf))))
    (testing "egocentric-only differs once heading changes; off path identical"
      (is (not= (vec (st/where-bits tr))
                (vec (st/where-bits (assoc tr :yaw-deg 200.0)))))
      (is (= (vec base) (vec (st/append-where-block base nil))))
      (is (= 627 st/d2-base-width))
      (is (= 827 (+ st/d2-base-width st/where-width))))))
