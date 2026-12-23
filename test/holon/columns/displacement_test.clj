(ns holon.columns.displacement-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.displacement :as d]
            [holon.columns.location-module :as lm]
            [holon.rng :as rng]))

(def ^:private n 16)
(def ^:private modules
  (vec (for [i (range 6)]
         (lm/make-module (merge (lm/rat-module-params 8)
                                {:scale (* 10.0 (Math/pow (Math/sqrt 2.0) i))
                                 :orientation (* 0.1 i) :anchor-input-size 1
                                 :seed i})))))

(defn- random-position [seed]
  (let [r (rng/make-rng seed)] (vec (repeatedly 6 #(rng/next-int! r (* n n))))))

(deftest bind-and-unbind-undo-each-other
  (doseq [seed (range 50)]
    (let [a (random-position seed) b (random-position (+ 100 seed))]
      (is (= b (d/convert n a (d/relate n a b))))
      (is (= a (d/convert n b (d/inverse n (d/relate n a b))))))))

(deftest one-shared-point-relates-two-whole-frames
  ;; Two frames start at unrelated random phases, as frames of two objects do.
  ;; Moves of whole cells keep the check free of rounding.
  (let [start (fn [seed] (random-position seed))
        step (fn [position seed] (d/convert n position (random-position seed)))
        cup (start 1) table (start 2)
        relation (d/relate n cup table)]
    (doseq [move (range 200 230)]
      (is (= (step table move) (d/convert n (step cup move) relation))))))

(deftest a-real-move-keeps-the-relation-to-within-one-cell
  (let [at (fn [phase] (mapv #(assoc % :bump-phases [phase]) modules))
        cells (fn [ms move] (mapv #(first (:learning-cells (lm/movement-compute % move))) ms))
        near? (fn [a b]
                (every? (fn [[x y]]
                          (let [v (d/bind n x y)
                                off #(min % (- n %))]
                            (and (<= (off (quot v n)) 1) (<= (off (rem v n)) 1))))
                        (map vector a b)))
        cup (at [0.21 0.67]) table (at [0.84 0.13])
        relation (d/relate n (cells cup [0 0]) (cells table [0 0]))]
    (doseq [move [[3 1] [-7 12] [25 -4] [0.5 0.5]]]
      (is (near? (cells table move) (d/convert n (cells cup move) relation))))))

(deftest nested-frames
  (let [handle (random-position 1)                     ; a point on the cup
        cup->table (random-position 2)
        table->room (random-position 3)
        room->house (random-position 4)
        house->street (random-position 5)
        in-room (d/chain n cup->table table->room)
        in-street (d/chain n in-room room->house house->street)
        walk (reduce #(d/convert n %1 %2) handle
                     [cup->table table->room room->house house->street])]
    (testing "from the street, the chain of relations finds the cup"
      (is (= walk (d/convert n handle in-street)))
      (is (= handle (d/convert n walk (d/inverse n in-street)))))
    (testing "moving the table changes one relation, and the cup goes with it"
      (let [shift (random-position 6)
            moved (d/chain n table->room shift)]
        (is (= (d/convert n (d/convert n handle in-room) shift)
               (d/convert n handle (d/chain n cup->table moved))))))
    (testing "the same cup elsewhere needs only a new relation"
      (let [other-table->room (random-position 7)]
        (is (not= (d/convert n handle in-room)
                  (d/convert n handle (d/chain n cup->table other-table->room))))))))
