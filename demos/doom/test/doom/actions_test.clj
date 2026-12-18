(ns doom.actions-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.actions :as actions]))

(deftest action-group-round-trips
  (let [basic-groups (actions/make-groups
                      [{:id :turn :actions [:left :still :right]}
                       {:id :fire :actions [:off :on]}])
        health-groups (actions/make-groups
                       [{:id :turn :actions [:left :still :right]}
                        {:id :move :actions [:still :forward]}])]
    (testing "index -> action map"
      (is (= {:turn :left :fire :on} (actions/actions-map basic-groups [0 1])))
      (is (= {:turn :right :fire :off} (actions/actions-map basic-groups [2 0])))
      (is (= {:turn :still :move :forward} (actions/actions-map health-groups [1 1]))))
    (testing "action value -> index round trip for every group value"
      (doseq [g basic-groups
              v (:values g)]
        (let [idx (actions/action-index basic-groups (:id g) v)]
          (is (>= idx 0))
          (is (= v (get (actions/actions-map basic-groups
                                             (mapv #(actions/action-index
                                                     basic-groups (:id %) (if (= (:id %) (:id g))
                                                                           v
                                                                           (first (:values %))))
                                                         basic-groups))
                        (:id g))))))
      (doseq [g health-groups
              v (:values g)]
        (is (= v (nth (:values g) (actions/action-index health-groups (:id g) v))))))
    (testing "unknown group/value returns -1"
      (is (= -1 (actions/action-index basic-groups :turn :fly)))
      (is (= -1 (actions/action-index basic-groups :jump :left))))))

(deftest buttons-for-vizdoom
  (testing "basic buttons: MOVE_LEFT/MOVE_RIGHT/ATTACK"
    (let [avail ["MOVE_LEFT" "MOVE_RIGHT" "ATTACK"]]
      (is (= #{"MOVE_LEFT"} (actions/buttons-for {:turn :left :fire :off} avail)))
      (is (= #{"MOVE_RIGHT" "ATTACK"} (actions/buttons-for {:turn :right :fire :on} avail)))
      (is (= #{} (actions/buttons-for {:turn :still :fire :off} avail)))))
  (testing "turn prefers TURN_* when available and falls back to MOVE_*"
    (is (= #{"TURN_LEFT" "MOVE_FORWARD"}
           (actions/buttons-for {:turn :left :move :forward}
                                ["TURN_LEFT" "TURN_RIGHT" "MOVE_FORWARD"])))
    (is (= #{"MOVE_LEFT"} (actions/buttons-for {:turn :left}
                                               ["MOVE_LEFT" "MOVE_RIGHT" "ATTACK"]))))
  (testing "unavailable actions are ignored (no back button in health gathering)"
    (is (= #{"TURN_LEFT"}
           (actions/buttons-for {:turn :left :move :back}
                                ["TURN_LEFT" "TURN_RIGHT" "MOVE_FORWARD"])))
    (is (= #{"MOVE_FORWARD"}
           (actions/buttons-for {:turn :still :move :forward}
                                ["TURN_LEFT" "TURN_RIGHT" "MOVE_FORWARD"]))))
  (testing "strafe/use groups map when available"
    (is (= #{"MOVE_LEFT" "USE"}
           (actions/buttons-for {:strafe :left :use :on}
                                ["MOVE_LEFT" "MOVE_RIGHT" "USE"])))))

(deftest action-map-for-indices
  (let [groups (actions/make-groups
                [{:id :turn :actions [:left :still :right]}
                 {:id :fire :actions [:off :on]}])]
    (is (= #{"MOVE_RIGHT" "ATTACK"}
           (actions/action-map-for-indices groups [2 1]
                                           ["MOVE_LEFT" "MOVE_RIGHT" "ATTACK"])))))

(deftest compound-action-group-expands-components
  (let [spec [{:id :compound
               :components [:turn :fire]
               :actions [[:left :off] [:left :on]
                         [:still :off] [:still :on]
                         [:right :off] [:right :on]]}]
        groups (actions/make-groups spec)]
    (testing "one 6-action group with components preserved"
      (is (= 1 (count groups)))
      (is (= :compound (:id (first groups))))
      (is (= 6 (:actions (first groups))))
      (is (= [:turn :fire] (:components (first groups)))))
    (testing "index expands to component action map; all 6 pairs distinct"
      (is (= {:turn :left :fire :off} (actions/actions-map groups [0])))
      (is (= {:turn :right :fire :on} (actions/actions-map groups [5])))
      (is (= 6 (count (set (map #(actions/actions-map groups [%]) (range 6))))))
      (is (= 0 (actions/action-index groups :compound [:left :off])))
      (is (= 5 (actions/action-index groups :compound [:right :on])))
      (is (= #{"TURN_RIGHT" "ATTACK"}
             (actions/buttons-for (actions/actions-map groups [5])
                                  ["TURN_LEFT" "TURN_RIGHT" "ATTACK"]))))
    (testing "health turn x move compound"
      (let [hg (actions/make-groups
                [{:id :compound :components [:turn :move]
                  :actions [[:left :still] [:left :forward]
                            [:still :still] [:still :forward]
                            [:right :still] [:right :forward]]}])]
        (is (= {:turn :still :move :forward}
               (actions/actions-map hg [3])))
        (is (= 6 (count (set (map #(actions/actions-map hg [%]) (range 6))))))))))
