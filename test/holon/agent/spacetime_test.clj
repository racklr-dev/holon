(ns holon.agent.spacetime-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-interrupts :as interrupts]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.agent.semimarkov :as sm]
            [holon.agent.spacetime :as st]
            [holon.spatial :as spatial]
            [holon.spatial.online :as online]))

(defn- mean [xs]
  (/ (reduce + 0.0 (map double xs)) (double (count xs))))

(defn- learned-layout []
  (let [ids [:a :b :c :x :y :z]
        affinity (reduce (fn [aff [a b]] (online/add-affinity aff a b 20.0)) {}
                         [[:a :b] [:b :c] [:c :a] [:x :y] [:y :z] [:z :x]])
        state (online/restore
               (assoc (online/snapshot
                       (online/make-map
                        {:n-max 8 :eta-rep 0.0
                         :initial-features
                         (into {}
                               (for [[i id] (map-indexed vector ids)]
                                 [id {:u [(Math/cos (double i))
                                          (Math/sin (double i)) 0.0]}]))}))
                      :affinity affinity))
        layout (online/batch-layout state {:include-coordinates? false})]
    {:state state :layout layout :addresses (into {} (:addresses layout))}))

(deftest transition-weighted-placement-separates-unconnected-regions
  (let [{:keys [addresses]} (learned-layout)
        hop (fn [a b] (spatial/hop-distance (get addresses a) (get addresses b)))
        within (mapv #(apply hop %) [[:a :b] [:b :c] [:c :a]
                                     [:x :y] [:y :z] [:z :x]])
        between (mapv #(apply hop %) [[:a :x] [:a :y] [:a :z]
                                      [:b :x] [:b :y] [:b :z]
                                      [:c :x] [:c :y] [:c :z]])]
    (is (< (mean within) (mean between))
        "learned event geometry, rather than raw coordinate proximity, places states")))

(defn- duration-level [tau]
  (let [model0 (sm/set-local-options
                (sm/make-model {:outcomes 1 :states [:a] :forget 1.0}) :a [])
        model (sm/observe-option model0 :a (sm/stay-option-id :a) :a 0 tau)]
    {:level 1 :current {:basin :a :micro :a :option (sm/stay-option-id :a)}
     :semimarkov model}))

(deftest level-frame-aligns-parent-cells-and-keeps-raw-tick-identity
  (let [{:keys [state addresses]} (learned-layout)
        addr (get addresses :a)
        level (duration-level 4)
        frame (st/level-frame
               {:level level :layout state :state-id :a
                :regime-epoch 3 :tick 417})
        longer (st/level-frame
                {:level (duration-level 8) :layout state :state-id :a
                 :regime-epoch 3 :tick 417})
        l0 (st/level-frame
            {:level 0 :layout state :state-id :a :tick 417})
        l2 (st/level-frame
            {:level 2 :layout state :state-id :a :tick 417})]
    (is (= 1 (:level frame)))
    (is (= (spatial/cell-parent addr 2) (:cell-id frame)))
    (is (= (spatial/cell-parent addr 2) (:cell-p1 frame)))
    (is (= (spatial/cell-parent addr 1) (:cell-p2 frame)))
    (is (= (:address-epoch state) (:layout-epoch frame)))
    (is (= 3 (:regime-epoch frame)))
    (is (= 3.0 (:sojourn-scale frame)))
    (is (= 5.0 (:sojourn-scale longer)))
    (is (= 417 (:tick frame) (:tick longer)))
    (is (= (:cell-id frame) (:cell-id longer)))
    (is (= 5 (spatial/cell-resolution (:cell-id l0))))
    (is (= 1 (spatial/cell-resolution (:cell-id l2))))
    (is (= (:cell-p2 frame) (:cell-id l2)))))

(deftest address-and-regime-epochs-change-independently
  (let [{:keys [state]} (learned-layout)
        frame0 (st/level-frame {:level 0 :layout state :state-id :a})
        coord0 (h/make-coordinator {:config {} :actions 1})
        coord1 (interrupts/update-shock coord0 {:tick 9 :shock? true})
        regime-frame (st/level-frame
                      {:level 0 :layout state :state-id :a
                       :regime-epoch (get-in coord1 [:shock :shock-count])})
        old-cell (get-in (online/feature-state state :a) [:addr])
        new-cell (first (remove #{old-cell} (spatial/all-cells 3)))
        [lon lat] (spatial/cell->lon-lat new-cell)
        u [(* (Math/cos (Math/toRadians lat))
              (Math/cos (Math/toRadians lon)))
           (* (Math/cos (Math/toRadians lat))
              (Math/sin (Math/toRadians lon)))
           (Math/sin (Math/toRadians lat))]
        moved0 (online/make-map
                {:n-max 8 :hysteresis-margin 0
                 :initial-features {:a {:u u :addr old-cell}}})
        moved (online/commit-addresses moved0 [:a] {:reason :step})
        moved-frame (st/level-frame {:level 0 :layout moved :state-id :a
                                     :resolution 3})]
    (is (= (:layout-epoch frame0) (:layout-epoch regime-frame)))
    (is (= 1 (:regime-epoch regime-frame)))
    (is (= 0 (:regime-epoch frame0)))
    (is (= new-cell (:cell-id moved-frame)))
    (is (= 1 (:layout-epoch moved-frame)))
    (is (= moved-frame
           (st/level-frame
            {:level 0 :layout (online/restore (online/snapshot moved))
             :state-id :a :resolution 3}))
        "snapshot restore preserves the spatial epoch and addresses")))

(deftest where-block-apical-region-is-valid-and-disjoint-from-goals
  (let [{:keys [state]} (learned-layout)
        block (online/where-block state [:a] {:parent-resolution 1 :k 1})
        registry (goals/empty-registry 64 4)
        goal-bits (goals/level-apical-bits registry 0 [0 1 2 3] 512)
        where-bits (st/where-apical-bits
                    {:level 0 :layout state :state-id :a
                     :registry registry :max-levels 2 :apical-size 512})
        hierarchy {:config {:max-levels 2 :goal-block-width 64}
                   :goal-ids registry :goal-sdrs {0 [0 1 2 3]}
                   :active {:top-level 0}}
        combined (vec (hr/efference-apical-input
                       {:params {:apical-input-size 512}}
                       {:hierarchy hierarchy :spatial-layout state
                        :env-observation {:state-id :a}}))]
    (is (= 60 (:width block)))
    (is (pos? (:support-size block)))
    (is (seq where-bits))
    (is (every? #(and (<= 0 (long %)) (< (long %) 512)) where-bits))
    (is (empty? (set/intersection (set goal-bits) (set where-bits))))
    (is (= (vec (sort (distinct (concat goal-bits where-bits)))) combined))
    (is (= goal-bits
           (vec (hr/efference-apical-input
                 {:params {:apical-input-size 512}} {:hierarchy hierarchy})))
        "without a spatial layout the legacy goal-only input is unchanged")))

(deftest recall-apical-bits-have-a-dedicated-slice
  (let [{:keys [state]} (learned-layout)
        registry (goals/empty-registry 64 4)
        hierarchy {:config {:max-levels 2 :goal-block-width 64}
                   :goal-ids registry :goal-sdrs {}
                   :active {:top-level 0}}
        out (vec (hr/efference-apical-input
                  {:params {:apical-input-size 512}}
                  {:hierarchy hierarchy :spatial-layout state
                   :env-observation {:state-id :a}
                   :working-context {:recall-bits [0 1]}}))]
    (is (some #(>= (long %) 372) out)
        "recall starts after all goal and spatial blocks")))
