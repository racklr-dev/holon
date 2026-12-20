(ns holon.agent.hierarchy-interrupts-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-interrupts :as hi]
            [holon.agent.semimarkov :as sm]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-9))

(def A [:basin :a])
(def B [:basin :b])

(defn- seeded-level [forget]
  (let [reach (sm/reach-option-id A B)
        m (-> (sm/make-model {:outcomes 2 :states [A B] :prior 1.0
                              :forget 1.0 :max-degree 4})
              (sm/set-local-options A [B])
              (assoc-in [:transition-counts [A reach]] {B 4.0 A 2.0})
              (assoc-in [:outcome-counts [A reach]] {0 1.0 1 3.0})
              (assoc-in [:failure-counts [A reach]] 2.0)
              (assoc-in [:damage-totals [A reach]] 4.0)
              (assoc-in [:durations [A reach]]
                        {:shape 5.0 :rate 3.0 :prior-shape 1.0
                         :prior-rate 1.0 :observations 4})
              (assoc :observations 6 :forget forget))]
    {:reach reach :model (sm/validate-model m)
     :level {:semimarkov (sm/validate-model m)}}))

(deftest interrupt-and-boundary-failure-decay-row-once
  (let [{:keys [reach level]} (seeded-level 0.5)
        updated (hi/apply-interrupt-model
                 level {:basin A :oid reach :outcome 0 :tau 3 :damage 2.0})]
    (is (= 7 (long (:observations updated))))
    (is (approx= 2.0 (get-in updated [:transition-counts [A reach] B])))
    (is (approx= 2.0 (get-in updated [:transition-counts [A reach] A]))
        "failed self-transition bumped once after single decay")
    (is (approx= 1.5 (get-in updated [:outcome-counts [A reach] 0])))
    (is (approx= 1.5 (get-in updated [:outcome-counts [A reach] 1])))
    (is (approx= 2.0 (get-in updated [:failure-counts [A reach]]))
        "failure count decays once then increments")
    (is (approx= 4.0 (get-in updated [:damage-totals [A reach]]))
        "damage decays once then adds damage")
    (let [node (get-in updated [:durations [A reach]])]
      (is (approx= 5.0 (:shape node)))
      (is (approx= 3.0 (:rate node)))
      (is (= 3 (long (:observations node))))))
  (testing "boundary success decays failure/damage once via observe-option"
    (let [{:keys [reach level]} (seeded-level 0.5)
          res (hi/apply-boundary-model
               level {:prev-basin A :oid reach :next-basin B :outcome 0
                     :tau 3 :damage 2.0 :prev-micro :m
                     :cfg {:hindsight-weight 0.0}})
          m (:model res)]
      (is (false? (:failure? res)))
      (is (approx= 3.0 (get-in m [:transition-counts [A reach] B])))
      (is (approx= 1.0 (get-in m [:transition-counts [A reach] A])))
      (is (approx= 1.0 (get-in m [:failure-counts [A reach]])))
      (is (approx= 2.0 (get-in m [:damage-totals [A reach]])))))
  (testing "boundary failure decays failure/damage once"
    (let [{:keys [reach level]} (seeded-level 0.5)
          res (hi/apply-boundary-model
               level {:prev-basin A :oid reach :next-basin A :outcome 0
                     :tau 3 :damage 1.0 :prev-micro :m
                     :cfg {:hindsight-weight 0.0}})
          m (:model res)]
      (is (true? (:failure? res)))
      (is (approx= 2.0 (get-in m [:transition-counts [A reach] A])))
      (is (approx= 1.5 (get-in m [:outcome-counts [A reach] 0])))
      (is (approx= 2.0 (get-in m [:failure-counts [A reach]])))
      (is (approx= 3.0 (get-in m [:damage-totals [A reach]])))))
  (testing "standalone record-failure still decays once"
    (let [{:keys [reach model]} (seeded-level 0.5)
          m (sm/record-failure model A reach 2.0)]
      (is (approx= 2.0 (get-in m [:failure-counts [A reach]])))
      (is (approx= 4.0 (get-in m [:damage-totals [A reach]])))
      (is (approx= 4.0 (get-in m [:transition-counts [A reach] B]))))))

(defn- simple-partition []
  (let [p {:schema-version 1 :type :partition
           :micro->basin {:a A :b B}
           :basin->micros {A [:a] B [:b]}
           :basins {A {:id A :members [:a] :size 1 :confidence 1.0}
                    B {:id B :members [:b] :size 1 :confidence 1.0}}
           :adjacency {A #{B} B #{A}} :portals {}
           :metrics {:n-micro 2 :n-basins 2 :micro-diameter 1
                     :basin-diameter 1 :internal-dwell-ratio 0.9
                     :boundary-flux 0.1 :spectral-gap 0.2
                     :timescale-separation 2.0}
           :status :partition :canonical-order [:a :b]}]
    p))

(defn- coord []
  (let [schema (grounding/make-outcome-schema
                [{:id :health :setpoint 1.0 :range [0.5 1.0]
                  :weight 1.0 :exponent 1.0 :floor 0.1}] [])]
    (-> (h/make-coordinator
         {:config {:max-levels 2 :min-basin-size 1 :min-clusters 2
                   :max-clusters 2 :min-timescale-separation 1.2
                   :min-dwell-ratio 0.4 :max-boundary-flux 0.65
                   :min-edge-count 1.0 :consolidation-interval 1000
                   :interrupt-quantile 0.0 :forget 1.0}
          :outcome-schema schema
          :registry (grounding/make-state-registry {:max-active 8})
          :actions 2})
        (h/attach-partition (simple-partition) {:current-micro :a}))))

(defn- step-data [damage]
  {:prev-state-id :a :next-state-id :a :reward 0.0
   :need-deltas {} :events [] :action 0 :damage damage
   :drive-features {:needs {} :total-drive 0.0} :uncertainty 0.0
   :preferences [0.0 0.0 0.0]})

(deftest timeout-only-applies-to-reach-options
  (let [c0 (coord)
        stay-opt (sm/stay-option-id A)
        reach-opt (sm/reach-option-id A B)]
    (is (= stay-opt (get-in c0 [:levels 1 :current :option])))
    (is (nil? (hi/timeout-info c0 1 100))
        "stay option never times out")
    (let [c-stay (reduce (fn [c _] (h/step c (step-data 0.0)))
                         c0 (range 8))
          l1 (get-in c-stay [:levels 1])]
      (is (= stay-opt (get-in l1 [:current :option])))
      (is (not-any? #(= :option-interrupted (:kind %))
                    (:events c-stay)))
      (is (empty? (:failure-counts (:semimarkov l1))))
      (is (h/validate-coordinator c-stay)))
    (let [c-reach (assoc-in c0 [:levels 1 :current]
                            (assoc (get-in c0 [:levels 1 :current])
                                   :option reach-opt :target B
                                   :kind :reach :sojourn-start-tick 0
                                   :sojourn 0))
          timed (hi/timeout-info c-reach 1 100)]
      (is (some? timed))
      (is (> (long (:elapsed timed)) (long (:upper timed))))
      (let [c-run (reduce (fn [c _] (h/step c (step-data 1.0)))
                          c-reach (range 4))
            m (get-in c-run [:levels 1 :semimarkov])
            ev (first (filter #(= :option-interrupted (:kind %))
                              (:events c-run)))]
        (is (= :timeout (:cause ev)))
        (is (= reach-opt (:option ev)))
        (is (pos? (double (get-in m [:failure-counts [A reach-opt]] 0.0))))
        (is (pos? (double (get-in m [:damage-totals [A reach-opt]] 0.0))))
        (is (h/validate-coordinator c-run))))))

(defn- protected-model [max-degree]
  (let [reach (sm/reach-option-id :source :z)
        m (-> (sm/make-model {:outcomes 2 :states [:source :z :a]
                              :prior 1.0 :forget 1.0
                              :max-degree max-degree})
              (sm/set-local-options :source [:z]))
        m (sm/set-local-options m :source [:z])]
    (-> m
        (assoc-in [:transition-counts [:source reach] :z] 3.0)
        (assoc-in [:outcome-counts [:source reach] 0] 3.0)
        (assoc-in [:durations [:source reach]]
                  {:shape 4.0 :rate 3.0 :prior-shape 1.0
                   :prior-rate 1.0 :observations 3})
        (assoc :observations 3))))

(deftest ensure-reach-preserves-learned-options-at-capacity
  (let [reach-z (sm/reach-option-id :source :z)
        reach-a (sm/reach-option-id :source :a)
        spec {:prev-basin :source :oid reach-z :next-basin :a
              :outcome 0 :tau 2.0 :damage 1.0 :prev-micro :src-m
              :cfg {:hindsight-weight 1.0}}]
    (testing "at max-degree a canonically earlier unexpected exit is skipped"
      (let [m (sm/validate-model (protected-model 2))
            res (hi/apply-boundary-model {:semimarkov m} spec)
            model (:model res)]
        (is (true? (:failure? res)))
        (is (false? (:relabel? res)))
        (is (= [reach-z] (rest (sm/available-options model :source)))
            "learned reach option is preserved")
        (is (not (contains? (:options model) reach-a)))
        (is (approx= 3.0 (get-in model [:transition-counts [:source reach-z] :z]))
            "learned counts are not evicted")
        (is (sm/validate-model model))))
    (testing "with free capacity the same unexpected exit relabels"
      (let [m (sm/validate-model (protected-model 3))
            res (hi/apply-boundary-model {:semimarkov m} spec)
            model (:model res)]
        (is (true? (:failure? res)))
        (is (true? (:relabel? res)))
        (is (= reach-a (:relabel-option res)))
        (is (contains? (:options model) reach-z))
        (is (contains? (:options model) reach-a))
        (is (pos? (double (get-in model [:transition-counts
                                         [:source reach-a] :a] 0.0))))
        (is (sm/validate-model model))))))
