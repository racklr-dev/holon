(ns holon.agent.grounding-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as gr]))

(deftest grounding-registry-outcomes-preferences-and-efe-flip
  (let [reg0 (gr/make-state-registry {:max-active 4})
        [reg1 i0] (gr/ensure-state reg0 :scope/a)
        [reg2 i1] (gr/ensure-state reg1 :scope/b)
        [reg3 i0b] (gr/ensure-state reg2 :scope/a)
        reg4 (gr/archive-state reg3 :scope/a)
        m0 (gr/grounded-action-model reg2 {:actions 2 :outcomes 3})
        [m1 _] (gr/learn-grounded-transition m0 reg2
                 {:state :scope/a :next-state :scope/b :action 0 :outcome 1})
        [m2 reg5] (gr/merge-states m1 reg2 :scope/b :scope/a)
        need {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
              :exponent 1.0 :floor 0.1}
        schema (gr/make-outcome-schema [need])
        o-loss (gr/encode-outcome schema {:health -0.2} #{})
        o-gain (gr/encode-outcome schema {:health 0.2} #{})
        pref-low (gr/preferences-from-needs schema [need] {:health 0.2} 4.0)
        pref-high (gr/preferences-from-needs schema [need] {:health 0.8} 4.0)
        model (assoc (gr/grounded-action-model reg2 {:actions 2 :outcomes 3})
                     :transition-counts
                     (vec (for [a (range 2) s (range 4) s' (range 4)]
                            (* 100.0 (if (= s' s) 1.0 0.0))))
                     :outcome-counts
                     (vec (for [a (range 2) s (range 4) o (range 3)]
                            (* 100.0 (if (= o (if (zero? a) o-loss o-gain)) 1.0 0.0)))))
        sel-low (efe/select-action model {:state 0 :preferences (vec (map #(Math/log (max 1e-12 %)) pref-low)) :horizon 2})
        sel-high (efe/select-action model {:state 0 :preferences (vec (map #(Math/log (max 1e-12 %)) pref-high)) :horizon 2})]
    (is (= 0 i0 i0b))
    (is (= 1 i1))
    (is (= 2 (long (:next-index reg2))))
    (is (nil? (gr/state-index reg4 :scope/a)))
    (is (contains? (:archived reg4) :scope/a))
    (is (= 2 (:active-count (assoc {} :active-count (count (:active reg2))))))
    (is (not= o-loss o-gain))
    (is (= 3 (:size schema)))
    (is (not= pref-low pref-high))
    (is (= 1 (:chosen sel-low)) "below-range need prefers drive-reducing action 1")
    (is (= 0 (:chosen sel-high)) "healthy need flips EFE choice away from gain action")
    (is (some? (:outcome-counts m2)))
    (is (= reg5 (edn/read-string (pr-str reg5))) "registry is EDN-safe/checkpointable")
    (testing "merge and unseen fallback"
      (let [[m3 _] (gr/learn-grounded-transition m0 reg2
                     {:state :scope/a :next-state :scope/b :action 0 :outcome 1})
            [m4 _] (gr/merge-states m3 reg2 :scope/b :scope/a)]
        (is (= m4 (edn/read-string (pr-str m4)))))
      (is (thrown? Exception (gr/ensure-state (reduce gr/ensure-state reg0 [:a :b :c :d]) :e))))))
