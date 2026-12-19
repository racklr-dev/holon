(ns holon.agent.attention-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.attention :as a]))

(defn- approx [x y] (< (Math/abs (- (double x) (double y))) 1e-9))

(deftest rent-and-wages-and-conservation
  (let [attn (assoc (a/make-attention [:x :y] {:sti 1.0 :fund 10.0 :lti 0.0})
                    :assoc {[:x :survive] 1.0})
        total (a/total-sti attn)]
    (is (= 12.0 total))
    (let [[a1 paid] (a/pay! attn :x 2.0)]
      (is (= 2.0 paid))
      (is (approx (get-in a1 [:items :x :sti]) 3.0))
      (is (approx (get-in a1 [:items :x :lti]) 0.2))
      (is (approx (a/total-sti a1) total)))
    (let [[a2 paid] (a/pay! attn :x 100.0)]
      (is (= 10.0 paid))
      (is (= 0.0 (:fund a2)))
      (is (approx (a/total-sti a2) total)))
    (let [a3 (a/collect-rent! attn)]
      (is (approx (get-in a3 [:items :x :sti]) 0.95))
      (is (approx (get-in a3 [:items :y :sti]) 0.95))
      (is (approx (:fund a3) 10.1))
      (is (approx (a/total-sti a3) total)))))

(deftest focus-budget-and-goal-reordering
  (let [attn (-> (a/make-attention [:a :b :c :d] {:sti 1.0 :budget 2})
                 (assoc :assoc {[:d :goal] 2.0 [:a :goal] 0.0}))]
    (is (<= (count (a/focus attn {})) 2))
    (is (= [:a :b] (vec (take 2 (sort (a/focus attn {}))))))
    (let [with-goal (a/focus attn {:goal 3.0})]
      (is (= 2 (count with-goal)))
      (is (some #{:d} with-goal)))
    (let [{:keys [focus]} (second (a/cycle attn {:drives {:goal 3.0}}))]
      (is (= 2 (count focus)))
      (is (some #{:d} focus)))))

(deftest diffusion-conserves-sti
  (let [attn (-> (a/make-attention [:a :b :c] {:sti 1.0 :fund 5.0
                                               :hebbian-decay 1.0})
                 (a/hebbian-update! [:a :b])
                 (a/hebbian-update! [:b :c]))
        total (a/total-sti attn)
        d (a/diffuse! attn)]
    (is (approx (a/total-sti d) total))
    (is (approx (get-in d [:items :a :sti]) 0.95))
    (is (approx (get-in d [:items :b :sti]) 1.1))
    (is (approx (get-in d [:items :c :sti]) 0.95))))

(deftest associations-salience-and-forgetting
  (let [attn (assoc (a/make-attention [:a :b] {:sti 1.0 :fund 10.0})
                    :assoc {[:a :goal] 0.2 [:b :goal] 0.1})
        [a1 info] (a/cycle attn {:drives {:goal 1.0}
                                 :reward 1.0
                                 :outcome-goals {:goal 1.0}})]
    (is (> (get-in a1 [:assoc [:a :goal]]) 0.2))
    (is (> (get-in a1 [:assoc [:b :goal]]) 0.1))
    (is (> (get-in a1 [:items :a :salience]) 0.0))
    (is (approx (a/total-sti a1) (a/total-sti attn)))
    (is (seq (:wages info)))
    (is (empty? (:forgotten info))))
  (let [attn (-> (a/make-attention [:low :high] {:sti 1.0 :fund 1.0
                                                :lti-floor 0.2})
                 (assoc-in [:items :low :lti] 0.0)
                 (assoc-in [:items :high :lti] 0.5))
        total (a/total-sti attn)
        [a1 forgotten] (a/forget! attn)]
    (is (= [:low] forgotten))
    (is (not (contains? (:items a1) :low)))
    (is (approx (a/total-sti a1) total))))

(deftest new-items-survive-the-cycle-and-empty-focus-is-possible
  (let [[attn info] (a/cycle (a/make-attention [] {})
                             {:salience {:x 1.0} :novelty {:x 1.0}})]
    (is (empty? (:forgotten info)) "new item is not forgotten on the same cycle")
    (is (contains? (:items attn) :x))
    (is (>= (double (get-in attn [:items :x :lti])) (double (:lti-floor attn))))
    (is (some #{:x} (:focus info)))))

(deftest hebbian-update-adds-rate-once-symmetrically
  (let [attn (a/make-attention [:a :b] {:hebbian-rate 0.1 :hebbian-decay 1.0})
        a1 (a/hebbian-update! attn [:a :b])]
    (is (< (Math/abs (- 0.1 (double (get-in a1 [:links :a :b])))) 1e-12))
    (is (< (Math/abs (- 0.1 (double (get-in a1 [:links :b :a])))) 1e-12))
    (is (= (double (get-in a1 [:links :a :b]))
           (double (get-in a1 [:links :b :a])))
        "links are symmetric")
    (let [a2 (a/hebbian-update! a1 [:a :b])]
      (is (< (Math/abs (- 0.2 (double (get-in a2 [:links :a :b])))) 1e-12)
          "second update adds one more rate with decay disabled"))))

(deftest hebbian-links-decay-and-cap
  (let [attn (a/make-attention [:a :b] {:hebbian-rate 0.1
                                        :hebbian-decay 0.5
                                        :hebbian-cap 0.15})
        a1 (a/hebbian-update! attn [:a :b])
        a2 (a/hebbian-update! a1 [:a :b])
        a3 (a/hebbian-update! a2 [:a :b])
        a4 (a/hebbian-update! a3 [:c])]
    (is (approx 0.1 (get-in a1 [:links :a :b])))
    (is (approx 0.15 (get-in a2 [:links :a :b])))
    (is (approx 0.15 (get-in a3 [:links :a :b])) "link weight is capped")
    (is (approx 0.075 (get-in a4 [:links :a :b])) "unfocused links decay")
    (is (approx 0.075 (get-in a4 [:links :b :a])))
    (let [a-default (reduce (fn [a _] (a/hebbian-update! a [:a :b]))
                            (a/make-attention [:a :b])
                            (range 100))]
      (is (<= (double (get-in a-default [:links :a :b]))
              (double (:hebbian-cap a-default)))
          "default hebbian links stay bounded")
      (is (pos? (double (get-in a-default [:links :a :b])))))))

(deftest diffuse-splits-by-link-weights
  (let [attn (-> (a/make-attention [:a :b :c] {:sti 0.0 :diffusion-rate 1.0})
                 (assoc-in [:items :a :sti] 1.0)
                 (assoc-in [:links :a] {:b 0.75 :c 0.25}))
        d (a/diffuse! attn)]
    (is (approx 0.75 (get-in d [:items :b :sti])))
    (is (approx 0.25 (get-in d [:items :c :sti])))
    (is (approx 0.0 (get-in d [:items :a :sti])))
    (is (approx (a/total-sti attn) (a/total-sti d)))
    (let [attn0 (assoc-in attn [:links :a] {:b 0.0 :c 0.0})
          d0 (a/diffuse! attn0)]
      (is (approx 1.0 (get-in d0 [:items :a :sti]))
          "zero-weight links carry no STI"))))

(deftest hebbian-collision-safe-item-ensure
  (let [attn (a/make-attention [] {:fund 5.0 :budget 2})
        a1 (a/hebbian-update! attn [:fund :budget])]
    (is (contains? (:items a1) :fund))
    (is (contains? (:items a1) :budget))
    (is (approx 0.1 (get-in a1 [:links :fund :budget])))
    (is (approx 0.1 (get-in a1 [:links :budget :fund])))))

(deftest learned-salience-survives-next-cycle-observation
  (let [attn (a/make-attention [:x] {:sti 1.0 :fund 10.0 :salience-rate 0.1
                                     :learned-salience-decay 1.0
                                     :rent-rate 0.0 :diffusion-rate 0.0
                                     :lti-decay 0.0 :hebbian-rate 0.0})
        learned (a/learn-salience! attn [:x] 1.0)
        [a1 _] (a/cycle learned {:salience {:x 0.0} :novelty {:x 1.0}})
        [a2 _] (a/cycle a1 {:salience {:x 0.02} :novelty {:x 1.0}})
        [a3 _] (a/cycle a2 {:salience {:x 0.5} :novelty {:x 1.0}})]
    (is (approx 0.1 (get-in learned [:items :x :salience])))
    (is (approx 0.1 (get-in a1 [:items :x :salience]))
        "zero observation salience does not wipe learned salience")
    (is (approx 0.1 (get-in a2 [:items :x :salience]))
        "lower observation salience does not wipe learned salience")
    (is (approx 0.5 (get-in a3 [:items :x :salience]))
        "higher observation salience still raises salience")))

(deftest reward-credits-prior-focus-not-current-observation-focus
  (let [attn (a/make-attention [:a :b]
                               {:sti 1.0 :fund 10.0 :budget 1
                                :wage-rate 0.5 :salience-rate 0.1 :assoc-rate 0.1
                                :rent-rate 0.0 :diffusion-rate 0.0
                                :hebbian-rate 0.0 :bottom-up-rate 0.0
                                :lti-floor 0.0})
        [attn1 info1] (a/cycle attn {:salience {:a 0.0 :b 0.0}
                                     :novelty {:a 1.0 :b 1.0}})
        attn1 (assoc attn1 :assoc {[:b :goal] 1.0})
        [attn2 info2] (a/cycle attn1
                               {:salience {:b 0.0}
                                :novelty {:b 1.0}
                                :drives {:goal 10.0}
                                :reward 1.0
                                :outcome-goals {:goal 1.0}})]
    (is (= [:a] (:focus info1)))
    (is (= [:b] (:focus info2)) "current focus moved to driven item :b")
    (is (contains? (:wages info2) :a)
        "reward wages credit prior focus even though :a is absent from current obs")
    (is (not (contains? (:wages info2) :b)))
    (is (approx 0.1 (get-in attn2 [:items :a :salience])))
    (is (approx 0.0 (get-in attn2 [:items :b :salience])))
    (is (pos? (double (get-in attn2 [:assoc [:a :goal]])))
        "outcome association learned for prior focus")
    (is (approx 0.99 (get-in attn2 [:assoc [:b :goal]]))
        "current focus did not receive prior reward association; stale association decays gently")))

(deftest observed-salience-spike-decays-while-learned-salience-persists
  (let [attn (a/make-attention [:x] {:sti 1.0 :fund 10.0 :salience-rate 0.1
                                     :learned-salience-decay 1.0
                                     :rent-rate 0.0 :diffusion-rate 0.0
                                     :lti-decay 0.0 :hebbian-rate 0.0
                                     :bottom-up-rate 0.0 :lti-floor 0.0
                                     :salience-decay 0.5})
        learned (a/learn-salience! attn [:x] 1.0)
        [spike _] (a/cycle learned {:salience {:x 1.0} :novelty {:x 1.0}})
        [decayed1 _] (a/cycle spike {:salience {:x 0.0} :novelty {:x 1.0}})
        [decayed2 _] (a/cycle decayed1 {:salience {:x 0.0} :novelty {:x 1.0}})
        [decayed3 _] (a/cycle decayed2 {:salience {:x 0.0} :novelty {:x 1.0}})
        [decayed4 _] (a/cycle decayed3 {:salience {:x 0.0} :novelty {:x 1.0}})]
    (is (approx 0.1 (get-in learned [:items :x :learned-salience])))
    (is (approx 1.0 (get-in spike [:items :x :salience]))
        "observation salience spikes the effective salience")
    (is (approx 1.0 (get-in spike [:items :x :observed-salience])))
    (is (approx 0.1 (get-in spike [:items :x :learned-salience])))
    (is (approx 0.5 (get-in decayed1 [:items :x :salience]))
        "observed salience decays next cycle instead of staying sticky")
    (is (approx 0.5 (get-in decayed1 [:items :x :observed-salience])))
    (is (approx 0.25 (get-in decayed2 [:items :x :salience])))
    (is (approx 0.1 (get-in decayed4 [:items :x :salience]))
        "learned salience floor persists after observed salience decays")
    (is (approx 0.1 (get-in decayed4 [:items :x :learned-salience]))
        "learned salience is preserved across observation cycles")))

(deftest default-fund-is-positive-and-conserved
  (let [attn (a/make-attention [:x])]
    (is (pos? (double (:fund attn)))
        "default attention seeds a positive conserved STI fund")
    (is (= (:fund attn) (a/total-sti attn)))
    (is (= 0.0 (get-in attn [:items :x :sti]))))
  (is (pos? (double (:fund (a/make-attention []))))
      "empty item set still seeds the default fund")
  (is (= 0.0 (double (:fund (a/make-attention [:x] {:fund 0.0}))))
      "explicit zero fund is preserved"))

(defn- credit-probe [reward outcome-goals]
  (let [attn (a/make-attention [:a] {:sti 1.0 :fund 10.0 :budget 1
                                     :wage-rate 0.5 :salience-rate 0.1
                                     :assoc-rate 0.1 :rent-rate 0.0
                                     :diffusion-rate 0.0 :hebbian-rate 0.0
                                     :bottom-up-rate 0.0 :lti-floor 0.0})]
    (first (a/cycle attn {:drives {:goal 1.0}
                          :reward reward
                          :outcome-goals outcome-goals}))))

(deftest reward-sign-does-not-drive-importance-credit
  (let [pos (credit-probe 1.0 {:goal 1.0})
        neg (credit-probe -1.0 {:goal 1.0})]
    (is (pos? (double (get-in pos [:items :a :sti]))))
    (is (approx (get-in pos [:items :a :sti])
                (get-in neg [:items :a :sti]))
        "negative reward pays the same STI wage as positive reward magnitude")
    (is (approx 6.0 (get-in neg [:items :a :sti]))
        "negative reward pays magnitude wages and does not confiscate STI")
    (is (approx (a/total-sti pos) (a/total-sti neg)))
    (is (approx 11.0 (a/total-sti neg)))
    (is (approx 0.1 (get-in neg [:items :a :learned-salience]))
        "negative reward raises learned salience by reward magnitude")
    (is (approx (get-in pos [:items :a :learned-salience])
                (get-in neg [:items :a :learned-salience])))
    (is (approx 0.1 (get-in neg [:assoc [:a :goal]]))
        "negative outcome-goal magnitude strengthens goal association")
    (is (approx (get-in pos [:assoc [:a :goal]])
                (get-in neg [:assoc [:a :goal]]))))
  (let [pos (credit-probe 1.0 nil)
        neg (credit-probe -1.0 nil)]
    (is (approx 0.1 (get-in neg [:assoc [:a :goal]]))
        "default outcome-goal broadcast uses magnitude, not signed reward")
    (is (approx (get-in pos [:assoc [:a :goal]])
                (get-in neg [:assoc [:a :goal]])))))

(deftest learned-salience-is-bounded-by-cap
  (let [attn (a/make-attention [:x] {:salience-rate 0.5 :salience-cap 0.1})
        a1 (a/learn-salience! attn [:x] 1.0)
        a2 (a/learn-salience! a1 [:x] 10.0)]
    (is (approx 0.1 (get-in a1 [:items :x :learned-salience])))
    (is (approx 0.1 (get-in a2 [:items :x :learned-salience]))
        "repeated magnitude outcomes saturate at :salience-cap")
    (is (approx 0.1 (get-in a2 [:items :x :salience])))))

(deftest reset-episode-clears-prev-focus-and-transient-salience
  (let [attn (-> (a/make-attention [:a] {:fund 10.0 :salience-rate 0.1
                                         :rent-rate 0.0 :diffusion-rate 0.0
                                         :hebbian-rate 0.0 :bottom-up-rate 0.0})
                 (a/learn-salience! [:a] 1.0)
                 (assoc-in [:items :a :observed-salience] 0.7)
                 (assoc-in [:items :a :salience] 0.7)
                 (assoc :prev-focus [:a]))
        reset (a/reset-episode! attn)]
    (is (empty? (:prev-focus reset)))
    (is (approx 0.0 (get-in reset [:items :a :observed-salience])))
    (is (approx 0.1 (get-in reset [:items :a :learned-salience]))
        "learned salience survives episode reset")
    (is (approx 0.1 (get-in reset [:items :a :salience]))
        "effective salience falls back to learned salience")))

(deftest goal-associations-are-capped-and-decay
  (let [attn (a/make-attention [:early] {:assoc-rate 0.2 :assoc-decay 0.5
                                        :assoc-cap 0.4})
        trained (reduce (fn [a _] (a/learn-goal-assoc! a [:early] {:need 1.0}))
                        attn (range 20))]
    (is (<= (get-in trained [:assoc [:early :need]]) 0.4)
        "goal association cannot grow without bound")
    (is (< 0.39 (double (get-in trained [:assoc [:early :need]])) 0.4000001))
    (is (< (double (get-in (a/decay-assoc! trained) [:assoc [:early :need]]))
           0.4)
        "associations decay explicitly across cycles")
    (let [a-decayed (reduce (fn [a _] (first (a/cycle a {:drives {} :reward 0.0})))
                            trained (range 10))]
      (is (< (double (get-in a-decayed [:assoc [:early :need]] 0.0))
             (double (get-in trained [:assoc [:early :need]])))
          "all associations decay across cycles so stale items cannot freeze focus"))
    (testing "long-run recurring early reward does not freeze focus forever"
      (let [attn0 (a/make-attention [:early :late]
                                    {:sti 1.0 :fund 10.0 :budget 1
                                     :assoc-rate 0.5 :assoc-decay 0.5
                                     :assoc-cap 0.3 :rent-rate 0.0
                                     :diffusion-rate 0.0 :hebbian-rate 0.0
                                     :wage-rate 0.0 :bottom-up-rate 1.0
                                     :lti-floor 0.0 :salience-rate 0.0})
            early-trained (reduce (fn [a _]
                                    (-> (first (a/cycle a {:drives {:need 1.0}
                                                           :reward 1.0
                                                           :outcome-goals {:need 1.0}}))
                                        (assoc :prev-focus [:early])))
                                  attn0 (range 20))
            recovered (reduce (fn [a _]
                                (first (a/cycle a {:salience {:late 1.0}
                                                   :novelty {:late 1.0}
                                                   :drives {} :reward 0.0})))
                              early-trained (range 30))]
        (is (= [:late] (a/focus recovered {}))
            "late item can overtake stale early association after decay")))))

(deftest learned-salience-decays-when-not-reinforced
  (let [attn (a/make-attention [:x] {:salience-rate 0.5 :salience-cap 0.1
                                     :learned-salience-decay 0.5
                                     :rent-rate 0.0 :diffusion-rate 0.0
                                     :hebbian-rate 0.0 :bottom-up-rate 0.0
                                     :lti-floor 0.0 :salience-decay 0.5})
        trained (a/learn-salience! attn [:x] 1.0)
        [decayed _] (a/cycle trained {:salience {:x 0.0} :novelty {:x 1.0}})]
    (is (approx 0.1 (get-in trained [:items :x :learned-salience])))
    (is (approx 0.05 (get-in decayed [:items :x :learned-salience]))
        "unreinforced learned salience decays below the ceiling")
    (is (approx 0.05 (get-in decayed [:items :x :salience]))))
  (let [attn (a/make-attention [:x] {:salience-rate 0.5 :salience-cap 0.1
                                     :learned-salience-decay 1.0
                                     :rent-rate 0.0 :diffusion-rate 0.0
                                     :hebbian-rate 0.0 :bottom-up-rate 0.0
                                     :lti-floor 0.0 :salience-decay 0.5})
        trained (a/learn-salience! attn [:x] 1.0)]
    (is (approx 0.1 (get-in (first (a/cycle trained {:drives {} :reward 0.0}))
                            [:items :x :learned-salience]))
        "learned-salience-decay 1.0 preserves persistence opt-out")))

(deftest explicit-zero-outcome-goals-do-not-broadcast-reward
  (let [zero (credit-probe 1.0 {:goal 0.0})
        empty-map (credit-probe 1.0 {})
        absent (credit-probe 1.0 nil)]
    (is (approx 0.0 (get-in zero [:assoc [:a :goal]] 0.0))
        "explicit zero outcome-goals do not broadcast reward across drives")
    (is (approx 0.0 (get-in empty-map [:assoc [:a :goal]] 0.0))
        "explicit empty outcome-goals map does not broadcast reward")
    (is (approx 0.1 (get-in absent [:assoc [:a :goal]]))
        "absent outcome-goals retains the reward-magnitude broadcast fallback")))
