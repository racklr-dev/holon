(ns holon.agent.attention-test
  (:require [clojure.test :refer [deftest is]]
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
  (let [attn (-> (a/make-attention [:a :b :c] {:sti 1.0 :fund 5.0})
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
  (let [attn (a/make-attention [:a :b] {:hebbian-rate 0.1})
        a1 (a/hebbian-update! attn [:a :b])]
    (is (< (Math/abs (- 0.1 (double (get-in a1 [:links :a :b])))) 1e-12))
    (is (< (Math/abs (- 0.1 (double (get-in a1 [:links :b :a])))) 1e-12))
    (is (= (double (get-in a1 [:links :a :b]))
           (double (get-in a1 [:links :b :a])))
        "links are symmetric")
    (let [a2 (a/hebbian-update! a1 [:a :b])]
      (is (< (Math/abs (- 0.2 (double (get-in a2 [:links :a :b])))) 1e-12)
          "second update adds one more rate"))))
