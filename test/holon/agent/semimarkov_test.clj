(ns holon.agent.semimarkov-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.semimarkov :as sm]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- base-model []
  (-> (sm/make-model {:outcomes 3 :states [:a :b :c]
                      :prior 1.0 :forget 1.0 :max-degree 4
                      :duration-prior {:shape 1.0 :rate 1.0}})
      (sm/set-local-options :a [:b :c])
      (sm/set-local-options :b [:a])))

(deftest construction-validation-and-local-options
  (let [m (base-model)
        stay (sm/stay-option-id :a)
        reach-b (sm/reach-option-id :a :b)
        reach-c (sm/reach-option-id :a :c)]
    (is (= sm/schema-version (:schema-version m)))
    (is (= 3 (long (:outcomes m))))
    (is (= [stay reach-b reach-c] (sm/available-options m :a))
        "stay plus sorted adjacent reach options with stable IDs")
    (is (= [(sm/stay-option-id :b) (sm/reach-option-id :b :a)]
           (sm/available-options m :b)))
    (is (= :stay (:kind (get-in m [:options stay]))))
    (is (= :a (:target (get-in m [:options stay]))))
    (is (= :b (:target (get-in m [:options reach-b]))))
    (is (= 0 (:local-index (get-in m [:options stay]))))
    (is (= 1 (:local-index (get-in m [:options reach-b]))))
    (let [capped (-> (sm/make-model {:outcomes 2 :states [:a :b :c :d]
                                     :max-degree 3})
                     (sm/set-local-options :a [:d :b :c]))]
      (is (= 3 (count (sm/available-options capped :a)))
          "local options are capped at max-degree including stay")
      (is (= [(sm/stay-option-id :a)
              (sm/reach-option-id :a :b)
              (sm/reach-option-id :a :c)]
             (sm/available-options capped :a))
          "adjacent targets sorted canonically before cap"))
    (is (= m (edn/read-string (pr-str m)))
        "model is EDN-safe")
    (testing "validation rejects malformed construction/input"
      (is (thrown? Exception (sm/make-model {:outcomes 0})))
      (is (thrown? Exception (sm/make-model {:outcomes 2 :prior 0})))
      (is (thrown? Exception (sm/make-model {:outcomes 2 :forget 1.2})))
      (is (thrown? Exception (sm/make-model {:outcomes 2 :max-degree 0})))
      (is (thrown? Exception (sm/make-model {:outcomes 2
                                             :duration-prior {:shape 0 :rate 1}})))
      (is (thrown? Exception (sm/set-local-options
                              (sm/make-model {:outcomes 2 :states [:a :b]})
                              :z [:b]))
          "unknown source state rejected")
      (is (thrown? Exception (sm/observe-option m :a
                                                (sm/reach-option-id :a :missing)
                                                :b 0 1))
          "unknown option rejected")
      (is (thrown? Exception (sm/observe-option m :a stay :b 5 1))
          "outcome index out of range rejected")
      (is (thrown? Exception (sm/observe-option m :a stay :b 0 0))
          "duration below 1 rejected")
      (is (thrown? Exception (sm/observe-option m :a stay :b 0 Double/NaN)))
      (is (= 3 (long (:outcomes (sm/make-model {:outcome-schema
                                                {:size 3}})))))
      (is (thrown? Exception (sm/make-model {:outcomes 2
                                             :outcome-schema {:size 3}})))
      (let [m2 (-> (sm/make-model {:outcomes 2 :states [:a :b] :forget 1.0})
                   (sm/set-local-options :a [:b]))
            stay (sm/stay-option-id :a)
            m3 (-> m2
                   (sm/update-transition :a stay :b)
                   (sm/update-transition :a stay :b)
                   (sm/update-outcome :a stay 1))
            m4 (sm/forget-model m3 0.5)]
        (is (= 2.0 (get-in m3 [:transition-counts [:a stay] :b])))
        (is (= 1.0 (get-in m3 [:outcome-counts [:a stay] 1])))
        (is (= 1.0 (get-in m4 [:transition-counts [:a stay] :b])))
        (is (= 0.5 (get-in m4 [:outcome-counts [:a stay] 1])))
        (let [z (sm/forget-model m3 0.0)]
          (is (= {} (:transition-counts z)))
          (is (= {} (:outcome-counts z)))
          (is (= {} (:durations z))))))))

(deftest sparse-row-storage-and-bounded-local-options
  (let [m (base-model)
        stay-a (sm/stay-option-id :a)
        reach-b (sm/reach-option-id :a :b)
        m1 (sm/observe-option m :a stay-a :a 0 2)
        m2 (sm/observe-option m1 :a reach-b :b 1 3)]
    (is (= #{[:a stay-a] [:a reach-b]}
           (set (keys (:transition-counts m2))))
        "only visited (state, option) rows are stored")
    (is (= 2 (long (:observations m2))))
    (is (= 2 (count (:durations m2))))
    (is (empty? (get-in m2 [:transition-counts [:b (sm/stay-option-id :b)]]))
        "unvisited rows stay absent")
    (testing "replacing local options prunes rows of removed options"
      (let [m3 (sm/set-local-options m2 :a [:b])
            m3 (sm/observe-option m3 :a stay-a :a 0 1)]
        (is (= [stay-a reach-b] (sm/available-options m3 :a)))
        (is (= #{[:a stay-a] [:a reach-b]}
               (set (keys (:transition-counts m3)))))))
    (testing "cap removes stale option rows and never exceeds max-degree"
      (let [m4 (-> (sm/make-model {:outcomes 2 :states [:a :b :c :d]
                                   :max-degree 2})
                   (sm/set-local-options :a [:b :c :d])
                   (sm/observe-option :a (sm/reach-option-id :a :b) :b 0 1))
            m5 (sm/set-local-options m4 :a [:d])]
        (is (= 2 (count (sm/available-options m5 :a))))
        (is (not (contains? (:transition-counts m5)
                            [:a (sm/reach-option-id :a :b)]))
            "removed option row is pruned for bounded storage")))))

(deftest dirichlet-transition-outcome-predictive-math
  (let [m (base-model)
        stay-a (sm/stay-option-id :a)
        m1 (sm/observe-option m :a stay-a :a 1 2)
        m2 (sm/observe-option m1 :a stay-a :b 1 2)
        tp (sm/transition-probs m2 :a stay-a)
        op (sm/outcome-probs m2 :a stay-a)]
    (is (approx= (/ 2.0 5.0) (get tp :a)) "prior + 1 count over prior*3+2")
    (is (approx= (/ 2.0 5.0) (get tp :b)))
    (is (approx= (/ 1.0 5.0) (get tp :c)))
    (is (approx= 1.0 (reduce + (vals tp))))
    (is (approx= 0.2 (nth op 0)))
    (is (approx= 0.6 (nth op 1))
        "outcome predictive prior+counts over 3 outcomes")
    (is (approx= 0.2 (nth op 2)))
    (is (approx= 1.0 (reduce + op)))
    (testing "forget decays counts before adding the new observation"
      (let [mf (assoc m :forget 0.5)
            a (sm/observe-option mf :a stay-a :a 0 1)
            b (sm/observe-option a :a stay-a :b 0 1)
            c (sm/observe-option b :a stay-a :b 0 1)]
        ;; :a = 1*0.5*0.5=0.25; :b = ((0+1)*0.5+1)=1.5
        (is (approx= 0.25 (get-in c [:transition-counts [:a stay-a] :a] 0.0)))
        (is (approx= 1.5 (get-in c [:transition-counts [:a stay-a] :b] 0.0)))))
    (testing "row-scoped forget and shock leave unrelated rows untouched"
      (let [m3 (-> m2
                   (sm/set-local-options :a [:b])
                   (sm/observe-option :a (sm/reach-option-id :a :b) :c 2 1))
            forgotten (sm/forget-row m3 :a stay-a 0.5)]
        (is (approx= 0.5 (get-in forgotten [:transition-counts [:a stay-a] :a])))
        (is (approx= 0.5 (get-in forgotten [:transition-counts [:a stay-a] :b])))
        (is (= 1.0 (get-in forgotten [:transition-counts
                                      [:a (sm/reach-option-id :a :b)] :c])))
        (let [shocked (sm/shock-discount-state forgotten :a 0.25)]
          (is (approx= 0.125 (get-in shocked [:transition-counts [:a stay-a] :a])))
          (is (approx= 0.25 (get-in shocked [:transition-counts
                                             [:a (sm/reach-option-id :a :b)] :c])))
          (let [only-opt (sm/shock-discount-option
                          m3 (sm/reach-option-id :a :b) 0.2)]
            (is (= 1.0 (get-in only-opt [:transition-counts [:a stay-a] :a])))
            (is (approx= 0.2 (get-in only-opt [:transition-counts
                                               [:a (sm/reach-option-id :a :b)] :c])))
            (is (approx= 0.2 (get-in only-opt [:outcome-counts
                                               [:a (sm/reach-option-id :a :b)] 2])))))))
    (testing "failure/damage stats stay separate from predictive counts"
      (let [f1 (sm/record-failure m2 :a stay-a 1.5)
            f2 (sm/record-failure f1 :a stay-a 0.5)]
        (is (= 2 (long (get-in f2 [:failure-counts [:a stay-a]]))))
        (is (approx= 2.0 (get-in f2 [:damage-totals [:a stay-a]])))
        (is (= tp (sm/transition-probs f2 :a stay-a)))
        (let [f3 (sm/forget-row f2 :a stay-a 0.5)]
          (is (= 1 (long (get-in f3 [:failure-counts [:a stay-a]]))))
          (is (approx= 1.0 (get-in f3 [:damage-totals [:a stay-a]]))))))
    (testing "merging models adds counts and durations conjugate-style"
      (let [ma (sm/observe-option m :a stay-a :a 0 2)
            mb (sm/observe-option m :a stay-a :b 1 2)
            merged (sm/merge-models ma mb)]
        (is (= 2 (long (:observations merged))))
        (is (= 1.0 (get-in merged [:transition-counts [:a stay-a] :a])))
        (is (= 1.0 (get-in merged [:transition-counts [:a stay-a] :b])))
        (is (approx= (/ 2.0 5.0) (get (sm/transition-probs merged :a stay-a) :a)))
        (is (approx= 1.0 (get-in merged [:outcome-counts [:a stay-a] 0])))
        (is (approx= 1.0 (get-in merged [:outcome-counts [:a stay-a] 1])))))))

(deftest portal-distributions-normalize-forget-and-merge
  (let [m (-> (base-model)
              (sm/update-portal :a :b :e1)
              (sm/update-portal :a :b :e1)
              (sm/update-portal :a :b :e2))
        dist (sm/portal-distribution m :a :b)
        probs (sm/portal-probs m :a :b)]
    (is (= 3.0 (double (:total dist))))
    (is (= [:e1 :e2] (mapv first (:support dist))))
    (is (approx= (/ 2.0 3.0) (get probs :e1)))
    (is (approx= (/ 1.0 3.0) (get probs :e2)))
    (is (approx= 1.0 (reduce + (vals probs))))
    (is (= {} (sm/portal-probs m :a :missing)))
    (let [f (sm/forget-portal m :a :b 0.5)]
      (is (approx= 1.0 (get-in f [:portals [:a :b] :e1])))
      (is (approx= 0.5 (get-in f [:portals [:a :b] :e2])))
      (is (= 1.0 (reduce + (vals (sm/portal-probs f :a :b))))))
    (let [m2 (-> (base-model)
                 (sm/update-portal :a :b :e2))
          merged (sm/merge-models m m2)]
      (is (= 2.0 (double (get-in merged [:portals [:a :b] :e1] 0.0)))
          "existing portal counts persist")
      (is (= 2.0 (double (get-in merged [:portals [:a :b] :e2] 0.0)))))))

(deftest gamma-poisson-duration-nodes-and-discount
  (let [m (base-model)
        opt (sm/stay-option-id :a)
        n0 (sm/duration-node m :a opt)
        m1 (sm/observe-option m :a opt :a 0 3)  ; k=2
        n1 (sm/duration-node m1 :a opt)
        m2 (sm/observe-option m1 :a opt :a 0 1) ; k=0
        n2 (sm/duration-node m2 :a opt)]
    (is (= {:shape 1.0 :rate 1.0} (select-keys n0 [:shape :rate])))
    (is (= 2.0 (sm/duration-mean n0)))
    (is (= 2.0 (sm/duration-variance n0)))
    (is (approx= 3.0 (double (:shape n1))))
    (is (approx= 2.0 (double (:rate n1))))
    (is (approx= 1.5 (sm/rate-mean n1)))
    (is (approx= 0.75 (sm/rate-variance n1)))
    (is (approx= 2.5 (sm/duration-mean n1)))
    (is (approx= 2.25 (sm/duration-variance n1)))
    (is (approx= 2.5 (sm/duration-predictive-mean n1)))
    (is (approx= 2.25 (sm/duration-predictive-variance n1)))
    (is (= 6 (sm/duration-upper-bound n1))
        "ceil(2.5 + 2*1.5) = 6")
    (is (approx= 3.0 (double (:shape n2))))
    (is (approx= 3.0 (double (:rate n2))))
    (is (approx= 2.0 (sm/duration-mean n2)))
    (is (approx= (/ 4.0 3.0) (sm/duration-variance n2)))
    (is (approx= 0.9 (/ 0.9 1.0)))
    (let [exact (sm/duration-discount n1 0.9)
          mean (sm/duration-discount n1 0.9 :mean)]
      (is (approx= (* 0.9 (Math/pow (/ 2.0 2.1) 3.0)) exact))
      (is (approx= (Math/pow 0.9 2.5) mean))
      (is (> exact mean) "E[gamma^tau] above gamma^E[tau] by convexity"))
    (is (approx= 1.0 (sm/duration-discount n1 1.0)))
    (is (approx= 0.0 (sm/duration-discount n1 0.0)))
    (is (approx= (Math/pow 0.9 4.0) (sm/duration-discount-for 4.0 0.9)))
    (is (approx= 5.0 (sm/duration-cost n1 2.0)))
    (is (approx= 2.0 (sm/duration-cost n1 2.0 :none)))
    (is (thrown? Exception (sm/duration-cost n1 2.0 :bad)))
    (let [fg (sm/forget-duration n1 0.5)
          sh (sm/shock-duration n1 0.25)]
      (is (approx= 2.0 (double (:shape fg))))
      (is (approx= 1.5 (double (:rate fg))))
      (is (approx= 1.5 (double (:shape sh))))
      (is (approx= 1.25 (double (:rate sh)))))
    (let [merged (sm/merge-durations
                  {:shape 2.0 :rate 1.0 :prior-shape 1.0 :prior-rate 1.0
                   :observations 1}
                  {:shape 2.0 :rate 1.0 :prior-shape 1.0 :prior-rate 1.0
                   :observations 1})]
      (is (approx= 3.0 (double (:shape merged))))
      (is (approx= 1.0 (double (:rate merged)))
          "independent posteriors share one prior: b1+b2-b0")
      (is (= 2 (:observations merged))))
    (testing "invalid duration inputs rejected"
      (is (thrown? Exception (sm/observe-option m :a opt :a 0 0)))
      (is (thrown? Exception (sm/forget-duration n1 2.0)))
      (is (thrown? Exception (sm/duration-discount n1 1.5))))))

(deftest snapshot-restore-and-schema-validation
  (let [m (-> (base-model)
              (sm/observe-option :a (sm/stay-option-id :a) :a 1 2)
              (sm/update-portal :a :b :e1)
              (sm/record-failure :a (sm/stay-option-id :a) 0.5))
        snap (sm/snapshot m)
        restored (sm/restore snap)]
    (is (= m restored))
    (is (= restored (edn/read-string (pr-str restored))))
    (is (thrown? Exception (sm/restore (assoc m :schema-version 99))))
    (is (thrown? Exception (sm/validate-model (assoc m :outcomes 0))))
    (is (thrown? Exception (sm/validate-model (assoc m :prior -1.0))))))


(deftest observe-option-decays-failure-and-damage-rows
  (let [m (assoc (base-model) :forget 0.5)
        stay (sm/stay-option-id :a)
        reach-b (sm/reach-option-id :a :b)
        m0 (-> m
               (sm/record-failure :a stay 2.0)
               (sm/record-failure :a reach-b 3.0))
        successes (reduce (fn [mm _]
                            (sm/observe-option mm :a stay :a 0 1))
                          m0 (range 8))
        forget-one (assoc (base-model) :forget 1.0)
        f1 (-> forget-one
               (sm/record-failure :a stay 2.0)
               (sm/observe-option :a stay :a 0 1))
        zero (assoc (base-model) :forget 0.0)
        fz (-> zero
               (sm/record-failure :a stay 2.0)
               (sm/observe-option :a stay :a 0 1))
        decayed (-> m0
                    (sm/observe-option :a stay :a 0 1)
                    (sm/observe-option :a stay :a 0 1)
                    (sm/forget-row :a stay 0.5)
                    (sm/shock-discount-row :a stay 0.5))]
    (is (approx= (/ 1.0 256.0)
                 (get-in successes [:failure-counts [:a stay]] 0.0))
        "repeated successes decay existing failure counts")
    (is (approx= (/ 2.0 256.0)
                 (get-in successes [:damage-totals [:a stay]] 0.0))
        "repeated successes decay existing damage totals")
    (is (= 1.0 (get-in successes [:failure-counts [:a reach-b]]))
        "unrelated option failure rows are not decayed")
    (is (= 3.0 (get-in successes [:damage-totals [:a reach-b]])))
    (is (= 1.0 (get-in f1 [:failure-counts [:a stay]]))
        "forget=1 keeps failure count unchanged")
    (is (= 2.0 (get-in f1 [:damage-totals [:a stay]])))
    (is (not (contains? (:failure-counts fz) [:a stay]))
        "zero forget factor drops failure row")
    (is (not (contains? (:damage-totals fz) [:a stay]))
        "zero forget factor drops damage row")
    (is (approx= (/ 1.0 16.0) (get-in decayed [:failure-counts [:a stay]]))
        "no double decay across observe/forget-row/shock")
    (is (approx= (/ 2.0 16.0) (get-in decayed [:damage-totals [:a stay]])))
    (is (= successes (edn/read-string (pr-str successes)))
        "model with decayed failure/damage rows remains EDN-safe")
    (is (= successes (sm/restore (sm/snapshot successes))))))


(deftest merge-models-reindexes-overlapping-local-options
  (let [opts {:outcomes 2 :states [:a :b :c :d] :max-degree 4 :forget 1.0}
        base (sm/make-model opts)
        stay (sm/stay-option-id :a)
        reach (fn [t] (sm/reach-option-id :a t))
        ma0 (sm/set-local-options base :a [:b :d])
        mb0 (sm/set-local-options base :a [:c :d])
        ma (-> ma0
               (sm/observe-option :a stay :a 0 1)
               (sm/observe-option :a (reach :b) :b 1 1))
        mb (-> mb0
               (sm/observe-option :a stay :a 0 1)
               (sm/observe-option :a (reach :d) :d 0 1)
               (sm/record-failure :a (reach :d) 2.0))
        merged (sm/merge-models ma mb)
        ids (sm/available-options merged :a)]
    (is (= merged (sm/validate-model merged)))
    (is (= [stay (reach :b) (reach :c) (reach :d)] ids)
        "union is stay first then canonically sorted reach targets")
    (is (= [0 1 2 3]
           (mapv #(get-in merged [:options % :local-index]) ids))
        "local-index values are contiguous and collision-free")
    (is (= 4 (count (set (map #(get-in merged [:options % :local-index]) ids)))))
    (is (= 2.0 (get-in merged [:transition-counts [:a stay] :a]))
        "shared retained option rows merge additively")
    (is (= 2.0 (get-in merged [:outcome-counts [:a stay] 0])))
    (is (= 1.0 (get-in merged [:failure-counts [:a (reach :d)]])))
    (is (= 2.0 (get-in merged [:damage-totals [:a (reach :d)]])))
    (is (= (sm/merge-models ma mb) (sm/merge-models mb ma)))
    (is (= merged (sm/restore (sm/snapshot merged))))))

(deftest merge-models-caps-overflow-and-prunes-rows-portals
  (let [opts {:outcomes 2 :states [:a :b :c :d] :max-degree 3 :forget 1.0}
        base (sm/make-model opts)
        stay (sm/stay-option-id :a)
        reach-b (sm/reach-option-id :a :b)
        reach-c (sm/reach-option-id :a :c)
        reach-d (sm/reach-option-id :a :d)
        ma (-> (sm/set-local-options base :a [:b :c])
               (sm/observe-option :a reach-b :b 0 1)
               (sm/observe-option :a reach-c :c 1 1)
               (sm/update-portal :a :c :e1))
        mb (-> (sm/set-local-options base :a [:d])
               (sm/observe-option :a reach-d :d 0 1)
               (sm/record-failure :a reach-d 2.0)
               (sm/update-portal :a :d :e2))
        merged (sm/merge-models ma mb)]
    (is (= merged (sm/validate-model merged)))
    (is (= [stay reach-b reach-c] (sm/available-options merged :a))
        "overflow beyond max-degree keeps stay and canonical reach targets")
    (is (= [0 1 2]
           (mapv #(get-in merged [:options % :local-index])
                 (sm/available-options merged :a))))
    (is (not (contains? (:options merged) reach-d)))
    (is (not (contains? (:transition-counts merged) [:a reach-d])))
    (is (not (contains? (:outcome-counts merged) [:a reach-d])))
    (is (not (contains? (:failure-counts merged) [:a reach-d])))
    (is (not (contains? (:damage-totals merged) [:a reach-d])))
    (is (not (contains? (:durations merged) [:a reach-d])))
    (is (= 1.0 (get-in merged [:transition-counts [:a reach-b] :b])))
    (is (= 1.0 (get-in merged [:outcome-counts [:a reach-c] 1])))
    (is (not (contains? (:portals merged) [:a :d]))
        "portal rows for pruned reach targets are dropped")
    (is (contains? (:portals merged) [:a :c]))
    (is (= merged (edn/read-string (pr-str merged))))
    (is (= merged (sm/restore (sm/snapshot merged))))
    (is (= merged (sm/merge-models mb ma))
        "capped merge is commutative for compatible models")))

(deftest merge-models-self-dedupes-empty-model
  (let [m (base-model)
        merged (sm/merge-models m m)]
    (is (= m merged)
        "merging an option-only model with itself is structure-idempotent")
    (is (= (sm/available-options m :a) (sm/available-options merged :a)))))


(deftest grouped-duration-priors-preserve-global-conjugate-metadata
  (let [table {:group-of {:a :wing}
               :priors {:wing {:stay {:shape 4.0 :rate 2.0}
                               :reach {:shape 1.5 :rate 0.5}}}}
        model (assoc (base-model)
                     :group-duration-priors table :duration-prior-cap 2.0)
        stay (sm/stay-option-id :a)
        reach (sm/reach-option-id :a :b)
        stay-node (sm/duration-node model :a stay)
        reach-node (sm/duration-node model :a reach)
        observed (sm/observe-option model :a stay :a 0 3)
        merged (sm/merge-models observed observed)]
    (is (= 2.0 (double (:shape stay-node))) "pooled starts are capped")
    (is (= 2.0 (double (:rate stay-node))))
    (is (= 1.5 (double (:shape reach-node))))
    (is (= 0.5 (double (:rate reach-node))))
    (doseq [node [stay-node reach-node]]
      (is (= 1.0 (double (:prior-shape node))))
      (is (= 1.0 (double (:prior-rate node))))
      (is (zero? (long (:observations node)))))
    (is (= model (sm/validate-model model)))
    (is (= 7.0 (double (get-in merged [:durations [:a stay] :shape]))))
    (is (= table (:group-duration-priors merged)))
    (is (= merged (sm/restore (sm/snapshot merged))))))


(deftest duration-prior-cap-does-not-clamp-global-prior
  (let [model (assoc (base-model)
                     :duration-prior {:shape 3.0 :rate 4.0}
                     :duration-prior-cap 2.0)
        node (sm/duration-node model :a (sm/stay-option-id :a))]
    (is (= 3.0 (double (:shape node))))
    (is (= 4.0 (double (:rate node))))
    (is (= 3.0 (double (:prior-shape node))))
    (is (= 4.0 (double (:prior-rate node))))))
