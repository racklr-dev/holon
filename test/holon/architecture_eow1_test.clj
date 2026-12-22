(ns holon.architecture-eow1-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.temporal-memory :as tm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- synthetic-opts []
  (let [f (var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))]
    (f)))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest scope-info-and-grounding-scope-fallback
  (let [base (synthetic-opts)
        env-without-state (update (:env base) :observe
                                  (fn [f]
                                    (fn [e]
                                      (dissoc (f e) :decision-state :state-id))))
        seen (atom nil)
        opts (-> base
                 (assoc :env env-without-state)
                 (assoc-in [:config :grounding]
                           {:max-active 8 :threshold 0.05 :beta 1.0})
                 (assoc-in [:config :decision-state-fn]
                           (fn [ctx]
                             (reset! seen (select-keys
                                           ctx [:scope-path :scope-fine-id
                                                :scope-coarse-id :scope-fine-similarity
                                                :scope-coarse-similarity]))
                             0)))
        r1 (rt/step (rt/make-runtime opts))
        scope-info (get-in r1 [:stage-info :scope])
        path (:path scope-info)
        fine-id (second path)
        coarse-id (first path)]
    (testing "scope info reaches state, ctx and decision"
      (is (= [coarse-id fine-id] path))
      (is (= fine-id (:scope-fine-id @seen)))
      (is (= coarse-id (:scope-coarse-id @seen)))
      (is (= path (:scope-path @seen)))
      (is (approx= (:fine-similarity scope-info) (:scope-fine-similarity @seen)))
      (is (approx= (:coarse-similarity scope-info) (:scope-coarse-similarity @seen)))
      (is (number? (:fine-similarity scope-info)))
      (is (number? (:coarse-similarity scope-info))))
    (testing "grounding defaults to the fine scope id when no state-fn is supplied"
      (is (some? (get-in r1 [:grounding :registry :id->state fine-id])))
      (is (= fine-id (get-in r1 [:grounding :current-id])))
      (is (= fine-id (get-in r1 [:grounding-pending :state-id]))
          "scope-grounded transition stays pending until next observation")
      (is (nil? (get-in r1 [:grounding :last-grounded])))
      (let [r2 (rt/step r1)
            fine2 (get-in r2 [:stage-info :scope :path 1])]
        (is (= fine-id (get-in r2 [:grounding :last-grounded :state-id])))
        (is (= fine2 (get-in r2 [:grounding :last-grounded :next-state-id]))
            "closed transition uses the next observed scope state")))
    (testing "explicit grounding state-fn keeps precedence over scope id"
      (let [env2 (:env base)
            opts2 (-> base
                      (assoc :env env2)
                      (assoc-in [:config :grounding]
                                {:max-active 8 :threshold 0.05 :beta 1.0
                                 :state-fn (fn [_] :external-state)}))
            r2 (rt/step (rt/make-runtime opts2))]
        (is (some? (get-in r2 [:grounding :registry :id->state :external-state])))
        (is (= :external-state (get-in r2 [:grounding :current-id])))
        (is (nil? (get-in r2 [:grounding :registry :id->state fine-id])))))))

(deftest htm-active-bits-preserve-burst-density
  (let [default-htm-bits (var-get (resolve 'holon.sensorimotor.runtime/default-htm-bits))
        htm {:params {:cells-per-column 2}
             :active-cells (long-array (range 16))
             :winner-cells (long-array [17 31 129])}]
    (is (= (vec (range 16)) (vec (default-htm-bits htm 16)))
        "active cells preserve burst density without modulo folding")
    (is (= [0 1 2] (vec (default-htm-bits {:active-cells (long-array [0 1 2])
                                           :winner-cells (long-array [])} 4)))
        "burst steps expose active cells even when no winner was selected")
    (is (= [] (vec (default-htm-bits nil 4)))))
  (let [base (synthetic-opts)
        tm4 (tm/sequence-memory
             {:column-count 16 :cells-per-column 4
              :min-threshold 4 :activation-threshold 4
              :reduced-basal-threshold 4 :sample-size 4
              :initial-permanence 0.5 :connected-permanence 0.6
              :permanence-increment 0.1 :permanence-decrement 0.02
              :basal-predicted-segment-decrement 0.05
              :apical-input-size 0
              :action-input-size (:n (:action-space base)) :seed 42})
        opts (assoc-in base [:initial :htm] tm4)
        r0 (rt/make-runtime opts)
        desc (get-in r0 [:holon.sensorimotor.runtime/config :descriptor])
        htm-width (long (get-in desc [:blocks :htm :width]))
        htm-offset (long (get-in desc [:blocks :htm :offset]))
        rs (->> (iterate rt/step r0) (take 5) rest)]
    (is (= 64 htm-width) "descriptor covers every TM cell")
    (doseq [r rs]
      (let [phi (vec (get-in r [:decision :phi]))
            n (long (:n desc))]
        (is (every? #(and (<= 0 (long %)) (< (long %) n)) phi)
            "habitual phi indices stay within descriptor width")
        (is (every? #(Double/isFinite (double %))
                    (mapcat vals (vals (:weights (:habitual r)))))
            "habitual updates stay finite under bursts")
        (is (<= (count (filter #(and (>= (long %) htm-offset)
                                     (< (long %) (+ htm-offset htm-width))) phi))
                htm-width)
            "htm block never exceeds descriptor width")))
    (is (some (fn [r] (seq (get-in r [:decision :phi]))) rs)
        "phi is populated through burst and prediction steps")))

(deftest default-region-event-observes-existing-and-new-entities
  (let [base (synthetic-opts)
        env-with-entity
        (update (:env base) :observe
                (fn [f]
                  (fn [e]
                    (assoc (f e) :entity-id (if (zero? (long (:state e 0)))
                                              :col:0 :col:1)))))
        opts (-> base
                 (update :config dissoc :regions-event-fn)
                 (assoc :env env-with-entity))
        r1 (rt/step (rt/make-runtime opts))
        cols1 (:columns (:regions r1))]
    (testing "adapter-supplied entity id updates live columns without regions-entity-fn"
      (is (contains? (:active-columns (:regions r1)) :col:0))
      (is (pos? (long (or (get-in cols1 [:col:0 :last-active-event]) 0)))))
    (testing "default scope entity births columns without explicit entity hooks"
      (let [base2 (-> base
                      (update :config dissoc :regions-event-fn))
            env2 (update (:env base2) :observe
                         (fn [f] (fn [e] (dissoc (f e) :decision-state :state-id))))
            opts2 (assoc base2 :env env2)
            r4 (rt/advance (rt/make-runtime opts2) 4)
            cols (:columns (:regions r4))
            initial-cols (set (keys (:columns (:regions (rt/make-runtime opts2)))))]
        (is (> (count cols) (count initial-cols))
            "default scope entity observations create columns after repeated frames")
        (is (every? (fn [[_ c]] (seq (:slice c))) (seq cols))
            "new columns carry feature slices")))
    (testing "default region bits read live regions and exclude archived ones"
      (let [default-region-bits (var-get (resolve 'holon.sensorimotor.runtime/default-region-bits))
            regs {:regions {0 {:decision-head {:visits 2}}
                            1 {:decision-head {:visits 1}}}
                  :archived-regions {1 {:archived? true}}}
            bits (vec (default-region-bits regs 4))]
        (is (= [0] bits))))))
